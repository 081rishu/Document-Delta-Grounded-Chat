"""Format adapter interface and registry -- the seam.

One interface, N formats. An adapter's whole job is: given resolved bytes, produce a
`RawDocument` with normalized coordinates and honest confidence values. It must not
classify, segment, or interpret -- that is the understanding engine's job, shared across all
formats. Keeping adapters this thin is what makes the abstraction survive a fourth format.

Adding a format is: subclass `FormatAdapter`, implement `can_handle` and `parse`, register
it. No other file changes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from canonical.raw import RawDocument, SourceFormat
from config import Config
from ingest.pid import ResolvedPID
from observability.tracing import Tracer
from store.artifacts import ArtifactStore


class UnsupportedFormat(RuntimeError):
    """No adapter claimed this input, or the claiming adapter cannot process it.

    Typed so the tracer can distinguish "we don't support this" from "we crashed".
    """


@dataclass
class AdapterContext:
    """Everything an adapter is allowed to reach for.

    Passing this explicitly (rather than letting adapters construct their own store or
    logger) keeps them testable and keeps caching and tracing consistent across formats.
    """

    config: Config
    store: ArtifactStore
    tracer: Tracer


class FormatAdapter(ABC):
    """Resolve bytes -> raw representation."""

    #: The format this adapter produces. Recorded on the RawDocument.
    source_format: SourceFormat

    #: Higher wins when several adapters claim the same input. The scanned-PDF adapter and
    #: the native-PDF adapter both accept `.pdf`; priority plus content sniffing decides.
    priority: int = 0

    @classmethod
    @abstractmethod
    def can_handle(cls, resolved: ResolvedPID) -> bool:
        """Inspect bytes/metadata and decide whether this adapter claims the input.

        Sniff content, do not trust the extension -- 'scanned PDF' and 'native PDF' share
        one, and the difference is only visible inside the file.
        """

    @abstractmethod
    def parse(self, resolved: ResolvedPID, ctx: AdapterContext) -> RawDocument:
        """Extract into the raw representation. Coordinates normalized, confidence honest."""

    def describe(self) -> dict[str, Any]:
        return {"adapter": type(self).__name__, "format": self.source_format.value}


class AdapterRegistry:
    """Selects an adapter for an input. The only place formats are enumerated."""

    def __init__(self) -> None:
        self._adapters: list[type[FormatAdapter]] = []

    def register(self, adapter_cls: type[FormatAdapter]) -> type[FormatAdapter]:
        """Usable as a decorator."""
        self._adapters.append(adapter_cls)
        return adapter_cls

    @property
    def adapters(self) -> list[type[FormatAdapter]]:
        return list(self._adapters)

    def select(self, resolved: ResolvedPID) -> FormatAdapter:
        candidates = [a for a in self._adapters if a.can_handle(resolved)]
        if not candidates:
            raise UnsupportedFormat(
                f"no adapter claimed PID {resolved.pid!r} "
                f"(file={resolved.filename}, {len(resolved.data)} bytes). "
                f"Registered: {', '.join(a.__name__ for a in self._adapters) or '(none)'}"
            )
        candidates.sort(key=lambda a: a.priority, reverse=True)
        return candidates[0]()


#: Process-wide registry. Adapters register themselves on import; `ingest/__init__.py`
#: imports them so that simply importing `ingest` populates it.
registry = AdapterRegistry()
