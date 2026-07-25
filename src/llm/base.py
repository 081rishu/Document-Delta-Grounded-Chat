"""Provider-agnostic LLM/VLM client.

One interface, swappable implementations, credentials from the environment. Three
properties the rest of the system depends on:

*Everything is cached by request content.* The same prompt against the same image returns
the same bytes forever. That is what makes the structural delta reproducible despite a
non-deterministic model in the pipeline, what makes an eval run free after the first pass,
and what lets a reviewer without an API key reproduce our numbers exactly.

*The cache key deliberately excludes most configuration.* It covers the model, the prompt,
the images, and a prompt version -- the things that actually change the answer. Tuning a
matching threshold must not re-bill every vision call.

*Telemetry is not optional.* Every call records model, prompt, response, token counts and
estimated cost on the active span, cache hits included. A cache hit is a real call that cost
nothing, and recording it as such keeps both the call count and the cost total honest.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from observability.tracing import Tracer
from store.artifacts import ArtifactStore


class LLMError(RuntimeError):
    """A call failed after retries. Typed so traces can distinguish it from a bug."""


class LLMUnavailable(LLMError):
    """No credentials, or the provider is not reachable.

    Distinct from LLMError because it is the expected state when a reviewer runs the
    pipeline offline, and the caller may reasonably degrade rather than fail.
    """


@dataclass(frozen=True)
class LLMRequest:
    prompt: str
    #: Raw image bytes, for vision calls. Hashed into the cache key, never logged.
    images: tuple[bytes, ...] = ()
    system: str | None = None
    model: str = ""
    temperature: float = 0.0
    max_tokens: int | None = None
    response_format: str | None = None  # "json" to request strict JSON
    #: Bumped by hand when a prompt changes meaning, so stale cached answers are not reused.
    prompt_version: str = "v1"

    def fingerprint(self) -> str:
        """Identity of everything that can change the answer."""
        digest = hashlib.sha256()
        for part in (
            self.model,
            self.prompt_version,
            self.system or "",
            self.prompt,
            str(self.temperature),
            str(self.max_tokens),
            self.response_format or "",
        ):
            digest.update(part.encode("utf-8"))
            digest.update(b"\x1f")
        for image in self.images:
            digest.update(hashlib.sha256(image).digest())
        return digest.hexdigest()[:24]


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    cached: bool = False
    finish_reason: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "model": self.model,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "finish_reason": self.finish_reason,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> LLMResponse:
        return cls(
            text=d["text"],
            model=d["model"],
            input_tokens=d.get("input_tokens", 0),
            output_tokens=d.get("output_tokens", 0),
            finish_reason=d.get("finish_reason"),
            metadata=d.get("metadata", {}),
        )


class LLMClient(ABC):
    """What every provider must implement. Deliberately one method."""

    @abstractmethod
    def complete(self, request: LLMRequest) -> LLMResponse: ...

    @property
    @abstractmethod
    def available(self) -> bool:
        """Whether calls can actually be made. False offline, without failing."""


class CachedLLMClient(LLMClient):
    """Caching and telemetry around any provider.

    Kept as a wrapper rather than mixed into each provider so that a new provider gets both
    for free and cannot accidentally opt out of either.
    """

    def __init__(self, inner: LLMClient, store: ArtifactStore, tracer: Tracer) -> None:
        self.inner = inner
        self.store = store
        self.tracer = tracer

    @property
    def available(self) -> bool:
        return self.inner.available

    def complete(self, request: LLMRequest) -> LLMResponse:
        # Config-insensitive: only the request's own content decides the answer, so a
        # threshold change must not invalidate an expensive vision result.
        key = self.store.key("llm", request.fingerprint(), config_sensitive=False)

        with self.tracer.span("llm.call", model=request.model) as span:
            hit = self.store.get_json(key)
            if hit is not None:
                response = LLMResponse.from_dict(hit)
                response.cached = True
                self._record(span, request, response)
                return response

            if not self.inner.available:
                span.set(available=False)
                raise LLMUnavailable(
                    f"no cached response for this request and the {type(self.inner).__name__} "
                    f"provider is unavailable (check credentials in the environment)"
                )

            response = self.inner.complete(request)
            self.store.put_json(key, response.to_dict())
            self._record(span, request, response)
            return response

    def _record(self, span: Any, request: LLMRequest, response: LLMResponse) -> None:
        self.tracer.record_llm(
            span,
            model=response.model,
            prompt=request.prompt,
            response=response.text,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
            cached=response.cached,
            images=len(request.images),
            prompt_version=request.prompt_version,
            finish_reason=response.finish_reason,
        )


class UnavailableLLMClient(LLMClient):
    """Stands in when no provider is configured.

    Exists so the pipeline can be constructed and run offline. It never fabricates an
    answer -- a plausible invented OCR result would be far worse than a recorded failure,
    because it would silently corrupt the delta and the eval would not know.
    """

    def __init__(self, reason: str) -> None:
        self.reason = reason

    @property
    def available(self) -> bool:
        return False

    def complete(self, request: LLMRequest) -> LLMResponse:
        raise LLMUnavailable(self.reason)
