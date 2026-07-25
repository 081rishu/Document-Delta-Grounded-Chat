"""Homegrown tracer.

Why not OpenTelemetry or Langfuse: §05 explicitly permits "a well-designed homegrown
tracer", and the deciding factor is what a reviewer experiences. A JSONL file per request
opens in any editor with zero setup -- no collector, no account, no docker compose. OTel
without a backend is just a more expensive way to print, and the moment it needs a
collector, "one documented command" stops being true.

What we give up: no distributed context propagation and no off-the-shelf UI. Neither
matters for a single-process pipeline. If this went multi-service, the span model here maps
onto OTel almost field-for-field, which is the migration path.

Output per run:
    runs/<trace_id>.jsonl   one line per span, appended as spans close, plus a final
                            summary line. Appended (not buffered) so a crash still leaves
                            a readable partial trace.
    runs/index.jsonl        one summary line per trace, for aggregate metrics.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from observability.context import current_span_id, current_trace_id
from observability.pricing import PriceTable


@dataclass
class Span:
    span_id: str
    parent_id: str | None
    name: str
    start_wall: float
    start_perf: float
    attributes: dict[str, Any] = field(default_factory=dict)
    duration_ms: float | None = None
    status: str = "ok"  # "ok" | "error"
    error: dict[str, str] | None = None

    def set(self, **attributes: Any) -> None:
        """Attach attributes to the span. Call this as facts become known."""
        self.attributes.update(attributes)

    def to_dict(self, trace_id: str) -> dict[str, Any]:
        return {
            "kind": "span",
            "trace_id": trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "name": self.name,
            "ts": self.start_wall,
            "duration_ms": self.duration_ms,
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
        }


class Trace:
    """One end-to-end request: ingest -> delta -> retrieve -> LLM -> answer."""

    def __init__(self, trace_id: str, name: str, path: Path, attributes: dict[str, Any]):
        self.trace_id = trace_id
        self.name = name
        self.path = path
        self.attributes = attributes
        self.start_wall = time.time()
        self.start_perf = time.perf_counter()
        self.spans: list[Span] = []
        self.status = "ok"
        self.error: dict[str, str] | None = None

    # -- aggregate telemetry ------------------------------------------------

    @property
    def total_tokens(self) -> int:
        return sum(
            int(s.attributes.get("input_tokens", 0) or 0)
            + int(s.attributes.get("output_tokens", 0) or 0)
            for s in self.spans
        )

    @property
    def total_cost_usd(self) -> float:
        return sum(float(s.attributes.get("cost_usd") or 0.0) for s in self.spans)

    @property
    def llm_calls(self) -> int:
        return sum(1 for s in self.spans if s.attributes.get("span_kind") == "llm")

    def stage_timings(self) -> dict[str, float]:
        """Per-stage wall time, for the scorecard and the README's latency budget."""
        timings: dict[str, float] = {}
        for span in self.spans:
            if span.duration_ms is not None:
                timings[span.name] = timings.get(span.name, 0.0) + span.duration_ms
        return timings

    def summary(self, duration_ms: float) -> dict[str, Any]:
        return {
            "kind": "trace",
            "trace_id": self.trace_id,
            "name": self.name,
            "ts": self.start_wall,
            "duration_ms": duration_ms,
            "status": self.status,
            "error": self.error,
            "span_count": len(self.spans),
            "llm_calls": self.llm_calls,
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "stage_timings_ms": {k: round(v, 2) for k, v in self.stage_timings().items()},
            "attributes": self.attributes,
        }


class Tracer:
    def __init__(self, runs_dir: Path, price_table: PriceTable | None = None) -> None:
        self.runs_dir = Path(runs_dir)
        self.price_table = price_table or PriceTable()
        self._trace: Trace | None = None

    @property
    def active_trace(self) -> Trace | None:
        return self._trace

    # -- trace lifecycle ----------------------------------------------------

    @contextmanager
    def trace(self, name: str, **attributes: Any) -> Iterator[Trace]:
        trace_id = uuid.uuid4().hex[:16]
        self.runs_dir.mkdir(parents=True, exist_ok=True)
        trace = Trace(trace_id, name, self.runs_dir / f"{trace_id}.jsonl", attributes)

        self._trace = trace
        token = current_trace_id.set(trace_id)
        try:
            yield trace
        except Exception as exc:
            # Failures are visible: recorded on the trace before propagating (§05).
            trace.status = "error"
            trace.error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            duration_ms = (time.perf_counter() - trace.start_perf) * 1000
            summary = trace.summary(duration_ms)
            self._append(trace.path, summary)
            self._append(self.runs_dir / "index.jsonl", summary)
            current_trace_id.reset(token)
            self._trace = None

    @contextmanager
    def span(self, name: str, **attributes: Any) -> Iterator[Span]:
        """A stage of work. Nests automatically under whatever span is active."""
        trace = self._trace
        if trace is None:
            # Tracing must never be the reason something fails. Hand back a detached span
            # that collects attributes and goes nowhere.
            yield Span(uuid.uuid4().hex[:12], None, name, time.time(), time.perf_counter())
            return

        span = Span(
            span_id=uuid.uuid4().hex[:12],
            parent_id=current_span_id.get(),
            name=name,
            start_wall=time.time(),
            start_perf=time.perf_counter(),
            attributes=dict(attributes),
        )
        trace.spans.append(span)
        token = current_span_id.set(span.span_id)
        try:
            yield span
        except Exception as exc:
            span.status = "error"
            span.error = {"type": type(exc).__name__, "message": str(exc)}
            raise
        finally:
            span.duration_ms = (time.perf_counter() - span.start_perf) * 1000
            current_span_id.reset(token)
            self._append(trace.path, span.to_dict(trace.trace_id))

    # -- llm telemetry ------------------------------------------------------

    def record_llm(
        self,
        span: Span,
        *,
        model: str,
        prompt: Any,
        response: str,
        input_tokens: int,
        output_tokens: int,
        cached: bool = False,
        **extra: Any,
    ) -> None:
        """Attach LLM telemetry to a span: prompt, response, model, tokens, cost (§05)."""
        cost = self.price_table.estimate(model, input_tokens, output_tokens)
        span.set(
            span_kind="llm",
            model=model,
            prompt=_truncate(prompt),
            response=_truncate(response),
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            # A cache hit is a real call that cost nothing. Recording it as such keeps the
            # call count honest while keeping the cost total honest too.
            cost_usd=0.0 if cached else (cost.total_usd if cost else None),
            cost_known=cost is not None,
            cached=cached,
            **extra,
        )

    # -- io -----------------------------------------------------------------

    @staticmethod
    def _append(path: Path, record: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")


def _truncate(value: Any, limit: int = 4000) -> str:
    """Keep prompts and responses inspectable without letting a trace file explode."""
    text = value if isinstance(value, str) else json.dumps(value, default=str)
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... [truncated {len(text) - limit} chars]"
