"""Ambient correlation context.

Kept in its own module so logging and tracing can both read it without importing each other.
Uses contextvars rather than globals so concurrent requests (a served chat endpoint) do not
leak trace ids into each other's logs.
"""

from __future__ import annotations

from contextvars import ContextVar

current_trace_id: ContextVar[str | None] = ContextVar("current_trace_id", default=None)
current_span_id: ContextVar[str | None] = ContextVar("current_span_id", default=None)
