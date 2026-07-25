"""Structured JSON logging with a correlation id.

Requirement (§05): "JSON logs with a correlation/request id, not free-text." Every record
carries the ambient trace id and span id, so a log line can always be tied back to the trace
that produced it -- and so a failure found in the logs can be opened as a full trace.
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from observability.context import current_span_id, current_trace_id

# Attributes the stdlib puts on every record; anything else was passed by the caller as
# `extra=` and is therefore structured payload we want to emit.
_RESERVED = {
    "args", "asctime", "created", "exc_info", "exc_text", "filename", "funcName",
    "levelname", "levelno", "lineno", "module", "msecs", "message", "msg", "name",
    "pathname", "process", "processName", "relativeCreated", "stack_info", "thread",
    "threadName", "taskName",
}


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
            "trace_id": current_trace_id.get(),
            "span_id": current_span_id.get(),
        }

        extras = {k: v for k, v in record.__dict__.items() if k not in _RESERVED}
        if extras:
            payload.update(extras)

        if record.exc_info:
            payload["error"] = {
                "type": record.exc_info[0].__name__ if record.exc_info[0] else None,
                "message": str(record.exc_info[1]),
                "traceback": self.formatException(record.exc_info),
            }

        return json.dumps(payload, default=str)


def configure_logging(level: int = logging.INFO, stream: Any = None) -> None:
    """Install the JSON formatter on the root logger. Idempotent."""
    handler = logging.StreamHandler(stream or sys.stderr)
    handler.setFormatter(JsonFormatter())

    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(level)

    # These are chatty at INFO and drown out our own records.
    for noisy in ("httpx", "httpcore", "openai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def fields(**values: Any) -> dict[str, Any]:
    """Build a structured-logging payload, renaming anything that collides with the stdlib.

    `logging` raises KeyError if an `extra` key shadows a LogRecord attribute, and the
    reserved names include ordinary words a document pipeline reaches for -- `filename`,
    `module`, `name`, `args`, `levelname`. Discovering that at runtime means a logging call
    taking down the request it was supposed to describe.

    Always: `logger.info("...", extra=fields(filename=...))`.
    """
    return {(f"log_{k}" if k in _RESERVED else k): v for k, v in values.items()}
