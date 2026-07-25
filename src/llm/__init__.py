"""Provider-agnostic LLM access, cached and instrumented."""

from __future__ import annotations

from config import Config
from llm.base import (
    CachedLLMClient,
    LLMClient,
    LLMError,
    LLMRequest,
    LLMResponse,
    LLMUnavailable,
    UnavailableLLMClient,
)
from observability.tracing import Tracer
from store.artifacts import ArtifactStore

__all__ = [
    "CachedLLMClient",
    "LLMClient",
    "LLMError",
    "LLMRequest",
    "LLMResponse",
    "LLMUnavailable",
    "UnavailableLLMClient",
    "build_client",
]


def build_client(
    config: Config, store: ArtifactStore, tracer: Tracer, *, model: str | None = None
) -> LLMClient:
    """The configured provider, wrapped in caching and telemetry.

    An unconfigured or unknown provider yields a client that reports itself unavailable
    rather than raising here. Construction must not fail offline: cached responses still
    serve, and anything genuinely uncacheable fails at the point of use where the trace can
    record which call needed what.
    """
    provider = (config.llm_provider or "").strip().lower()
    chosen_model = model or config.llm_model

    if provider == "openai":
        from llm.openai_client import OpenAIClient

        inner: LLMClient = OpenAIClient(
            model=chosen_model,
            max_retries=config.llm_max_retries,
            timeout_s=config.llm_timeout_s,
        )
    elif not provider:
        inner = UnavailableLLMClient("no LLM_PROVIDER configured")
    else:
        inner = UnavailableLLMClient(f"unknown LLM provider {provider!r}")

    return CachedLLMClient(inner, store, tracer)
