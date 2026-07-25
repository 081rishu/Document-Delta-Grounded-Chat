"""OpenAI provider.

Credentials come from the environment and are never logged, never written to a trace, and
never committed. If the key is absent the client reports itself unavailable rather than
raising at construction, so the pipeline can still be built and run against cached results.
"""

from __future__ import annotations

import base64
import os
import time
from typing import Any

from llm.base import LLMClient, LLMError, LLMRequest, LLMResponse
from observability.logging import fields, get_logger

logger = get_logger(__name__)

#: Retried: transient. Anything else is a bug or a bad request and fails immediately.
_RETRYABLE = ("rate_limit", "timeout", "overloaded", "503", "502", "500", "connection")


class OpenAIClient(LLMClient):
    def __init__(
        self,
        *,
        model: str,
        api_key: str | None = None,
        max_retries: int = 3,
        timeout_s: float = 60.0,
    ) -> None:
        self.model = model
        self.max_retries = max_retries
        self.timeout_s = timeout_s
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY", "").strip()
        self._client: Any | None = None

    @property
    def available(self) -> bool:
        return bool(self._api_key)

    def _ensure_client(self) -> Any:
        if self._client is None:
            from openai import OpenAI

            self._client = OpenAI(api_key=self._api_key, timeout=self.timeout_s)
        return self._client

    def complete(self, request: LLMRequest) -> LLMResponse:
        if not self.available:
            raise LLMError("OPENAI_API_KEY is not set")

        client = self._ensure_client()
        messages = self._build_messages(request)
        model = request.model or self.model

        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": request.temperature,
        }
        if request.max_tokens:
            kwargs["max_tokens"] = request.max_tokens
        if request.response_format == "json":
            kwargs["response_format"] = {"type": "json_object"}

        last_error: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                completion = client.chat.completions.create(**kwargs)
            except Exception as exc:
                last_error = exc
                if not _is_retryable(exc) or attempt == self.max_retries:
                    raise LLMError(f"OpenAI call failed: {exc}") from exc
                delay = 2 ** (attempt - 1)
                logger.warning(
                    "retrying OpenAI call",
                    extra=fields(attempt=attempt, delay_s=delay, error=str(exc)),
                )
                time.sleep(delay)
                continue

            choice = completion.choices[0]
            usage = completion.usage
            return LLMResponse(
                text=choice.message.content or "",
                model=completion.model,
                input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
                output_tokens=getattr(usage, "completion_tokens", 0) or 0,
                finish_reason=choice.finish_reason,
                metadata={"attempts": attempt},
            )

        raise LLMError(f"OpenAI call failed after {self.max_retries} attempts: {last_error}")

    @staticmethod
    def _build_messages(request: LLMRequest) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = []
        if request.system:
            messages.append({"role": "system", "content": request.system})

        content: list[dict[str, Any]] = [{"type": "text", "text": request.prompt}]
        for image in request.images:
            encoded = base64.b64encode(image).decode("ascii")
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:image/png;base64,{encoded}",
                        # Drawings and dense tables lose their small labels at low detail,
                        # and small labels are exactly what we are trying to recover.
                        "detail": "high",
                    },
                }
            )

        messages.append({"role": "user", "content": content})
        return messages


def _is_retryable(exc: Exception) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _RETRYABLE)
