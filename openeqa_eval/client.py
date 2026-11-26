"""OpenAI-compatible chat client, keeping the model-specific bits in one place.

Everything that varies between servers — endpoint, extra body fields (vLLM's
``chat_template_kwargs``, ``top_k``, ...), reasoning effort, whether the model
returns its chain of thought in a separate field or inline in ``content`` — is
handled here so the runner and scorer stay readable.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any

INLINE_THINK_RE = re.compile(r"<think[^>]*>.*?</think[^>]*>", re.DOTALL)
TRAILING_THINK_RE = re.compile(r"<think[^>]*>.*\Z", re.DOTALL)


def strip_thinking(text: str) -> str:
    """Remove inline ``<think …>`` blocks, including an unterminated trailing one.

    Reasoners either put the chain in a separate field (vLLM reasoning parsers)
    or wrap it inline in ``content``. Scoring an inline chain as the answer
    silently destroys the score, so only the post-think text is kept.
    """
    if not text:
        return text or ""
    text = INLINE_THINK_RE.sub("", text)
    text = TRAILING_THINK_RE.sub("", text)
    return text.strip()


@dataclass
class Completion:
    text: str
    reasoning: str | None
    finish_reason: str | None
    usage: dict[str, Any] | None = None


class ChatClient:
    """Thin wrapper over ``openai`` that speaks to any compatible endpoint."""

    def __init__(
        self,
        model: str,
        base_url: str | None = None,
        api_key: str | None = None,
        timeout: float = 3600.0,
        max_retries: int = 3,
        extra_body: dict[str, Any] | None = None,
        reasoning_effort: str | None = None,
        reasoning_field: str = "reasoning_content",
    ):
        self.model = model
        self.extra_body = dict(extra_body or {})
        self.reasoning_field = reasoning_field
        if reasoning_effort:
            # vLLM chat-template switch; harmless for servers that ignore it
            # once --extra-body was passed explicitly by the caller.
            self.extra_body.setdefault("chat_template_kwargs", {})["reasoning_effort"] = reasoning_effort
        key = api_key or os.environ.get("OPENAI_API_KEY") or "EMPTY"
        if base_url:
            import openai

            self._client = openai.OpenAI(base_url=base_url, api_key=key, timeout=timeout, max_retries=max_retries)
        else:
            import openai

            self._client = openai.OpenAI(api_key=key, timeout=timeout, max_retries=max_retries)

    def complete(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int = 128,
        temperature: float = 0.0,
        **kwargs: Any,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        payload.update(kwargs)
        if self.extra_body:
            payload["extra_body"] = self.extra_body
        response = self._client.chat.completions.create(**payload)
        choice = response.choices[0]
        message = choice.message
        reasoning = getattr(message, self.reasoning_field, None) or getattr(message, "reasoning", None)
        return Completion(
            text=strip_thinking(message.content or ""),
            reasoning=reasoning,
            finish_reason=choice.finish_reason,
            usage=response.usage.model_dump() if getattr(response, "usage", None) else None,
        )


def build_messages(
    prefix: str,
    suffix: str,
    image_urls: list[str],
    system: str | None = None,
) -> list[dict[str, Any]]:
    """Text prefix, then images in capture order, then the query."""
    content: list[dict[str, Any]] = [{"type": "text", "text": prefix}]
    content += [{"type": "image_url", "image_url": {"url": url}} for url in image_urls]
    content.append({"type": "text", "text": suffix})
    messages: list[dict[str, Any]] = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})
    return messages
