"""LLM access through any OpenAI-compatible Chat Completions endpoint, plus a test double."""

from __future__ import annotations

import json
import re
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .config import Settings

Message = dict[str, str]


class LLMError(RuntimeError):
    """The model call failed or returned nothing usable."""


@dataclass(frozen=True)
class Completion:
    text: str
    model: str


class LLM(Protocol):
    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> Completion: ...


class OpenAICompatLLM:
    """Calls ``POST {base_url}/chat/completions`` with the OpenAI SDK.

    Retries are off on purpose: a retried generation can be billed twice, and the
    graph already has its own retry loop with feedback.
    """

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 120.0,
        temperature: float = 0.0,
        max_tokens: int = 1500,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout_s, max_retries=0)

    @classmethod
    def from_settings(cls, settings: Settings) -> OpenAICompatLLM:
        if not settings.llm_configured:
            raise LLMError("set TUTOR_LLM_BASE_URL, TUTOR_LLM_API_KEY and TUTOR_LLM_MODEL")
        assert settings.llm_base_url and settings.llm_model and settings.llm_api_key
        return cls(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key.get_secret_value(),
            model=settings.llm_model,
            timeout_s=settings.llm_timeout_s,
            temperature=settings.llm_temperature,
            max_tokens=settings.llm_max_tokens,
        )

    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> Completion:
        from openai import OpenAIError

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=messages,  # type: ignore[arg-type]
                temperature=self._temperature,
                max_tokens=max_tokens or self._max_tokens,
            )
        except OpenAIError as exc:  # network, auth, rate limit, bad request
            raise LLMError(f"{type(exc).__name__}: {str(exc)[:300]}") from exc
        if not response.choices:
            raise LLMError("the endpoint returned no choices")
        text = response.choices[0].message.content or ""
        if not text.strip():
            raise LLMError("the endpoint returned an empty message")
        return Completion(text=text, model=response.model or self.model)


Reply = str | Exception


@dataclass
class ScriptedLLM:
    """Deterministic stand-in for tests and offline runs.

    ``replies`` is either a sequence consumed in order or a function of the messages.
    An ``Exception`` in the sequence is raised instead of returned.
    """

    replies: Sequence[Reply] | Callable[[list[Message]], Reply]
    model: str = "scripted"
    calls: list[list[Message]] = field(default_factory=list)
    _index: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def complete(self, messages: list[Message], *, max_tokens: int | None = None) -> Completion:
        with self._lock:
            self.calls.append(messages)
            if callable(self.replies):
                reply = self.replies(messages)
            else:
                if self._index >= len(self.replies):
                    raise LLMError("scripted replies exhausted")
                reply = self.replies[self._index]
                self._index += 1
        if isinstance(reply, Exception):
            raise reply
        return Completion(text=reply, model=self.model)


_FENCE = re.compile(r"```([^\n`]*)\n(.*?)```", re.DOTALL)


def extract_json(text: str) -> dict[str, Any]:
    """Return the first JSON object in a model reply (bare, fenced or embedded in prose)."""
    candidates = [text.strip()]
    candidates += [body for _, body in _FENCE.findall(text)]
    for candidate in candidates:
        try:
            value = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", text):
        try:
            value, _ = decoder.raw_decode(text, match.start())
        except ValueError:
            continue
        if isinstance(value, dict):
            return value
    raise LLMError("no JSON object found in the model reply")


@dataclass(frozen=True)
class CodeBlock:
    info: str
    body: str
    preceding_text: str


def extract_code_blocks(text: str) -> list[CodeBlock]:
    """Fenced blocks in order, with their info string and the prose just before each."""
    blocks: list[CodeBlock] = []
    last_end = 0
    for match in _FENCE.finditer(text):
        preceding = text[last_end : match.start()][-200:]
        blocks.append(CodeBlock(match.group(1).strip().lower(), match.group(2), preceding))
        last_end = match.end()
    return blocks
