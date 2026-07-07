"""LLM provider abstraction.

The whole harness is offline-first: by default it uses :class:`MockLLM`, a
deterministic, network-free provider so tests and CI are reproducible and green
without any API key. Set ``LLM_PROVIDER=anthropic`` (plus ``ANTHROPIC_API_KEY``)
to route generation calls to a real Claude model instead.
"""

from __future__ import annotations

import hashlib
import os
import re
from typing import Protocol

DEFAULT_ANTHROPIC_MODEL = "claude-opus-4-8"

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SENT_RE = re.compile(r"[^.!?]+[.!?]?")


def _tokens(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class LLM(Protocol):
    """Minimal completion interface every provider implements."""

    def complete(self, prompt: str, **kwargs) -> str:  # pragma: no cover - protocol
        ...


class MockLLM:
    """Deterministic, offline generator stand-in.

    For a generation prompt (which embeds ``CONTEXT:`` and ``QUESTION:`` blocks) it
    returns the context sentence with the highest lexical overlap with the question.
    Because the answer is literally lifted from the retrieved context, it is grounded
    by construction, so the faithfulness metric scores it high, exactly the behaviour a
    well-behaved RAG generator should exhibit. Any other prompt gets a stable
    hash-keyed string so unrelated calls stay reproducible.
    """

    def complete(self, prompt: str, **kwargs) -> str:
        context = _extract_block(prompt, "CONTEXT")
        question = _extract_block(prompt, "QUESTION")
        if context is not None and question is not None:
            return self._answer_from_context(context, question)
        # Non-generation prompt: return a stable canned answer keyed on the prompt hash.
        digest = hashlib.sha256(prompt.encode()).hexdigest()[:8]
        return f"[mock-response {digest}]"

    @staticmethod
    def _answer_from_context(context: str, question: str) -> str:
        q_tokens = set(_tokens(question))
        best_sentence = ""
        best_score = -1
        for raw in _SENT_RE.findall(context):
            sentence = raw.strip()
            if not sentence:
                continue
            overlap = sum(1 for t in _tokens(sentence) if t in q_tokens)
            # Deterministic tie-break: first sentence with the max overlap wins.
            if overlap > best_score:
                best_score = overlap
                best_sentence = sentence
        return best_sentence


class AnthropicLLM:
    """Real Claude provider. The SDK is imported lazily so it stays optional."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.environ.get("ANTHROPIC_MODEL", DEFAULT_ANTHROPIC_MODEL)
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not self._api_key:
            raise RuntimeError("ANTHROPIC_API_KEY is required for the anthropic provider.")

    def complete(self, prompt: str, **kwargs) -> str:
        import anthropic  # lazy: only needed when actually calling a real model

        client = anthropic.Anthropic(api_key=self._api_key)
        msg = client.messages.create(
            model=self.model,
            max_tokens=kwargs.get("max_tokens", 512),
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(block.text for block in msg.content if block.type == "text")


def get_llm(provider: str | None = None) -> LLM:
    """Return the configured provider. Defaults to the offline MockLLM."""
    provider = provider or os.environ.get("LLM_PROVIDER", "mock")
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "mock":
        return MockLLM()
    raise ValueError(f"Unknown LLM provider: {provider!r}")


def _extract_block(prompt: str, label: str) -> str | None:
    """Pull the text following ``LABEL:`` up to the next all-caps label or end."""
    match = re.search(rf"{label}:\s*(.*?)(?:\n[A-Z]+:|\Z)", prompt, re.DOTALL)
    return match.group(1).strip() if match else None
