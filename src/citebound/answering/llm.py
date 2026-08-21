"""LLM-backed answering, with the citations checked rather than trusted.

The prompt asks for ``[n]`` markers. What comes back is parsed and validated
against the passages that were actually supplied, and an answer that cites
nothing is rejected. Models are good at sounding cited; the marker in the text
is a claim about provenance and it costs almost nothing to verify it.
"""

from __future__ import annotations

from typing import Any

from citebound.answering.base import (
    CITATION_MARKER,
    Answer,
    Answerer,
    build_citations,
    format_passages,
)
from citebound.errors import DependencyMissing, NoEvidence
from citebound.retrieval.service import Hit

SYSTEM_PROMPT = """You answer questions using only the numbered passages provided.

Rules:
- Every factual sentence must end with a citation marker naming the passage it
  came from, like [1] or [2][3].
- Use only the passage numbers you were given. Never invent a number.
- If the passages do not answer the question, reply with exactly:
  INSUFFICIENT_EVIDENCE
- Do not add information from your own knowledge, even if you are confident it
  is correct. The passages are the only source.
- Be brief. Three sentences is usually enough."""

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"


def build_prompt(question: str, hits: list[Hit]) -> str:
    return f"Passages:\n\n{format_passages(hits)}\n\nQuestion: {question}"


def parse_markers(text: str) -> list[int]:
    """Citation markers in the order they first appear."""
    seen: list[int] = []
    for match in CITATION_MARKER.finditer(text):
        marker = int(match.group(1))
        if marker not in seen:
            seen.append(marker)
    return seen


def validate(
    text: str, hits: list[Hit], backend: str, model: str | None, usage: dict[str, int]
) -> Answer:
    """Turn raw model output into a grounded :class:`Answer`, or refuse."""
    stripped = text.strip()
    if not stripped or INSUFFICIENT in stripped:
        raise NoEvidence("the model reported that the passages do not answer the question")

    markers = parse_markers(stripped)
    citations = build_citations(hits, markers)
    if not citations:
        # Either no markers at all, or every marker pointed outside the supplied
        # range. Both mean the same thing: nothing here is verifiably grounded.
        raise NoEvidence(
            "the answer cited no usable passage",
            detail={"markers_seen": markers, "passages_supplied": len(hits)},
        )
    return Answer(text=stripped, citations=citations, backend=backend, model=model, usage=usage)


class OpenAIAnswerer(Answerer):
    name = "openai"

    def __init__(
        self,
        model: str = "gpt-4o-mini",
        *,
        api_key: str | None = None,
        client: Any = None,
        max_tokens: int = 700,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._client = client if client is not None else self._make_client(api_key)

    @staticmethod
    def _make_client(api_key: str | None) -> Any:
        try:
            import openai
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise DependencyMissing("OpenAI answering", "openai", "openai") from exc
        return openai.OpenAI(api_key=api_key)

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            raise NoEvidence("no passages were retrieved for this question")
        response = self._client.chat.completions.create(
            model=self.model,
            max_completion_tokens=self.max_tokens,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, hits)},
            ],
        )
        text = response.choices[0].message.content or ""
        raw = getattr(response, "usage", None)
        usage = {
            "input_tokens": getattr(raw, "prompt_tokens", 0) or 0,
            "output_tokens": getattr(raw, "completion_tokens", 0) or 0,
        }
        return validate(text, hits, self.name, self.model, usage)


class AnthropicAnswerer(Answerer):
    name = "anthropic"

    def __init__(
        self,
        model: str = "claude-opus-5",
        *,
        api_key: str | None = None,
        client: Any = None,
        max_tokens: int = 700,
    ) -> None:
        self.model = model
        self.max_tokens = max_tokens
        self._client = client if client is not None else self._make_client(api_key)

    @staticmethod
    def _make_client(api_key: str | None) -> Any:
        try:
            import anthropic
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise DependencyMissing("Anthropic answering", "anthropic", "anthropic") from exc
        return anthropic.Anthropic(api_key=api_key)

    def answer(self, question: str, hits: list[Hit]) -> Answer:
        if not hits:
            raise NoEvidence("no passages were retrieved for this question")
        response = self._client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(question, hits)}],
        )
        text = "".join(
            block.text
            for block in getattr(response, "content", [])
            if getattr(block, "type", None) == "text"
        )
        raw = getattr(response, "usage", None)
        usage = {
            "input_tokens": getattr(raw, "input_tokens", 0) or 0,
            "output_tokens": getattr(raw, "output_tokens", 0) or 0,
        }
        return validate(text, hits, self.name, self.model, usage)
