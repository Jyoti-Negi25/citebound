"""Answer generation."""

from __future__ import annotations

from citebound.answering.base import Answer, Answerer, Citation, build_citations, format_passages
from citebound.answering.extractive import ExtractiveAnswerer
from citebound.config import Settings, get_settings

__all__ = [
    "Answer",
    "Answerer",
    "Citation",
    "ExtractiveAnswerer",
    "build_answerer",
    "build_citations",
    "format_passages",
]


def build_answerer(settings: Settings | None = None) -> Answerer:
    settings = settings or get_settings()
    if settings.answer_backend == "openai":
        from citebound.answering.llm import OpenAIAnswerer

        return OpenAIAnswerer(model=settings.answer_model, api_key=settings.openai_api_key)
    if settings.answer_backend == "anthropic":
        from citebound.answering.llm import AnthropicAnswerer

        return AnthropicAnswerer(model=settings.answer_model, api_key=settings.anthropic_api_key)
    return ExtractiveAnswerer()
