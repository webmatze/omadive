"""AI and Speech-to-Text provider interfaces and factories."""

from typing import Any

from omadive.providers.base import LLMProvider, Message, ProviderTurn, STTProvider, ToolCall, ToolResponse
from omadive.providers.factory import create_llm_provider, create_stt_provider

__all__ = [
    "GeminiProvider",
    "LLMProvider",
    "Message",
    "ProviderTurn",
    "STTProvider",
    "ToolCall",
    "ToolResponse",
    "create_llm_provider",
    "create_stt_provider",
]


def __getattr__(name: str) -> Any:
    if name == "GeminiProvider":
        from omadive.providers.gemini import GeminiProvider

        return GeminiProvider
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
