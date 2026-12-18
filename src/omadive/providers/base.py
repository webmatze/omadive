"""Provider-agnostic AI and Speech-to-Text abstractions."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from omadive.tools.registry import ToolSpec


@dataclass(slots=True)
class ToolCall:
    """Normalized tool invocation emitted by any LLM provider."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    parse_error: str | None = None


@dataclass(slots=True)
class ToolResponse:
    """Normalized tool execution result passed back to the LLM provider."""

    call_id: str
    name: str
    payload: dict[str, Any]
    image_bytes: bytes | None = None
    image_mime_type: str = "image/jpeg"


@dataclass(slots=True)
class Message:
    """Provider-neutral conversation turn."""

    role: Literal["user", "assistant", "tool"]
    text: str | None = None
    audio_bytes: bytes | None = None
    audio_mime_type: str = "audio/wav"
    image_bytes: bytes | None = None
    image_mime_type: str = "image/jpeg"
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_responses: list[ToolResponse] = field(default_factory=list)
    # Optional opaque provider payload (e.g. Gemini candidate Content with thought signatures)
    raw_content: Any = None


@dataclass(slots=True)
class ProviderTurn:
    """Normalized response from a single LLM generation step."""

    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw_content: Any = None


class LLMProvider(ABC):
    """Base interface implemented by every AI backend (Gemini, OpenAI, Anthropic, Ollama, ...)."""

    name: str = "base"
    supports_native_audio: bool = False
    supports_vision: bool = True

    @abstractmethod
    async def generate(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ProviderTurn:
        """Generate assistant text and/or tool calls for the given conversation."""


class STTProvider(ABC):
    """Base interface for Speech-to-Text backends (local Whisper, OpenAI Whisper, etc.)."""

    name: str = "base-stt"

    @abstractmethod
    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> str:
        """Transcribe spoken audio bytes into text."""
