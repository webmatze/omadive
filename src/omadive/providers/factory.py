"""Factory for instantiating configured LLM and STT providers."""

from __future__ import annotations

from omadive.config import OmadiveConfig
from omadive.providers.base import LLMProvider, STTProvider
from omadive.providers.gemini import GeminiProvider


def create_llm_provider(config: OmadiveConfig) -> LLMProvider:
    """Create the configured LLM provider (Gemini in Phase 1; extensible for OpenAI/Anthropic/Ollama)."""
    provider_name = config.provider.provider.lower()
    if provider_name == "gemini":
        return GeminiProvider(
            api_key=config.resolve_api_key(),
            model=config.provider.model,
            temperature=config.provider.temperature,
        )
    if provider_name in {"openai", "anthropic", "ollama"}:
        raise NotImplementedError(
            f"Provider '{provider_name}' is planned for the next milestone. "
            "Implement LLMProvider in omadive.providers and register it in create_llm_provider()."
        )
    raise ValueError(f"Unsupported provider: {provider_name}")


def create_stt_provider(config: OmadiveConfig) -> STTProvider | None:
    """Create an external STT provider if not using native multimodal audio."""
    stt_name = config.provider.stt_provider.lower()
    if stt_name == "native":
        return None
    if stt_name in {"whisper-local", "openai-whisper"}:
        raise NotImplementedError(
            f"STT provider '{stt_name}' is planned for local/modular mode. "
            "Implement STTProvider in omadive.providers and register it in create_stt_provider()."
        )
    raise ValueError(f"Unsupported STT provider: {stt_name}")
