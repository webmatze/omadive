"""Factory for instantiating configured LLM and STT providers, including Omarchy local model discovery."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from typing import Any

from omadive.config import DEFAULT_PROVIDER_MODELS, OmadiveConfig
from omadive.providers.anthropic import AnthropicProvider
from omadive.providers.base import LLMProvider, STTProvider
from omadive.providers.openai_compat import OpenAICompatibleProvider
from omadive.providers.stt import (
    FasterWhisperSTTProvider,
    OpenAIWhisperSTTProvider,
    SherpaOnnxSTTProvider,
    WhisperCliSTTProvider,
)


def _is_omarchy_model_running(info: dict[str, Any]) -> bool:
    if info.get("running") is True:
        return True
    if str(info.get("state", "")).lower() == "running":
        return True
    if str(info.get("unit", "")).lower() == "active":
        return True
    if str(info.get("sub_state", "")).lower() == "running":
        return True
    return False


def _is_omarchy_text_model(info: dict[str, Any]) -> bool:
    kind = info.get("kind")
    if not kind:
        return True
    return str(kind).lower() in {"text", "chat", "llm"}


def discover_omarchy_model_endpoint(preferred_model: str | None = None) -> tuple[str, str] | None:
    """Inspect `omarchy models status --json` and return (base_url, model_name) for a running text model."""
    omarchy_bin = shutil.which("omarchy")
    if not omarchy_bin:
        return None
    try:
        proc = subprocess.run(
            [omarchy_bin, "models", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except Exception:
        return None

    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data: dict[str, Any] = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None

    models = data.get("models")
    if not isinstance(models, dict) or not models:
        return None

    # Filter strictly to running text models (ignore inactive/dead units and music/image/video models)
    running_text: dict[str, dict[str, Any]] = {
        str(name): info
        for name, info in models.items()
        if isinstance(info, dict) and _is_omarchy_text_model(info) and _is_omarchy_model_running(info)
    }
    if not running_text:
        return None

    selected_name: str | None = None
    selected_info: dict[str, Any] | None = None

    if preferred_model and preferred_model != "auto" and preferred_model in running_text:
        selected_name = preferred_model
        selected_info = running_text[preferred_model]
    elif isinstance(data.get("last"), str) and data["last"] in running_text:
        selected_name = data["last"]
        selected_info = running_text[selected_name]
    else:
        selected_name, selected_info = next(iter(running_text.items()))

    if not selected_name or not isinstance(selected_info, dict):
        return None

    raw_url = (
        selected_info.get("base_url")
        or selected_info.get("endpoint")
        or selected_info.get("url")
    )
    if isinstance(raw_url, str) and raw_url.strip():
        base_url = raw_url.strip().rstrip("/")
        if not base_url.endswith("/v1"):
            base_url = f"{base_url}/v1"
    elif port := selected_info.get("port"):
        host = str(selected_info.get("host") or "127.0.0.1")
        base_url = f"http://{host}:{port}/v1"
    else:
        return None

    model_id = str(selected_info.get("model") or selected_info.get("id") or selected_name)
    return base_url, model_id


def create_llm_provider(config: OmadiveConfig) -> LLMProvider:
    """Create the configured LLM provider (Gemini, OpenAI, OpenRouter, Anthropic, Ollama, or Omarchy Models)."""
    provider_name = config.provider.provider.lower()
    model = config.provider.model or DEFAULT_PROVIDER_MODELS.get(provider_name, "gemini-3.5-flash-lite")

    if provider_name == "gemini":
        try:
            from omadive.providers.gemini import GeminiProvider
        except ImportError as exc:
            raise RuntimeError(
                "The 'gemini' provider requires the 'google-genai' package. "
                "Install it (e.g. `pip install google-genai` or `python-google-genai`) "
                "or switch provider (e.g. `OMADIVE_PROVIDER=ollama|openai|anthropic|omarchy`)."
            ) from exc
        return GeminiProvider(
            api_key=config.resolve_api_key(),
            model=model,
            temperature=config.provider.temperature,
        )

    if provider_name == "openai":
        return OpenAICompatibleProvider(
            name="openai",
            base_url=config.provider.base_url or "https://api.openai.com/v1",
            model=model,
            api_key=config.resolve_api_key(),
            require_api_key=True,
            supports_vision=True if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "openrouter":
        return OpenAICompatibleProvider(
            name="openrouter",
            base_url=config.provider.base_url or "https://openrouter.ai/api/v1",
            model=model,
            api_key=config.resolve_api_key(),
            require_api_key=True,
            supports_vision=True if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "anthropic":
        return AnthropicProvider(
            api_key=config.resolve_api_key(),
            model=model,
            base_url=config.provider.base_url or "https://api.anthropic.com",
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "ollama":
        resolved_ollama_model = model if model != "auto" else DEFAULT_PROVIDER_MODELS["ollama"]
        auto_vision = any(tok in resolved_ollama_model.lower() for tok in ("vl", "vision", "llava", "gemma3", "pixtral", "minicpm-v"))
        return OpenAICompatibleProvider(
            name="ollama",
            base_url=config.provider.base_url or "http://127.0.0.1:11434/v1",
            model=resolved_ollama_model,
            api_key=config.resolve_api_key() or "ollama",
            require_api_key=False,
            supports_vision=auto_vision if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "omarchy":
        if config.provider.base_url:
            base_url = config.provider.base_url
            resolved_model = model if model != "auto" else "local-model"
        else:
            discovered = discover_omarchy_model_endpoint(model)
            if discovered is None:
                raise RuntimeError(
                    "No running model found via `omarchy models status --json`. "
                    "Start one with `omarchy models use best text` or set provider.base_url."
                )
            base_url, resolved_model = discovered
        auto_vision = any(tok in resolved_model.lower() for tok in ("vl", "vision", "llava", "gemma3"))
        return OpenAICompatibleProvider(
            name="omarchy",
            base_url=base_url,
            model=resolved_model,
            api_key=config.resolve_api_key(),
            require_api_key=False,
            supports_vision=auto_vision if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    raise ValueError(f"Unsupported provider: {provider_name}")


def create_stt_provider(
    config: OmadiveConfig,
    *,
    llm_provider: LLMProvider | None = None,
) -> STTProvider | None:
    """Create the configured STT provider (or None when native multimodal audio is used)."""
    stt_name = config.provider.stt_provider.lower()
    if stt_name == "native":
        return None

    if stt_name == "auto":
        # Prefer native audio when supported (Gemini), otherwise automatically use local whisper-cli
        if llm_provider is not None and llm_provider.supports_native_audio:
            return None
        if llm_provider is None and config.provider.provider.lower() == "gemini":
            return None
        stt_name = "whisper-cli"

    if stt_name in {"whisper-cli", "whisper-local"}:
        return WhisperCliSTTProvider(
            whisper_bin=config.provider.whisper_bin,
            model_path=config.provider.whisper_model,
            language=config.provider.whisper_language,
            initial_prompt=config.provider.whisper_prompt,
            threads=config.provider.whisper_threads,
            no_gpu=config.provider.whisper_no_gpu,
            timeout_seconds=config.provider.timeout_seconds,
        )

    if stt_name in {"sherpa-onnx", "sensevoice"}:
        return SherpaOnnxSTTProvider(
            model_dir=config.provider.sherpa_model_dir,
            language=config.provider.whisper_language or config.language,
            threads=config.provider.whisper_threads,
            provider=config.provider.sherpa_provider,
        )

    if stt_name == "faster-whisper":
        return FasterWhisperSTTProvider(
            model=config.provider.faster_whisper_model,
            device=config.provider.faster_whisper_device,
            compute_type=config.provider.faster_whisper_compute_type,
            language=config.provider.whisper_language or config.language,
            initial_prompt=config.provider.whisper_prompt,
            threads=config.provider.whisper_threads,
        )

    if stt_name == "openai-whisper":
        base_url = (config.provider.stt_base_url or "https://api.openai.com/v1").rstrip("/")
        if config.provider.stt_api_key_env:
            raw_key = os.environ.get(config.provider.stt_api_key_env)
            api_key = raw_key.strip() if raw_key else None
        elif base_url.startswith("https://api.openai.com"):
            api_key = config.resolve_api_key(provider_override="openai")
        else:
            api_key = None
        return OpenAIWhisperSTTProvider(
            api_key=api_key,
            base_url=base_url,
            model=config.provider.stt_model,
            timeout_seconds=config.provider.timeout_seconds,
        )

    raise ValueError(f"Unsupported STT provider: {stt_name}")
