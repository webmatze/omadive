"""Factory for instantiating configured LLM and STT providers, including Omarchy local & Tailnet auto-discovery."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from dataclasses import dataclass
from typing import Any

from omadive.config import DEFAULT_PROVIDER_MODELS, OmadiveConfig
from omadive.providers.anthropic import AnthropicProvider
from omadive.providers.base import LLMProvider, STTProvider
from omadive.providers.omarchy_models import (
    OmarchyModelEndpoint,
    discover_omarchy_text_model,
    discover_omarchy_voice_model,
    ensure_omarchy_model_running,
    is_ollama_reachable,
)
from omadive.providers.openai_compat import OmarchyModelProvider, OpenAICompatibleProvider
from omadive.providers.stt import (
    FasterWhisperSTTProvider,
    OmarchyVoiceSTTProvider,
    OpenAIWhisperSTTProvider,
    SherpaOnnxSTTProvider,
    WhisperCliSTTProvider,
    discover_whisper_model,
)

DEFAULT_OLLAMA_URL = "http://127.0.0.1:11434/v1"
CLOUD_PROVIDERS: tuple[str, ...] = ("gemini", "openai", "anthropic", "openrouter")


def _cli_omarchy_status() -> dict[str, Any] | None:
    """Invoke `omarchy models status --json` using module-level shutil/subprocess (monkeypatch-friendly)."""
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
        data = json.loads(proc.stdout)
        return data if isinstance(data, dict) else None
    except json.JSONDecodeError:
        return None


def discover_omarchy_model_endpoint(
    preferred_model: str | None = None,
    *,
    include_stopped: bool = False,
) -> tuple[str, str] | None:
    """Inspect Omarchy local/Tailnet models and return `(base_url, model_name)` for a text model."""
    ep = discover_omarchy_text_model(
        preferred_model=preferred_model,
        include_stopped=include_stopped,
        cli_loader=_cli_omarchy_status,
    )
    if ep is None:
        return None
    return ep.endpoint, ep.model_id


@dataclass(frozen=True)
class AutoResolution:
    """Backend chosen for `provider='auto'`, including the exact endpoint so it is never re-discovered."""

    provider: str
    detail: str
    model: str
    endpoint: OmarchyModelEndpoint | None = None
    base_url: str | None = None
    ignored_model: str | None = None  # pinned model that doesn't belong to the chosen provider


def model_vendor(model: str) -> str | None:
    """Best-effort guess of which backend a pinned model name belongs to (None when unknown or unpinned)."""
    m = model.strip().lower()
    if not m or m == "auto":
        return None
    if m.startswith(("gemini-", "models/gemini-")):
        return "gemini"
    if m.startswith(("gpt-", "chatgpt-", "ft:gpt-", "o1-", "o3-", "o4-")) or m in {"o1", "o3"}:
        return "openai"
    if m.startswith("claude-"):
        return "anthropic"
    if m.startswith("hf.co/"):
        return "ollama"
    if "/" in m:
        return "openrouter"
    if ":" in m:
        return "ollama"
    return None


def resolve_auto(config: OmadiveConfig) -> AutoResolution:
    """Resolve `provider='auto'` without starting anything (priority: see `resolve_auto_provider`)."""
    pinned = config.provider.model
    vendor = model_vendor(pinned)
    is_pinned = pinned.strip().lower() not in {"", "auto"}

    def _with_model(provider: str, detail: str) -> AutoResolution:
        # Cloud APIs only get names known to be theirs; Ollama accepts arbitrary (also `namespace/model`) names
        if provider == "ollama":
            mismatched = vendor in {"gemini", "openai", "anthropic"}
        else:
            mismatched = is_pinned and vendor != provider
        if mismatched:
            return AutoResolution(
                provider,
                f"{detail}; ignoring model '{pinned}'",
                DEFAULT_PROVIDER_MODELS[provider],
                ignored_model=pinned,
            )
        return AutoResolution(provider, detail, pinned)

    # An explicit base_url is only ever contacted keyless; it is never combined with a cloud or Omarchy key
    base_url = config.provider.base_url
    if base_url and is_ollama_reachable(base_url):
        return AutoResolution("ollama", f"ollama-compatible server ({base_url})", pinned, base_url=base_url)

    clouds = [c for c in CLOUD_PROVIDERS if config.resolve_api_key(provider_override=c)]
    if vendor in {"gemini", "openai", "anthropic"} and vendor in clouds:
        return AutoResolution(vendor, f"{vendor} (API key detected, model '{pinned}')", pinned)

    def _with_omarchy(ep: OmarchyModelEndpoint) -> AutoResolution:
        where = f"tailnet:{ep.host}" if ep.remote else ("active" if ep.running else "auto-start")
        detail = f"omarchy models ({ep.model_id}, {where})"
        ignored = pinned if is_pinned and pinned.strip() not in {ep.recipe, ep.model_id} else None
        if ignored:
            detail += f"; ignoring model '{ignored}'"
        return AutoResolution("omarchy", detail, ep.model_id, endpoint=ep, ignored_model=ignored)

    cli_loaded = False
    cli_cache: dict[str, Any] | None = None

    def _cached_cli_status() -> dict[str, Any] | None:
        nonlocal cli_loaded, cli_cache
        if not cli_loaded:
            cli_cache = _cli_omarchy_status()
            cli_loaded = True
        return cli_cache

    if is_pinned:
        chosen = discover_omarchy_text_model(
            preferred_model=pinned,
            include_stopped=True,
            startable_only=True,
            exact=True,
            cli_loader=_cached_cli_status,
        )
        if chosen is not None:
            return _with_omarchy(chosen)

    ep = discover_omarchy_text_model(cli_loader=_cached_cli_status)
    if ep is not None:
        return _with_omarchy(ep)

    stopped = discover_omarchy_text_model(
        include_stopped=True,
        startable_only=True,
        cli_loader=_cached_cli_status,
    )

    if vendor == "ollama" and is_ollama_reachable(DEFAULT_OLLAMA_URL):
        return _with_model("ollama", f"ollama ({DEFAULT_OLLAMA_URL})")
    if clouds:
        cloud = vendor if vendor in clouds else clouds[0]
        return _with_model(cloud, f"{cloud} (API key detected)")
    if is_ollama_reachable(DEFAULT_OLLAMA_URL):
        return _with_model("ollama", f"ollama ({DEFAULT_OLLAMA_URL})")

    if stopped is not None:
        return _with_omarchy(stopped)

    skipped = discover_omarchy_text_model(include_stopped=True, cli_loader=_cached_cli_status)
    note = (
        f" Installed Omarchy model '{skipped.recipe}' was skipped because it cannot start right now "
        "(see `omarchy models status`)."
        if skipped is not None
        else ""
    )
    raise RuntimeError(
        "No AI provider is configured yet. Run `omadive setup --setup-omarchy` (recommended: zero API keys via "
        "`omarchy models`), start a local model with `omarchy models use best text`, or add GEMINI_API_KEY / "
        f"OPENAI_API_KEY / ANTHROPIC_API_KEY to ~/.config/omadive/.env.{note}"
    )


def resolve_auto_provider(config: OmadiveConfig) -> tuple[str, str]:
    """Resolve `provider='auto'` to `(provider, detail)` without starting anything.

    Priority:
    1. Explicit `base_url`, when reachable (contacted without any API key)
    2. Cloud vendor matching a pinned Gemini / OpenAI / Anthropic model name, when its key is set
    3. `omarchy models` text model pinned by name, when it is running or able to start
    4. Running `omarchy models` text model (local or verified paired Tailnet)
    5. Configured cloud API key (Gemini -> OpenAI -> Anthropic -> OpenRouter)
    6. Reachable local Ollama server (`http://127.0.0.1:11434/v1`)
    7. Installed-but-stopped `omarchy models` text model that is able to start
    """
    res = resolve_auto(config)
    return res.provider, res.detail


def discover_auto_voice_model(*, whisper_ready: bool) -> OmarchyModelEndpoint | None:
    """Omarchy voice model for `stt_provider='auto'`: a running one, or a startable one if whisper-cli isn't ready."""
    running = discover_omarchy_voice_model(include_stopped=False, cli_loader=_cli_omarchy_status)
    if running is not None or whisper_ready:
        return running
    return discover_omarchy_voice_model(
        include_stopped=True,
        startable_only=True,
        cli_loader=_cli_omarchy_status,
    )


def _create_concrete_llm_provider(
    config: OmadiveConfig,
    provider_name: str,
    model: str,
    *,
    endpoint: OmarchyModelEndpoint | None = None,
) -> LLMProvider:
    if provider_name == "gemini":
        try:
            from omadive.providers.gemini import GeminiProvider
        except ImportError as exc:
            raise RuntimeError(
                "The 'gemini' provider requires the 'google-genai' package. "
                "Install it (e.g. `pip install google-genai` or `python-google-genai`) "
                "or switch provider (e.g. `OMADIVE_PROVIDER=omarchy|ollama|openai|anthropic`)."
            ) from exc
        resolved_model = DEFAULT_PROVIDER_MODELS["gemini"] if (not model or model == "auto") else model
        return GeminiProvider(
            api_key=config.resolve_api_key(provider_override="gemini"),
            model=resolved_model,
            temperature=config.provider.temperature,
        )

    if provider_name == "openai":
        resolved_model = DEFAULT_PROVIDER_MODELS["openai"] if (not model or model == "auto") else model
        return OpenAICompatibleProvider(
            name="openai",
            base_url=config.provider.base_url or "https://api.openai.com/v1",
            model=resolved_model,
            api_key=config.resolve_api_key(provider_override="openai"),
            require_api_key=True,
            supports_vision=True if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "openrouter":
        resolved_model = DEFAULT_PROVIDER_MODELS["openrouter"] if (not model or model == "auto") else model
        return OpenAICompatibleProvider(
            name="openrouter",
            base_url=config.provider.base_url or "https://openrouter.ai/api/v1",
            model=resolved_model,
            api_key=config.resolve_api_key(provider_override="openrouter"),
            require_api_key=True,
            supports_vision=True if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "anthropic":
        resolved_model = DEFAULT_PROVIDER_MODELS["anthropic"] if (not model or model == "auto") else model
        return AnthropicProvider(
            api_key=config.resolve_api_key(provider_override="anthropic"),
            model=resolved_model,
            base_url=config.provider.base_url or "https://api.anthropic.com",
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "ollama":
        resolved_ollama_model = model if (model and model != "auto") else DEFAULT_PROVIDER_MODELS["ollama"]
        auto_vision = any(
            tok in resolved_ollama_model.lower() for tok in ("vl", "vision", "llava", "gemma3", "pixtral", "minicpm-v")
        )
        return OpenAICompatibleProvider(
            name="ollama",
            base_url=config.provider.base_url or "http://127.0.0.1:11434/v1",
            model=resolved_ollama_model,
            api_key=config.resolve_api_key(provider_override="ollama") or "ollama",
            require_api_key=False,
            supports_vision=auto_vision if config.provider.supports_vision is None else config.provider.supports_vision,
            temperature=config.provider.temperature,
            timeout_seconds=config.provider.timeout_seconds,
            extra_headers=config.provider.extra_headers,
        )

    if provider_name == "omarchy":
        api_key: str | None = config.resolve_api_key(provider_override="omarchy")
        ep: OmarchyModelEndpoint | None = None
        if endpoint is None and config.provider.base_url:
            base_url = config.provider.base_url
            resolved_model = model if (model and model != "auto") else "local-model"
        else:
            ep = endpoint or discover_omarchy_text_model(
                preferred_model=model,
                include_stopped=True,
                cli_loader=_cli_omarchy_status,
            )
            if ep is None:
                raise RuntimeError(
                    "No model found via `omarchy models`. "
                    "Set one up with `omarchy models use best text` (or `omadive setup --setup-omarchy`) "
                    "or set provider.base_url."
                )
            if not ep.running:
                ep = ensure_omarchy_model_running(ep)
            base_url = ep.endpoint
            resolved_model = ep.model_id
            # Never send this machine's key to a remote gateway (keyless pairings have no key at all)
            api_key = ep.api_key if ep.remote else (ep.api_key or api_key)
        auto_vision = any(tok in resolved_model.lower() for tok in ("vl", "vision", "llava", "gemma3"))
        common: dict[str, Any] = {
            "api_key": api_key,
            "supports_vision": (
                auto_vision if config.provider.supports_vision is None else config.provider.supports_vision
            ),
            "temperature": config.provider.temperature,
            "timeout_seconds": config.provider.timeout_seconds,
            "extra_headers": config.provider.extra_headers,
        }
        if ep is not None:
            return OmarchyModelProvider(endpoint=ep, **common)
        return OpenAICompatibleProvider(
            name="omarchy", base_url=base_url, model=resolved_model, require_api_key=False, **common
        )

    raise ValueError(f"Unsupported provider: {provider_name}")


def create_llm_provider(config: OmadiveConfig) -> LLMProvider:
    """Create the configured LLM provider (Auto, Omarchy Models, Gemini, OpenAI, OpenRouter, Anthropic, or Ollama)."""
    provider_name = config.provider.provider.lower()
    if provider_name == "auto":
        res = resolve_auto(config)
        # Keep provider="auto" in the copy (key lookup depends on it); only the resolved base_url may be used
        auto_config = config.model_copy(
            update={"provider": config.provider.model_copy(update={"base_url": res.base_url})}
        )
        return _create_concrete_llm_provider(auto_config, res.provider, res.model, endpoint=res.endpoint)
    model = config.provider.model or DEFAULT_PROVIDER_MODELS.get(provider_name, "auto")
    return _create_concrete_llm_provider(config, provider_name, model)


def create_stt_provider(
    config: OmadiveConfig,
    *,
    llm_provider: LLMProvider | None = None,
) -> STTProvider | None:
    """Create the configured STT provider (or None when native multimodal audio is used)."""
    stt_name = config.provider.stt_provider.lower()
    if stt_name == "native":
        return None

    effective_provider = (
        llm_provider.name.lower() if llm_provider is not None else config.provider.provider.lower()
    )

    if stt_name == "auto":
        # 1. Native multimodal audio when supported (Gemini)
        if llm_provider is not None and llm_provider.supports_native_audio:
            return None
        if llm_provider is None and effective_provider == "gemini":
            return None

        # 2. Running Omarchy voice server (local or verified Tailnet); a stopped one only if whisper-cli isn't ready
        whisper_ready = bool(
            shutil.which(config.provider.whisper_bin) and discover_whisper_model(config.provider.whisper_model)
        )
        voice_ep = discover_auto_voice_model(whisper_ready=whisper_ready)
        if voice_ep is not None:
            return OmarchyVoiceSTTProvider(
                endpoint=voice_ep,
                timeout_seconds=config.provider.timeout_seconds,
            )

        # 3. Local whisper-cli when installed + model available
        if whisper_ready:
            stt_name = "whisper-cli"
        # 4. OpenAI Whisper API only when already using OpenAI cloud (never leak local LLM audio to cloud)
        elif effective_provider == "openai" and config.resolve_api_key(provider_override="openai"):
            stt_name = "openai-whisper"
        else:
            stt_name = "whisper-cli"

    if stt_name == "omarchy-voice":
        voice_ep = discover_omarchy_voice_model(include_stopped=True, cli_loader=_cli_omarchy_status)
        return OmarchyVoiceSTTProvider(
            endpoint=voice_ep,
            timeout_seconds=config.provider.timeout_seconds,
        )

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
