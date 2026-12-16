"""Configuration management for Omadive (TOML file + environment overrides)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


def default_config_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg) if xdg else Path.home() / ".config"
    return base / "omadive" / "config.toml"


def default_socket_path() -> Path:
    runtime = os.environ.get("XDG_RUNTIME_DIR")
    if runtime:
        return Path(runtime) / "omadive.sock"
    return Path("/tmp") / f"omadive-{os.getuid()}.sock"


class AudioConfig(BaseModel):
    """PipeWire audio capture, Push-to-Talk, and speech endpointing configuration."""

    # Activation mode: "ptt" (Push-to-Talk, default) or "vad" (continuous voice detection)
    activation_mode: Literal["ptt", "vad"] = "ptt"
    sample_rate: int = 16000
    channels: int = 1
    frame_ms: int = 20
    # Minimum RMS amplitude (int16 scale 0..32767) to trigger speech onset / validate PTT speech
    speech_threshold: int = 300
    # Minimum ratio above adaptive background noise floor to trigger speech onset
    noise_multiplier: float = 2.2
    # Hysteresis ratio while already speaking (keeps soft syllables from cutting off)
    continue_ratio: float = 0.5
    # Pre-roll audio kept before speech onset (milliseconds)
    pre_roll_ms: int = 450
    # Silence duration required to end an utterance in VAD mode (milliseconds)
    silence_ms: int = 1600
    # Minimum speech duration to send to AI in VAD mode (milliseconds)
    min_speech_ms: int = 250
    # Maximum single utterance length in VAD mode (seconds)
    max_utterance_seconds: float = 25.0
    # Minimum Push-to-Talk hold duration (discards accidental taps / short Ctrl+C chords)
    ptt_min_ms: int = 350
    # Require audible speech energy above speech_threshold before sending a PTT clip
    ptt_require_speech: bool = True
    # Safety cap for maximum Push-to-Talk recording length (seconds)
    ptt_max_seconds: float = 25.0
    # Audio capture backend: "pw-record" (PipeWire native) or "parec" (pipewire-pulse)
    backend: Literal["pw-record", "parec"] = "pw-record"
    # Optional PipeWire node/target or Pulse source name (None = system default mic)
    pw_target: str | None = None


class ProviderConfig(BaseModel):
    """AI provider selection and model settings."""

    provider: Literal["gemini", "openai", "anthropic", "ollama"] = "gemini"
    model: str = "gemini-3.5-flash-lite"
    stt_provider: Literal["native", "whisper-local", "openai-whisper"] = "native"
    api_key_env: str = "GEMINI_API_KEY"
    base_url: str | None = None
    temperature: float = 0.1
    max_tool_rounds: int = 6


class SafetyConfig(BaseModel):
    """Execution guardrails and confirmation behavior."""

    mode: Literal["standard", "permissive", "dry-run"] = "standard"
    allow_close_window: bool = True
    notify_on_action: bool = False


class OmadiveConfig(BaseModel):
    """Top-level Omadive runtime configuration."""

    language: str = "en"
    socket_path: Path = Field(default_factory=default_socket_path)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)

    def resolve_api_key(self) -> str | None:
        """Resolve the API key for the active provider from environment variables."""
        if self.provider.provider == "ollama":
            return None
        candidates = [self.provider.api_key_env]
        if self.provider.provider == "gemini":
            candidates.extend(["GEMINI_API_KEY", "GOOGLE_API_KEY"])
        elif self.provider.provider == "openai":
            candidates.append("OPENAI_API_KEY")
        elif self.provider.provider == "anthropic":
            candidates.append("ANTHROPIC_API_KEY")
        for env_name in candidates:
            value = os.environ.get(env_name)
            if value:
                return value.strip()
        return None


def _load_dotenv(path: Path) -> None:
    """Load simple KEY=VALUE lines from a .env file without overriding existing env vars."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def load_config(config_path: Path | None = None) -> OmadiveConfig:
    """Load configuration from .env, TOML config file, and OMADIVE_* environment variables."""
    _load_dotenv(Path.cwd() / ".env")
    path = config_path or default_config_path()
    _load_dotenv(path.parent / ".env")

    data: dict[str, Any] = {}
    if path.is_file():
        with path.open("rb") as f:
            data = tomllib.load(f)

    cfg = OmadiveConfig.model_validate(data)

    # Environment overrides
    if env_provider := os.environ.get("OMADIVE_PROVIDER"):
        cfg.provider.provider = env_provider.strip().lower()  # type: ignore[assignment]
    if env_model := os.environ.get("OMADIVE_MODEL"):
        cfg.provider.model = env_model.strip()
    if env_stt := os.environ.get("OMADIVE_STT_PROVIDER"):
        cfg.provider.stt_provider = env_stt.strip().lower()  # type: ignore[assignment]
    if env_base_url := os.environ.get("OMADIVE_BASE_URL"):
        cfg.provider.base_url = env_base_url.strip()
    if env_lang := os.environ.get("OMADIVE_LANGUAGE"):
        cfg.language = env_lang.strip()
    if env_safety := os.environ.get("OMADIVE_SAFETY_MODE"):
        cfg.safety.mode = env_safety.strip().lower()  # type: ignore[assignment]
    if env_sock := os.environ.get("OMADIVE_SOCKET"):
        cfg.socket_path = Path(env_sock.strip())
    if env_mode := os.environ.get("OMADIVE_MODE"):
        cfg.audio.activation_mode = env_mode.strip().lower()  # type: ignore[assignment]
    if env_ptt_min := os.environ.get("OMADIVE_PTT_MIN_MS"):
        cfg.audio.ptt_min_ms = int(env_ptt_min.strip())
    if env_pw_target := os.environ.get("OMADIVE_PW_TARGET"):
        cfg.audio.pw_target = env_pw_target.strip()
    if env_audio_backend := os.environ.get("OMADIVE_AUDIO_BACKEND"):
        cfg.audio.backend = env_audio_backend.strip().lower()  # type: ignore[assignment]
    if env_silence_ms := os.environ.get("OMADIVE_SILENCE_MS"):
        cfg.audio.silence_ms = int(env_silence_ms.strip())
    if env_speech_thresh := os.environ.get("OMADIVE_SPEECH_THRESHOLD"):
        cfg.audio.speech_threshold = int(env_speech_thresh.strip())

    return cfg
