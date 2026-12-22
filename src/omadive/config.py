"""Configuration management for Omadive (TOML file + environment overrides)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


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

    # Activation mode: "ptt" (Push-to-Talk, default), "vad" (always-on), or "live" (full-duplex streaming)
    activation_mode: Literal["ptt", "vad", "live"] = "ptt"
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
    # VAD backend for `vad` mode: "rms" (zero-dependency default) or "silero" (optional neural VAD)
    vad_backend: Literal["rms", "silero"] = "rms"
    vad_threshold: float = 0.5
    # Optional offline wake-word gate (`openWakeWord`) for hands-free `vad` mode
    wake_word_enabled: bool = False
    wake_word_models: list[str] = Field(default_factory=lambda: ["hey_jarvis"])
    wake_word_threshold: float = 0.5
    wake_word_window_seconds: float = 8.0


def default_state_dir() -> Path:
    xdg = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".local" / "state"
    return base / "omadive"


def default_audit_log_path() -> Path:
    return default_state_dir() / "history.jsonl"


DEFAULT_PROVIDER_MODELS: dict[str, str] = {
    "auto": "auto",
    "gemini": "gemini-3.5-flash-lite",
    "openai": "gpt-4.1-mini",
    "anthropic": "claude-sonnet-4-5",
    "openrouter": "google/gemini-2.5-flash",
    "ollama": "qwen2.5:7b",
    "omarchy": "auto",
}

STT_PROVIDERS: tuple[str, ...] = (
    "auto",
    "native",
    "omarchy-voice",
    "whisper-cli",
    "whisper-local",
    "sherpa-onnx",
    "sensevoice",
    "faster-whisper",
    "openai-whisper",
)


class ProviderConfig(BaseModel):
    """AI provider selection and model settings."""

    provider: Literal["auto", "gemini", "openai", "anthropic", "openrouter", "ollama", "omarchy"] = "auto"
    model: str = ""
    stt_provider: Literal[
        "auto",
        "native",
        "omarchy-voice",
        "whisper-cli",
        "whisper-local",
        "sherpa-onnx",
        "sensevoice",
        "faster-whisper",
        "openai-whisper",
    ] = "auto"
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float = 0.1
    max_tool_rounds: int = 6
    timeout_seconds: float = 60.0
    # Local whisper.cpp (`whisper-cli`) settings
    whisper_bin: str = "whisper-cli"
    whisper_model: str | None = None
    whisper_language: str | None = None
    whisper_prompt: str = (
        "Omarchy, Hyprland, Workspace, Terminal, Browser, Firefox, Chromium, Theme, "
        "Catppuccin, Everforest, Gruvbox, Nord, Rose Pine, Kanagawa, Matte Black, "
        "Nightlight, Fullscreen, Floating, Volume, Brightness, Reminder."
    )
    whisper_threads: int = 4
    whisper_no_gpu: bool = False
    # Optional local sherpa-onnx (SenseVoice-Small) & faster-whisper settings
    sherpa_model_dir: str | None = None
    sherpa_provider: str = "cpu"
    faster_whisper_model: str = "small"
    faster_whisper_device: str = "auto"
    faster_whisper_compute_type: str = "int8"
    # Optional OpenAI-compatible transcription endpoint settings
    stt_base_url: str | None = None
    stt_api_key_env: str | None = None
    stt_model: str = "whisper-1"
    # Optional capability override (None = auto: False for omarchy text models, True for multimodal APIs)
    supports_vision: bool | None = None
    # Real-time bidirectional voice streaming (`omadive mode live`) settings
    live_model: str | None = None
    live_voice: str | None = None
    live_audio_output: bool = True
    extra_headers: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _apply_default_model(self) -> ProviderConfig:
        if not self.model or not self.model.strip():
            self.model = DEFAULT_PROVIDER_MODELS.get(self.provider, "auto")
        return self


class SafetyConfig(BaseModel):
    """Execution guardrails, circuit breakers, audit logging, and confirmation behavior."""

    mode: Literal["standard", "permissive", "dry-run"] = "standard"
    allow_close_window: bool = True
    confirm_destructive: bool = True
    confirm_pointer: bool = False
    confirm_tools: list[str] = Field(default_factory=list)
    confirm_timeout_seconds: float = 30.0
    max_steps: int = 15
    max_consecutive_errors: int = 3
    notify_on_action: bool = False
    osd_feedback: bool = True
    speak_replies: bool = False
    tts_voice: str | None = None
    audit_log: bool = True
    audit_log_path: Path = Field(default_factory=default_audit_log_path)
    audit_max_bytes: int = 5 * 1024 * 1024
    audit_backup_count: int = 3
    coding_agent: Literal["auto", "omarchy", "claude", "codex", "opencode", "gemini", "agy"] = "auto"


class MemoryConfig(BaseModel):
    """Short-term cross-app session memory configuration."""

    enabled: bool = True
    max_turns: int = 6


class FastPathAction(BaseModel):
    """Single deterministic tool invocation inside a user-defined voice macro."""

    tool: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class FastPathMacro(BaseModel):
    """User-defined instant voice macro executed locally with zero LLM tokens."""

    phrases: list[str]
    actions: list[FastPathAction]
    reply: str = ""


class FastPathConfig(BaseModel):
    """Deterministic <30ms pre-router for unambiguous everyday commands and custom macros."""

    enabled: bool = True
    macros: list[FastPathMacro] = Field(default_factory=list)


MOTOR_TRANSPORTS: tuple[str, ...] = ("auto", "websocket", "mcp")


class MotorConfig(BaseModel):
    """Pluggable live vision-motor worker configuration (e.g. Dexter-1 0.8B / Valen-Decision-1.5)."""

    # Endpoint URL (ws://, wss://, http://, https://, stdio:<cmd>) or "auto" for `omarchy models` discovery
    endpoint: str | None = None
    transport: Literal["auto", "websocket", "mcp"] = "auto"
    model_hint: str = "dexter-1"
    mcp_tool_name: str = "motor_step"
    api_key_env: str | None = None
    allow_keyboard: bool = False
    target_fps: float = 5.0
    max_steps: int = 40
    max_duration_seconds: float = 20.0
    min_confidence: float = 0.35
    frame_max_width: int = 960
    timeout_seconds: float = 10.0


class OmadiveConfig(BaseModel):
    """Top-level Omadive runtime configuration."""

    language: str = "en"
    socket_path: Path = Field(default_factory=default_socket_path)
    provider: ProviderConfig = Field(default_factory=ProviderConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    safety: SafetyConfig = Field(default_factory=SafetyConfig)
    memory: MemoryConfig = Field(default_factory=MemoryConfig)
    fast_path: FastPathConfig = Field(default_factory=FastPathConfig)
    motor: MotorConfig = Field(default_factory=MotorConfig)

    def resolve_api_key(self, *, provider_override: str | None = None) -> str | None:
        """Resolve the API key for the active provider from environment variables."""
        prov = (provider_override or self.provider.provider).lower()
        configured = self.provider.provider.lower()
        # `api_key_env` without an explicit provider predates `auto`, when the default was Gemini
        use_custom_env = provider_override is None or prov == configured or (configured == "auto" and prov == "gemini")
        if prov == "ollama":
            return os.environ.get(self.provider.api_key_env).strip() if (
                use_custom_env and self.provider.api_key_env and os.environ.get(self.provider.api_key_env)
            ) else None
        candidates: list[str] = []
        if use_custom_env and self.provider.api_key_env:
            candidates.append(self.provider.api_key_env)
        if prov == "omarchy":
            candidates.extend(["OMARCHY_MODELS_API_KEY", "OMADIVE_OMARCHY_API_KEY"])
        elif prov == "gemini":
            candidates.extend(["GEMINI_API_KEY", "GOOGLE_API_KEY"])
        elif prov == "openai":
            candidates.append("OPENAI_API_KEY")
        elif prov == "anthropic":
            candidates.append("ANTHROPIC_API_KEY")
        elif prov == "openrouter":
            candidates.append("OPENROUTER_API_KEY")
        for env_name in candidates:
            value = os.environ.get(env_name)
            if value:
                return value.strip()
        if prov == "omarchy":
            xdg = os.environ.get("XDG_CONFIG_HOME")
            cfg_root = Path(xdg) if xdg else Path.home() / ".config"
            key_file = cfg_root / "omarchy" / "agent-local" / "key"
            if key_file.is_file():
                try:
                    raw = key_file.read_text(encoding="utf-8").strip()
                    if raw:
                        return raw
                except OSError:
                    pass
        return None


def _parse_bool_env(raw: str) -> bool:
    return raw.strip().lower() in {"1", "true", "yes", "on"}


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
    model_explicit = bool((data.get("provider") or {}).get("model"))

    # Environment overrides
    if env_provider := os.environ.get("OMADIVE_PROVIDER"):
        prov = env_provider.strip().lower()
        cfg.provider.provider = prov  # type: ignore[assignment]
        if not model_explicit and not os.environ.get("OMADIVE_MODEL"):
            cfg.provider.model = DEFAULT_PROVIDER_MODELS.get(prov, cfg.provider.model)
    if env_model := os.environ.get("OMADIVE_MODEL"):
        cfg.provider.model = env_model.strip()
    if env_stt := os.environ.get("OMADIVE_STT_PROVIDER"):
        norm_stt = env_stt.strip().lower()
        if norm_stt not in STT_PROVIDERS:
            raise ValueError(
                f"Invalid OMADIVE_STT_PROVIDER='{env_stt}'. Expected one of: {', '.join(sorted(STT_PROVIDERS))}."
            )
        cfg.provider.stt_provider = norm_stt  # type: ignore[assignment]
    if env_sherpa_model := os.environ.get("OMADIVE_SHERPA_MODEL"):
        cfg.provider.sherpa_model_dir = env_sherpa_model.strip()
    if env_fw_model := os.environ.get("OMADIVE_FASTER_WHISPER_MODEL"):
        cfg.provider.faster_whisper_model = env_fw_model.strip()
    if env_base_url := os.environ.get("OMADIVE_BASE_URL"):
        cfg.provider.base_url = env_base_url.strip()
    if env_whisper_bin := os.environ.get("OMADIVE_WHISPER_BIN"):
        cfg.provider.whisper_bin = env_whisper_bin.strip()
    if env_whisper_model := os.environ.get("OMADIVE_WHISPER_MODEL"):
        cfg.provider.whisper_model = env_whisper_model.strip()
    if env_whisper_lang := os.environ.get("OMADIVE_WHISPER_LANGUAGE"):
        cfg.provider.whisper_language = env_whisper_lang.strip()
    if env_whisper_prompt := os.environ.get("OMADIVE_WHISPER_PROMPT"):
        cfg.provider.whisper_prompt = env_whisper_prompt.strip()
    if env_whisper_no_gpu := os.environ.get("OMADIVE_WHISPER_NO_GPU"):
        cfg.provider.whisper_no_gpu = _parse_bool_env(env_whisper_no_gpu)
    if env_vision := os.environ.get("OMADIVE_SUPPORTS_VISION"):
        cfg.provider.supports_vision = _parse_bool_env(env_vision)
    if env_live_model := os.environ.get("OMADIVE_LIVE_MODEL"):
        cfg.provider.live_model = env_live_model.strip()
    if env_live_voice := os.environ.get("OMADIVE_LIVE_VOICE"):
        cfg.provider.live_voice = env_live_voice.strip()
    if env_live_audio := os.environ.get("OMADIVE_LIVE_AUDIO_OUTPUT"):
        cfg.provider.live_audio_output = _parse_bool_env(env_live_audio)
    if env_lang := os.environ.get("OMADIVE_LANGUAGE"):
        cfg.language = env_lang.strip()
    if env_safety := os.environ.get("OMADIVE_SAFETY_MODE"):
        cfg.safety.mode = env_safety.strip().lower()  # type: ignore[assignment]
    if env_confirm := os.environ.get("OMADIVE_CONFIRM_DESTRUCTIVE"):
        cfg.safety.confirm_destructive = _parse_bool_env(env_confirm)
    if env_confirm_ptr := os.environ.get("OMADIVE_CONFIRM_POINTER"):
        cfg.safety.confirm_pointer = _parse_bool_env(env_confirm_ptr)
    if env_osd := os.environ.get("OMADIVE_OSD_FEEDBACK"):
        cfg.safety.osd_feedback = _parse_bool_env(env_osd)
    if env_tts := os.environ.get("OMADIVE_SPEAK_REPLIES"):
        cfg.safety.speak_replies = _parse_bool_env(env_tts)
    if env_tts_voice := os.environ.get("OMADIVE_TTS_VOICE"):
        cfg.safety.tts_voice = env_tts_voice.strip()
    if env_audit := os.environ.get("OMADIVE_AUDIT_LOG"):
        cfg.safety.audit_log = _parse_bool_env(env_audit)
    if env_audit_max := os.environ.get("OMADIVE_AUDIT_MAX_BYTES"):
        cfg.safety.audit_max_bytes = max(0, int(env_audit_max.strip()))
    if env_coding_agent := os.environ.get("OMADIVE_CODING_AGENT"):
        norm_ca = env_coding_agent.strip().lower()
        allowed_ca = {"auto", "claude", "codex", "opencode", "gemini", "agy", "omarchy"}
        if norm_ca not in allowed_ca:
            raise ValueError(
                f"Invalid OMADIVE_CODING_AGENT='{env_coding_agent}'. "
                f"Expected one of: {', '.join(sorted(allowed_ca))}."
            )
        cfg.safety.coding_agent = norm_ca  # type: ignore[assignment]
    if env_mem := os.environ.get("OMADIVE_MEMORY_TURNS"):
        cfg.memory.max_turns = max(0, int(env_mem.strip()))
    if env_fp := os.environ.get("OMADIVE_FAST_PATH"):
        cfg.fast_path.enabled = _parse_bool_env(env_fp)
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
    if env_vad_backend := os.environ.get("OMADIVE_VAD_BACKEND"):
        norm_vb = env_vad_backend.strip().lower()
        if norm_vb not in {"rms", "silero"}:
            raise ValueError(f"Invalid OMADIVE_VAD_BACKEND='{env_vad_backend}'. Expected 'rms' or 'silero'.")
        cfg.audio.vad_backend = norm_vb  # type: ignore[assignment]
    if env_vad_thresh := os.environ.get("OMADIVE_VAD_THRESHOLD"):
        cfg.audio.vad_threshold = float(env_vad_thresh.strip())
    if env_wake := os.environ.get("OMADIVE_WAKE_WORD"):
        cfg.audio.wake_word_enabled = _parse_bool_env(env_wake)
    if env_wake_models := os.environ.get("OMADIVE_WAKE_WORD_MODELS"):
        cfg.audio.wake_word_models = [m.strip() for m in env_wake_models.split(",") if m.strip()]
    if env_wake_thresh := os.environ.get("OMADIVE_WAKE_WORD_THRESHOLD"):
        cfg.audio.wake_word_threshold = float(env_wake_thresh.strip())
    if env_wake_window := os.environ.get("OMADIVE_WAKE_WORD_WINDOW_SECONDS"):
        cfg.audio.wake_word_window_seconds = float(env_wake_window.strip())
    if env_motor_ep := os.environ.get("OMADIVE_MOTOR_ENDPOINT"):
        cfg.motor.endpoint = env_motor_ep.strip()
    if env_motor_transport := os.environ.get("OMADIVE_MOTOR_TRANSPORT"):
        norm_mt = env_motor_transport.strip().lower()
        if norm_mt not in MOTOR_TRANSPORTS:
            raise ValueError(
                f"Invalid OMADIVE_MOTOR_TRANSPORT='{env_motor_transport}'. "
                f"Expected one of: {', '.join(MOTOR_TRANSPORTS)}."
            )
        cfg.motor.transport = norm_mt  # type: ignore[assignment]
    if env_motor_model := os.environ.get("OMADIVE_MOTOR_MODEL"):
        cfg.motor.model_hint = env_motor_model.strip()
    if env_motor_tool := os.environ.get("OMADIVE_MOTOR_MCP_TOOL"):
        cfg.motor.mcp_tool_name = env_motor_tool.strip()
    if env_motor_key := os.environ.get("OMADIVE_MOTOR_API_KEY_ENV"):
        cfg.motor.api_key_env = env_motor_key.strip()
    if env_motor_fps := os.environ.get("OMADIVE_MOTOR_FPS"):
        cfg.motor.target_fps = float(env_motor_fps.strip())
    if env_motor_steps := os.environ.get("OMADIVE_MOTOR_MAX_STEPS"):
        cfg.motor.max_steps = max(1, int(env_motor_steps.strip()))
    if env_motor_conf := os.environ.get("OMADIVE_MOTOR_MIN_CONFIDENCE"):
        cfg.motor.min_confidence = float(env_motor_conf.strip())
    if env_motor_kb := os.environ.get("OMADIVE_MOTOR_ALLOW_KEYBOARD"):
        cfg.motor.allow_keyboard = _parse_bool_env(env_motor_kb)

    return cfg
