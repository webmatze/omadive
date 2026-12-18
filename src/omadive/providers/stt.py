"""Speech-to-Text providers: local whisper.cpp, sherpa-onnx (SenseVoice), faster-whisper, and OpenAI Whisper API."""

from __future__ import annotations

import array
import asyncio
import importlib
import io
import os
import re
import shutil
import tempfile
import threading
import wave
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from omadive.providers.base import STTProvider
from omadive.providers.http import post_multipart
from omadive.tools.registry import run_subprocess

SubprocessFn = Callable[..., Awaitable[tuple[int, str, str]]]
MultipartPostFn = Callable[..., Awaitable[dict[str, Any]]]

# Common non-speech hallucination markers emitted by whisper.cpp / SenseVoice on silence or background noise
_WHISPER_NOISE_RE = re.compile(
    r"(\[(?:blank_audio|silence|music|noise|inaudible|laughter|applause)\]|"
    r"\((?:blank audio|silence|music|noise|inaudible|laughter|applause)\)|"
    r"<\|[^|>]+\|>|[♪♫]+)",
    re.IGNORECASE,
)


def clean_whisper_transcript(raw: str) -> str:
    """Strip whisper.cpp non-speech markers and collapse whitespace."""
    cleaned = _WHISPER_NOISE_RE.sub(" ", raw)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def discover_whisper_model(explicit_path: str | None = None) -> Path | None:
    """Locate a local ggml Whisper model file for whisper-cli."""
    if explicit_path:
        p = Path(explicit_path).expanduser()
        return p if p.is_file() else None

    if env_model := os.environ.get("OMADIVE_WHISPER_MODEL"):
        p = Path(env_model).expanduser()
        if p.is_file():
            return p

    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    search_dirs = [
        xdg_data / "omadive" / "models",
        xdg_data / "whisper",
        xdg_data / "whisper.cpp",
        xdg_cache / "whisper",
        Path("/usr/share/whisper.cpp"),
        Path("/usr/share/whisper"),
        Path("/usr/share/omarchy/models"),
    ]
    preferred_names = [
        "ggml-large-v3-turbo-q5_0.bin",
        "ggml-large-v3-turbo.bin",
        "ggml-large-v3-q5_0.bin",
        "ggml-medium-q5_0.bin",
        "ggml-medium.bin",
        "ggml-small-q5_1.bin",
        "ggml-small.bin",
        "ggml-small.en.bin",
        "ggml-base.bin",
        "ggml-base.en.bin",
        "ggml-tiny.bin",
        "ggml-tiny.en.bin",
    ]
    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for name in preferred_names:
            candidate = directory / name
            if candidate.is_file():
                return candidate
        for candidate in sorted(directory.glob("ggml-*.bin")):
            if candidate.is_file():
                return candidate
    return None


class WhisperCliSTTProvider(STTProvider):
    """Zero-dependency offline STT provider backed by Omarchy's preinstalled `whisper-cli` (whisper.cpp)."""

    name = "whisper-cli"

    def __init__(
        self,
        *,
        whisper_bin: str = "whisper-cli",
        model_path: str | None = None,
        language: str | None = None,
        initial_prompt: str | None = None,
        threads: int = 4,
        no_gpu: bool = False,
        timeout_seconds: float = 45.0,
        runner: SubprocessFn = run_subprocess,
    ) -> None:
        self.whisper_bin = whisper_bin
        self.explicit_model_path = model_path
        self.default_language = language
        self.initial_prompt = initial_prompt
        self.threads = max(1, int(threads))
        self.no_gpu = no_gpu
        self.timeout_seconds = timeout_seconds
        self._runner = runner

    def resolve_model(self) -> Path:
        found = discover_whisper_model(self.explicit_model_path)
        if found is None:
            hint_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "omadive" / "models"
            raise RuntimeError(
                "Local Whisper model not found for whisper-cli. "
                f"Download a ggml model (e.g. ggml-base.bin) to {hint_dir}/ "
                "or set OMADIVE_WHISPER_MODEL=/path/to/ggml-base.bin."
            )
        return found

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> str:
        if not audio_bytes:
            return ""

        resolved_bin = shutil.which(self.whisper_bin) or self.whisper_bin
        model = self.resolve_model()

        with tempfile.NamedTemporaryFile(prefix="omadive-stt-", suffix=".wav", delete=False) as tmp:
            tmp.write(audio_bytes)
            wav_path = Path(tmp.name)

        try:
            cmd = [
                resolved_bin,
                "-m",
                str(model),
                "-f",
                str(wav_path),
                "-t",
                str(self.threads),
                "-nt",
                "-np",
                "-sns",
            ]
            if self.no_gpu:
                cmd.append("-ng")
            lang = (self.default_language or language or "").strip()
            if ".en." in model.name.lower():
                lang = "en"
            if lang:
                cmd.extend(["-l", lang])
            if self.initial_prompt and self.initial_prompt.strip():
                cmd.extend(["--prompt", self.initial_prompt.strip()])

            rc, stdout, stderr = await self._runner(cmd, timeout=self.timeout_seconds)
            if rc != 0:
                raise RuntimeError(
                    f"whisper-cli failed (exit {rc}): {stderr or stdout or 'unknown error'}"
                )
            return clean_whisper_transcript(stdout)
        finally:
            try:
                wav_path.unlink(missing_ok=True)
            except OSError:
                pass


class OpenAIWhisperSTTProvider(STTProvider):
    """STT provider for OpenAI-compatible /v1/audio/transcriptions endpoints (OpenAI, Groq, local Whisper servers)."""

    name = "openai-whisper"

    def __init__(
        self,
        *,
        api_key: str | None = None,
        base_url: str = "https://api.openai.com/v1",
        model: str = "whisper-1",
        timeout_seconds: float = 45.0,
        http_post_multipart: MultipartPostFn = post_multipart,
    ) -> None:
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout_seconds = timeout_seconds
        self._http_post = http_post_multipart

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> str:
        if not audio_bytes:
            return ""
        url = f"{self.base_url}/audio/transcriptions"
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        fields: dict[str, str] = {"model": self.model}
        if language and language.strip() and language.strip().lower() != "auto":
            fields["language"] = language.strip()
        data = await self._http_post(
            url,
            fields=fields,
            files={"file": ("command.wav", audio_bytes, mime_type)},
            headers=headers,
            timeout=self.timeout_seconds,
        )
        return clean_whisper_transcript(str(data.get("text", "")))


def _decode_wav_to_float32_mono(wav_bytes: bytes) -> tuple[list[float], int]:
    """Decode WAV bytes (16-bit PCM) into normalized mono float samples in [-1.0, 1.0] using stdlib only."""
    with wave.open(io.BytesIO(wav_bytes), "rb") as wf:
        sample_rate = wf.getframerate()
        channels = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw_frames = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f"Unsupported WAV sample width ({sampwidth * 8}-bit); expected 16-bit PCM.")
    pcm = array.array("h")
    pcm.frombytes(raw_frames[: len(raw_frames) - (len(raw_frames) % 2)])
    if not pcm:
        return [], sample_rate
    if channels > 1:
        mono: list[float] = []
        for idx in range(0, len(pcm) - channels + 1, channels):
            avg = sum(pcm[idx : idx + channels]) / channels
            mono.append(avg / 32768.0)
        return mono, sample_rate
    return [s / 32768.0 for s in pcm], sample_rate


def _normalize_iso_language(raw: str | None) -> str | None:
    """Normalize locale strings (e.g. 'de_DE.UTF-8', 'en-US') to a lowercase ISO language code."""
    if not raw:
        return None
    cleaned = raw.strip()
    if not cleaned:
        return None
    cleaned = cleaned.split(".", 1)[0].split("@", 1)[0]
    primary = re.split(r"[-_]", cleaned, maxsplit=1)[0].strip().lower()
    if not primary or primary == "auto":
        return None
    return primary


def _resolve_sherpa_candidate(cand: Path, *, allow_any_onnx: bool) -> tuple[Path, Path] | None:
    if cand.is_file() and cand.suffix == ".onnx":
        tokens = cand.parent / "tokens.txt"
        if tokens.is_file():
            return cand, tokens
        return None
    if not cand.is_dir():
        return None
    tokens = cand / "tokens.txt"
    if not tokens.is_file():
        return None
    for model_name in ("model.int8.onnx", "model.onnx"):
        model_file = cand / model_name
        if model_file.is_file():
            return model_file, tokens
    if allow_any_onnx:
        for model_file in sorted(cand.glob("*.onnx")):
            if model_file.is_file():
                return model_file, tokens
    return None


def discover_sherpa_model(explicit_dir: str | None = None) -> tuple[Path, Path] | None:
    """Locate a local sherpa-onnx SenseVoice model directory containing `(model_onnx, tokens_txt)`."""
    explicit = (explicit_dir or "").strip()
    env_dir = (os.environ.get("OMADIVE_SHERPA_MODEL") or "").strip()
    if explicit or env_dir:
        # When an explicit model path is configured, validate only that path and never silently fall back.
        target = Path(explicit or env_dir).expanduser()
        return _resolve_sherpa_candidate(target, allow_any_onnx=True)

    xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    search_roots = [
        xdg_data / "omadive" / "models",
        xdg_data / "sherpa-onnx",
        Path("/usr/share/sherpa-onnx"),
    ]
    for root in search_roots:
        if not root.is_dir():
            continue
        if found := _resolve_sherpa_candidate(root, allow_any_onnx=False):
            return found
        try:
            for sub in sorted(root.iterdir()):
                if sub.is_dir() and any(tok in sub.name.lower() for tok in ("sense-voice", "sensevoice")):
                    if found := _resolve_sherpa_candidate(sub, allow_any_onnx=False):
                        return found
        except OSError:
            continue
    return None


class SherpaOnnxSTTProvider(STTProvider):
    """Ultra-low-latency (~20-40ms) local offline STT backed by sherpa-onnx (SenseVoice-Small int8)."""

    name = "sherpa-onnx"

    def __init__(
        self,
        *,
        model_dir: str | None = None,
        language: str | None = None,
        threads: int = 4,
        provider: str = "cpu",
        recognizer_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.explicit_model_dir = model_dir
        self.default_language = language
        self.threads = max(1, int(threads))
        self.provider = (provider or "cpu").strip().lower()
        self._recognizer_factory = recognizer_factory
        self._recognizer: Any | None = None
        self._lock = threading.Lock()

    def _get_recognizer(self, language: str | None) -> Any:
        if self._recognizer is not None:
            return self._recognizer
        if self._recognizer_factory is not None:
            self._recognizer = self._recognizer_factory(language=language)
            return self._recognizer

        found = discover_sherpa_model(self.explicit_model_dir)
        if found is None:
            hint_dir = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / "omadive" / "models"
            raise RuntimeError(
                "Local sherpa-onnx SenseVoice model not found. Download e.g. "
                "`sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17` (containing model.int8.onnx & tokens.txt) "
                f"into {hint_dir}/ or set OMADIVE_SHERPA_MODEL=/path/to/model-dir."
            )
        model_path, tokens_path = found

        try:
            sherpa_onnx = importlib.import_module("sherpa_onnx")
        except ImportError as exc:
            raise RuntimeError(
                "The 'sherpa-onnx' STT backend requires the optional `sherpa-onnx` package. "
                "Install it with `uv pip install sherpa-onnx`."
            ) from exc

        lang = _normalize_iso_language(self.default_language or language) or "auto"
        if lang not in {"auto", "zh", "en", "yue", "ja", "ko"}:
            # SenseVoice-Small officially supports zh, en, yue, ja, and ko; fall back to "auto"
            # (for German or broader multilingual recognition, use `faster-whisper` or `whisper-cli`).
            lang = "auto"

        self._recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(model_path),
            tokens=str(tokens_path),
            num_threads=self.threads,
            use_itn=True,
            language=lang,
            provider=self.provider,
        )
        return self._recognizer

    def _transcribe_sync(self, audio_bytes: bytes, language: str | None) -> str:
        samples, sample_rate = _decode_wav_to_float32_mono(audio_bytes)
        if not samples:
            return ""
        with self._lock:
            recognizer = self._get_recognizer(language)
            stream = recognizer.create_stream()
            stream.accept_waveform(sample_rate, samples)
            recognizer.decode_stream(stream)
            text = str(getattr(stream.result, "text", "") or "")
        return clean_whisper_transcript(text)

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> str:
        if not audio_bytes:
            return ""
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, language)


class FasterWhisperSTTProvider(STTProvider):
    """Low-latency local CTranslate2 Whisper STT provider backed by optional `faster-whisper`."""

    name = "faster-whisper"

    def __init__(
        self,
        *,
        model: str = "small",
        device: str = "auto",
        compute_type: str = "int8",
        language: str | None = None,
        initial_prompt: str | None = None,
        threads: int = 4,
        model_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_name = (model or "small").strip()
        self.device = (device or "auto").strip()
        self.compute_type = (compute_type or "int8").strip()
        self.default_language = language
        self.initial_prompt = initial_prompt
        self.threads = max(1, int(threads))
        self._model_factory = model_factory
        self._model: Any | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> Any:
        if self._model is not None:
            return self._model
        if self._model_factory is not None:
            self._model = self._model_factory()
            return self._model
        try:
            fw = importlib.import_module("faster_whisper")
        except ImportError as exc:
            raise RuntimeError(
                "The 'faster-whisper' STT backend requires the optional `faster-whisper` package. "
                "Install it with `uv pip install faster-whisper` (or `pip install 'omadive[local]'`)."
            ) from exc

        self._model = fw.WhisperModel(
            self.model_name,
            device=self.device,
            compute_type=self.compute_type,
            cpu_threads=self.threads,
        )
        return self._model

    def _transcribe_sync(self, audio_bytes: bytes, language: str | None) -> str:
        with self._lock:
            model = self._get_model()
            kwargs: dict[str, Any] = {"vad_filter": True}
            lang = _normalize_iso_language(self.default_language or language)
            if lang:
                kwargs["language"] = lang
            if self.initial_prompt and self.initial_prompt.strip():
                kwargs["initial_prompt"] = self.initial_prompt.strip()
            segments, _info = model.transcribe(io.BytesIO(audio_bytes), **kwargs)
            joined = " ".join(str(getattr(seg, "text", "") or "").strip() for seg in segments)
        return clean_whisper_transcript(joined)

    async def transcribe(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str = "audio/wav",
        language: str | None = None,
    ) -> str:
        if not audio_bytes:
            return ""
        return await asyncio.to_thread(self._transcribe_sync, audio_bytes, language)
