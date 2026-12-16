"""Speech-to-Text providers: local whisper.cpp (`whisper-cli`) and OpenAI-compatible Whisper API."""

from __future__ import annotations

import os
import re
import shutil
import tempfile
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from omadive.providers.base import STTProvider
from omadive.providers.http import post_multipart
from omadive.tools.registry import run_subprocess

SubprocessFn = Callable[..., Awaitable[tuple[int, str, str]]]
MultipartPostFn = Callable[..., Awaitable[dict[str, Any]]]

# Common non-speech hallucination markers emitted by whisper.cpp on silence or background noise
_WHISPER_NOISE_RE = re.compile(
    r"(\[(?:blank_audio|silence|music|noise|inaudible|laughter|applause)\]|"
    r"\((?:blank audio|silence|music|noise|inaudible|laughter|applause)\)|[♪♫]+)",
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
