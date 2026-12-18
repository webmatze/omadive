"""Optional local neural VAD (Silero VAD) and offline wake-word gate (openWakeWord)."""

from __future__ import annotations

import array
import importlib
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from omadive.config import AudioConfig

ScoreFn = Callable[[list[float], int], float]
WakePredictFn = Callable[[array.array], dict[str, float]]


class SileroSpeechDetector:
    """Neural speech detector using optional `silero-vad` (512-sample windows at 16 kHz)."""

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        threshold: float = 0.5,
        continue_ratio: float = 0.7,
        score_fn: ScoreFn | None = None,
    ) -> None:
        if sample_rate not in (8000, 16000):
            raise ValueError(f"Silero VAD supports 8000 Hz or 16000 Hz audio (got {sample_rate} Hz).")
        if channels != 1:
            raise ValueError(f"Silero VAD requires mono (1-channel) audio (got {channels} channels).")
        self.sample_rate = sample_rate
        self.channels = channels
        self.threshold = max(0.05, min(0.99, float(threshold)))
        self.continue_threshold = max(0.05, self.threshold * max(0.2, min(1.0, float(continue_ratio))))
        self.window_samples = 512 if sample_rate == 16000 else 256
        self.window_bytes = self.window_samples * 2
        self._score_fn = score_fn
        self._model: Any | None = None
        self._torch: Any | None = None
        self._buf = bytearray()
        self._last_prob: float = 0.0

    def ensure_ready(self) -> None:
        """Load the Silero VAD model lazily (or validate availability up front)."""
        if self._score_fn is not None or self._model is not None:
            return
        try:
            silero_mod = importlib.import_module("silero_vad")
            torch_mod = importlib.import_module("torch")
        except ImportError as exc:
            raise RuntimeError(
                "Neural VAD (`audio.vad_backend = 'silero'`) requires optional packages `silero-vad` and `torch`. "
                "Install them (e.g. `uv pip install silero-vad torch`) or use the default zero-dependency `rms` VAD."
            ) from exc
        self._torch = torch_mod
        self._model = silero_mod.load_silero_vad()

    def reset(self) -> None:
        self._buf.clear()
        self._last_prob = 0.0
        if self._model is not None and hasattr(self._model, "reset_states"):
            self._model.reset_states()

    def _score_window(self, window_bytes: bytes) -> float:
        pcm = array.array("h")
        pcm.frombytes(window_bytes)
        floats = [s / 32768.0 for s in pcm]
        if self._score_fn is not None:
            return float(self._score_fn(floats, self.sample_rate))
        self.ensure_ready()
        assert self._torch is not None and self._model is not None
        tensor = self._torch.tensor(floats, dtype=self._torch.float32)
        with self._torch.no_grad():
            prob = self._model(tensor, self.sample_rate)
        return float(prob.item() if hasattr(prob, "item") else prob)

    def feed(self, pcm_frame: bytes, *, in_speech: bool) -> bool:
        """Feed a raw s16le mono PCM frame and return True if neural VAD detects speech."""
        if not pcm_frame:
            return False
        self._buf.extend(pcm_frame)
        while len(self._buf) >= self.window_bytes:
            win = bytes(self._buf[: self.window_bytes])
            del self._buf[: self.window_bytes]
            self._last_prob = self._score_window(win)
        cutoff = self.continue_threshold if in_speech else self.threshold
        return self._last_prob >= cutoff


@dataclass(slots=True)
class WakeWordHit:
    """Result returned when the offline wake-word detector fires."""

    word: str
    score: float


class WakeWordDetector:
    """Local offline wake-word gate backed by optional `openWakeWord` (1280-sample / 80ms windows at 16 kHz)."""

    WINDOW_SAMPLES = 1280
    WINDOW_BYTES = WINDOW_SAMPLES * 2

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        channels: int = 1,
        models: list[str] | None = None,
        threshold: float = 0.5,
        window_seconds: float = 8.0,
        cooldown_seconds: float = 1.5,
        predict_fn: WakePredictFn | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if sample_rate != 16000:
            raise ValueError(f"openWakeWord requires 16000 Hz audio (got {sample_rate} Hz).")
        if channels != 1:
            raise ValueError(f"openWakeWord requires mono (1-channel) audio (got {channels} channels).")
        self.sample_rate = sample_rate
        self.channels = channels
        self.models = [m.strip() for m in (models or []) if m.strip()] or ["hey_jarvis"]
        self.threshold = max(0.05, min(0.99, float(threshold)))
        self.window_seconds = max(1.0, float(window_seconds))
        self.cooldown_seconds = max(0.2, float(cooldown_seconds))
        self._predict_fn = predict_fn
        self._clock = clock
        self._model: Any | None = None
        self._np: Any | None = None
        self._buf = bytearray()
        self._awake_until: float = 0.0
        self._last_trigger: float = -1e9

    def ensure_ready(self) -> None:
        """Load the openWakeWord model lazily (or fail fast with a clear hint if missing)."""
        if self._predict_fn is not None or self._model is not None:
            return
        try:
            oww_model_mod = importlib.import_module("openwakeword.model")
            np_mod = importlib.import_module("numpy")
        except ImportError as exc:
            raise RuntimeError(
                "Offline wake-word gating (`audio.wake_word_enabled = true`) requires optional packages "
                "`openwakeword` and `numpy`. Install them (e.g. `uv pip install openwakeword numpy`) "
                "or disable wake-word mode."
            ) from exc
        self._np = np_mod
        kwargs: dict[str, Any] = {}
        if self.models:
            kwargs["wakeword_models"] = list(self.models)
        self._model = oww_model_mod.Model(**kwargs)

    @property
    def is_awake(self) -> bool:
        return self._clock() < self._awake_until

    def disarm(self) -> None:
        """Close the wake-word gate and flush model feature buffers so stale audio cannot re-trigger."""
        self._awake_until = 0.0
        self._buf.clear()
        if self._model is not None and hasattr(self._model, "reset"):
            self._model.reset()

    def reset(self) -> None:
        self.disarm()
        self._last_trigger = -1e9

    def _predict_window(self, window_bytes: bytes) -> dict[str, float]:
        pcm = array.array("h")
        pcm.frombytes(window_bytes)
        if self._predict_fn is not None:
            return self._predict_fn(pcm)
        self.ensure_ready()
        assert self._np is not None and self._model is not None
        arr = self._np.frombuffer(window_bytes, dtype=self._np.int16)
        scores = self._model.predict(arr)
        return {str(k): float(v) for k, v in scores.items()} if isinstance(scores, dict) else {}

    def feed(self, pcm_frame: bytes) -> WakeWordHit | None:
        """Feed raw 16 kHz s16le PCM and return a WakeWordHit when the wake phrase triggers."""
        if not pcm_frame:
            return None
        self._buf.extend(pcm_frame)
        hit: WakeWordHit | None = None
        while len(self._buf) >= self.WINDOW_BYTES:
            win = bytes(self._buf[: self.WINDOW_BYTES])
            del self._buf[: self.WINDOW_BYTES]
            scores = self._predict_window(win)
            if not scores:
                continue
            best_word, best_score = max(scores.items(), key=lambda kv: kv[1])
            now = self._clock()
            if best_score >= self.threshold and (now - self._last_trigger) >= self.cooldown_seconds:
                self._last_trigger = now
                self._awake_until = now + self.window_seconds
                hit = WakeWordHit(word=best_word, score=best_score)
        return hit


def create_speech_detector(config: AudioConfig) -> SileroSpeechDetector | None:
    """Create the configured neural VAD detector (or None to use zero-dependency adaptive RMS)."""
    if config.vad_backend == "silero":
        det = SileroSpeechDetector(
            sample_rate=config.sample_rate,
            channels=config.channels,
            threshold=config.vad_threshold,
            continue_ratio=max(0.5, min(0.95, config.continue_ratio + 0.2)),
        )
        det.ensure_ready()
        return det
    return None


def create_wake_word_detector(config: AudioConfig) -> WakeWordDetector | None:
    """Create the optional local openWakeWord detector when enabled in AudioConfig."""
    if not config.wake_word_enabled:
        return None
    det = WakeWordDetector(
        sample_rate=config.sample_rate,
        channels=config.channels,
        models=config.wake_word_models,
        threshold=config.wake_word_threshold,
        window_seconds=config.wake_word_window_seconds,
    )
    det.ensure_ready()
    return det
