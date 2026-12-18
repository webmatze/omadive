"""PipeWire audio capture and pure-Python speech segmentation (VAD)."""

from __future__ import annotations

import array
import asyncio
import contextlib
import io
import math
import wave
from collections import deque
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any, Literal

from omadive.config import AudioConfig


def frame_rms(pcm_frame: bytes) -> float:
    """Compute RMS amplitude for a 16-bit signed little-endian PCM frame."""
    if len(pcm_frame) < 2:
        return 0.0
    samples = array.array("h")
    samples.frombytes(pcm_frame[: len(pcm_frame) - (len(pcm_frame) % 2)])
    if not samples:
        return 0.0
    sum_sq = sum(s * s for s in samples)
    return math.sqrt(sum_sq / len(samples))


def pcm_to_wav(pcm_bytes: bytes, *, sample_rate: int = 16000, channels: int = 1) -> bytes:
    """Wrap raw 16-bit little-endian PCM bytes in a standard WAV container."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)  # 16-bit signed PCM
        wf.setframerate(sample_rate)
        wf.writeframes(pcm_bytes)
    return buf.getvalue()


@dataclass(slots=True)
class AudioEvent:
    """Event emitted by the speech segmenter / audio capture stream."""

    kind: Literal["wake_word", "wake_timeout", "speech_start", "utterance"]
    wav_bytes: bytes = b""
    duration_ms: int = 0
    wake_word: str = ""


class SpeechSegmenter:
    """Adaptive RMS or neural (Silero) speech detector with pre-roll, silence endpointing, and optional wake word."""

    def __init__(
        self,
        config: AudioConfig,
        *,
        speech_detector: Any | None = None,
        wake_detector: Any | None = None,
    ) -> None:
        self.config = config
        self._speech_detector = speech_detector
        self._wake_detector = wake_detector
        self.frame_bytes = int(config.sample_rate * config.channels * 2 * (config.frame_ms / 1000.0))
        pre_roll_frames = max(1, int(config.pre_roll_ms / config.frame_ms))
        self._pre_roll: deque[bytes] = deque(maxlen=pre_roll_frames)
        self._silence_limit_frames = max(1, int(config.silence_ms / config.frame_ms))
        self._min_speech_frames = max(1, int(config.min_speech_ms / config.frame_ms))
        self._max_frames = max(1, int((config.max_utterance_seconds * 1000.0) / config.frame_ms))

        self._noise_floor: float = float(config.speech_threshold) * 0.35
        self._in_speech: bool = False
        self._speech_frames: list[bytes] = []
        self._active_speech_count: int = 0
        self._trailing_silence: int = 0
        self._wake_window_open: bool = False

    def reset(self) -> None:
        self._pre_roll.clear()
        self._in_speech = False
        self._speech_frames.clear()
        self._active_speech_count = 0
        self._trailing_silence = 0
        self._wake_window_open = False
        if self._speech_detector is not None and hasattr(self._speech_detector, "reset"):
            self._speech_detector.reset()
        if self._wake_detector is not None and hasattr(self._wake_detector, "reset"):
            self._wake_detector.reset()

    @property
    def dynamic_threshold(self) -> float:
        return max(float(self.config.speech_threshold), self._noise_floor * self.config.noise_multiplier)

    @property
    def continue_threshold(self) -> float:
        """Lower hysteresis threshold while already inside speech so soft syllables stay active."""
        return max(
            float(self.config.speech_threshold) * self.config.continue_ratio,
            self._noise_floor * max(1.35, self.config.noise_multiplier * 0.65),
        )

    def feed(self, pcm_frame: bytes) -> list[AudioEvent]:
        """Feed one PCM frame and return any wake_word / speech_start / utterance events triggered."""
        events: list[AudioEvent] = []

        # Optional local wake-word gate: discard all audio locally until the wake phrase fires
        if self._wake_detector is not None and not self._in_speech and not self._wake_detector.is_awake:
            if self._wake_window_open:
                self._wake_window_open = False
                events.append(AudioEvent(kind="wake_timeout"))
            hit = self._wake_detector.feed(pcm_frame)
            if hit is None:
                if self._speech_detector is None:
                    rms = frame_rms(pcm_frame)
                    # Only track quiet ambient noise (never let nearby speech inflate the noise floor)
                    if rms < self.dynamic_threshold:
                        self._noise_floor = (0.95 * self._noise_floor) + (0.05 * rms)
                return events
            self._pre_roll.clear()
            self._noise_floor = min(self._noise_floor, float(self.config.speech_threshold) * 0.5)
            self._wake_window_open = True
            events.append(AudioEvent(kind="wake_word", wake_word=hit.word))
            return events

        if self._speech_detector is not None:
            if not self._in_speech:
                is_speech = bool(self._speech_detector.feed(pcm_frame, in_speech=False))
                if is_speech:
                    self._pre_roll.append(pcm_frame)
                    self._in_speech = True
                    self._speech_frames = list(self._pre_roll)
                    self._active_speech_count = 1
                    self._trailing_silence = 0
                    events.append(AudioEvent(kind="speech_start"))
                    return events
                self._pre_roll.append(pcm_frame)
                return events
            is_continuing = bool(self._speech_detector.feed(pcm_frame, in_speech=True))
        else:
            rms = frame_rms(pcm_frame)

            if not self._in_speech:
                is_speech = rms >= self.dynamic_threshold
                if is_speech:
                    self._pre_roll.append(pcm_frame)
                    self._in_speech = True
                    self._speech_frames = list(self._pre_roll)
                    self._active_speech_count = 1
                    self._trailing_silence = 0
                    events.append(AudioEvent(kind="speech_start"))
                    return events

                # Smoothly track background noise floor only during non-speech frames.
                self._noise_floor = (0.95 * self._noise_floor) + (0.05 * rms)
                self._pre_roll.append(pcm_frame)
                return events

            # Currently inside a speech segment (use lower hysteresis threshold to avoid mid-sentence cutoffs)
            is_continuing = rms >= self.continue_threshold

        self._speech_frames.append(pcm_frame)
        if is_continuing:
            self._active_speech_count += 1
            self._trailing_silence = 0
        else:
            self._trailing_silence += 1

        reached_silence = self._trailing_silence >= self._silence_limit_frames
        reached_max = len(self._speech_frames) >= self._max_frames

        if reached_silence or reached_max:
            utterance = self._finalize_utterance()
            if utterance is not None:
                events.append(utterance)

        return events

    def flush(self) -> AudioEvent | None:
        """Flush any in-progress utterance (e.g. when stopping recording)."""
        if not self._in_speech:
            return None
        return self._finalize_utterance()

    def _finalize_utterance(self) -> AudioEvent | None:
        frames = self._speech_frames
        speech_count = self._active_speech_count
        self._in_speech = False
        self._speech_frames = []
        self._active_speech_count = 0
        self._trailing_silence = 0
        self._pre_roll.clear()
        if self._speech_detector is not None and hasattr(self._speech_detector, "reset"):
            self._speech_detector.reset()

        if speech_count < self._min_speech_frames:
            # Too-short blip (e.g. wake-phrase tail or key click): keep the wake gate open for the real command!
            return None

        if self._wake_detector is not None and hasattr(self._wake_detector, "disarm"):
            self._wake_detector.disarm()
            self._wake_window_open = False

        pcm = b"".join(frames)
        wav = pcm_to_wav(
            pcm,
            sample_rate=self.config.sample_rate,
            channels=self.config.channels,
        )
        duration_ms = len(frames) * self.config.frame_ms
        return AudioEvent(kind="utterance", wav_bytes=wav, duration_ms=duration_ms)


def build_capture_command(config: AudioConfig, *, sample_rate: int | None = None) -> list[str]:
    """Build the subprocess command for raw 16-bit PCM microphone capture."""
    rate = sample_rate or config.sample_rate
    if config.backend == "parec":
        cmd = [
            "parec",
            "--raw",
            "--format=s16le",
            f"--rate={rate}",
            f"--channels={config.channels}",
            "--latency-msec=40",
        ]
        if config.pw_target:
            cmd.append(f"--device={config.pw_target}")
        return cmd

    cmd = [
        "pw-record",
        "--raw",
        "--format",
        "s16",
        "--rate",
        str(rate),
        "--channels",
        str(config.channels),
    ]
    if config.pw_target:
        cmd.extend(["--target", config.pw_target])
    cmd.append("-")
    return cmd


async def stream_pipewire_pcm(
    config: AudioConfig,
    *,
    sample_rate: int | None = None,
    chunk_ms: int = 40,
) -> AsyncIterator[bytes]:
    """Continuously stream raw 16-bit signed LE PCM microphone chunks for full-duplex live sessions."""
    rate = sample_rate or config.sample_rate
    chunk_bytes = max(320, int(rate * config.channels * 2 * (chunk_ms / 1000.0)))
    cmd = build_capture_command(config, sample_rate=rate)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"{cmd[0]} not found. Ensure PipeWire (pipewire / pipewire-pulse) is installed."
        ) from exc

    assert proc.stdout is not None
    try:
        while True:
            chunk = await proc.stdout.readexactly(chunk_bytes)
            yield chunk
    except asyncio.IncompleteReadError as exc:
        if exc.partial:
            yield exc.partial
        stderr_out = b""
        if proc.stderr is not None:
            stderr_out = await proc.stderr.read()
        rc = await proc.wait()
        if rc not in (0, -15, -2) and stderr_out:
            detail = stderr_out.decode(errors="replace").strip()
            raise RuntimeError(f"{cmd[0]} exited ({rc}): {detail}") from None
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()


async def stream_pipewire_utterances(config: AudioConfig) -> AsyncIterator[AudioEvent]:
    """Capture live audio from PipeWire (`pw-record --raw` or `parec --raw`) and yield speech events."""
    from omadive.audio.vad import create_speech_detector, create_wake_word_detector

    # Load optional neural VAD / wake-word models off the event loop so daemon IPC stays responsive
    speech_detector = await asyncio.to_thread(create_speech_detector, config)
    wake_detector = await asyncio.to_thread(create_wake_word_detector, config)
    use_thread_feed = speech_detector is not None or wake_detector is not None
    segmenter = SpeechSegmenter(
        config,
        speech_detector=speech_detector,
        wake_detector=wake_detector,
    )
    cmd = build_capture_command(config)

    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"{cmd[0]} not found. Ensure PipeWire (pipewire / pipewire-pulse) is installed."
        ) from exc

    assert proc.stdout is not None
    try:
        while True:
            chunk = await proc.stdout.readexactly(segmenter.frame_bytes)
            events = (
                await asyncio.to_thread(segmenter.feed, chunk)
                if use_thread_feed
                else segmenter.feed(chunk)
            )
            for event in events:
                yield event
    except asyncio.IncompleteReadError:
        trailing = segmenter.flush()
        if trailing is not None:
            yield trailing
        stderr_out = b""
        if proc.stderr is not None:
            stderr_out = await proc.stderr.read()
        rc = await proc.wait()
        if rc not in (0, -15, -2) and stderr_out:
            detail = stderr_out.decode(errors="replace").strip()
            if "no target node available" in detail.lower():
                raise RuntimeError(
                    "No active microphone / audio input device found in PipeWire "
                    f"({detail}).\n"
                    "Check available sources with `omadive audio-sources` or `wpctl status` "
                    "and set OMADIVE_PW_TARGET=<source> (or OMADIVE_AUDIO_BACKEND=parec) if needed."
                ) from None
            raise RuntimeError(f"{cmd[0]} exited ({rc}): {detail}") from None
    finally:
        if proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except TimeoutError:
                proc.kill()
                await proc.wait()


@dataclass(slots=True)
class PushToTalkClip:
    """Recorded Push-to-Talk audio segment with local speech/duration validation."""

    wav_bytes: bytes
    duration_ms: int
    peak_rms: float
    discard_reason: str | None = None

    @property
    def should_send(self) -> bool:
        return self.discard_reason is None and bool(self.wav_bytes)


def evaluate_ptt_pcm(pcm_bytes: bytes, config: AudioConfig) -> PushToTalkClip:
    """Validate raw PCM recorded during Push-to-Talk before sending anything to an AI service."""
    bytes_per_sec = config.sample_rate * config.channels * 2
    duration_ms = int((len(pcm_bytes) / bytes_per_sec) * 1000) if bytes_per_sec > 0 else 0

    frame_bytes = max(2, int(bytes_per_sec * (config.frame_ms / 1000.0)))
    peak_rms = 0.0
    for offset in range(0, len(pcm_bytes), frame_bytes):
        rms = frame_rms(pcm_bytes[offset : offset + frame_bytes])
        if rms > peak_rms:
            peak_rms = rms

    if duration_ms < config.ptt_min_ms:
        return PushToTalkClip(
            wav_bytes=b"",
            duration_ms=duration_ms,
            peak_rms=peak_rms,
            discard_reason="too_short",
        )

    if config.ptt_require_speech and peak_rms < float(config.speech_threshold):
        return PushToTalkClip(
            wav_bytes=b"",
            duration_ms=duration_ms,
            peak_rms=peak_rms,
            discard_reason="silence",
        )

    wav = pcm_to_wav(pcm_bytes, sample_rate=config.sample_rate, channels=config.channels)
    return PushToTalkClip(
        wav_bytes=wav,
        duration_ms=duration_ms,
        peak_rms=peak_rms,
        discard_reason=None,
    )


class PushToTalkRecorder:
    """Starts PipeWire recording on key-press and stops cleanly on key-release."""

    def __init__(self, config: AudioConfig) -> None:
        self.config = config
        self._proc: asyncio.subprocess.Process | None = None
        self._reader_task: asyncio.Task[None] | None = None
        self._buffer = bytearray()
        self._max_bytes = int(
            config.sample_rate * config.channels * 2 * config.ptt_max_seconds
        )
        self._error: str | None = None

    @property
    def is_recording(self) -> bool:
        return self._proc is not None and self._reader_task is not None

    async def start(self) -> None:
        if self.is_recording:
            return
        self._buffer.clear()
        self._error = None
        cmd = build_capture_command(self.config)
        try:
            self._proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(
                f"{cmd[0]} not found. Ensure PipeWire (pipewire / pipewire-pulse) is installed."
            ) from exc

        self._reader_task = asyncio.create_task(self._read_loop(), name="omadive-ptt-reader")

    async def _read_loop(self) -> None:
        proc = self._proc
        if proc is None or proc.stdout is None:
            return
        try:
            while len(self._buffer) < self._max_bytes:
                chunk = await proc.stdout.read(4096)
                if not chunk:
                    break
                remaining = self._max_bytes - len(self._buffer)
                self._buffer.extend(chunk[:remaining])
        except asyncio.CancelledError:
            raise

    async def stop(self) -> PushToTalkClip:
        proc = self._proc
        reader = self._reader_task
        self._proc = None
        self._reader_task = None

        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.4)
            except TimeoutError:
                proc.kill()
                with contextlib.suppress(TimeoutError):
                    await asyncio.wait_for(proc.wait(), timeout=0.5)

        if reader is not None:
            if not reader.done():
                reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader

        if proc is not None and proc.stderr is not None:
            stderr_out = b""
            with contextlib.suppress(TimeoutError):
                stderr_out = await asyncio.wait_for(proc.stderr.read(), timeout=0.3)
            if proc.returncode not in (0, None, -15, -9, -2) and stderr_out:
                detail = stderr_out.decode(errors="replace").strip()
                if "no target node available" in detail.lower():
                    raise RuntimeError(
                        "No active microphone / audio input device found in PipeWire "
                        f"({detail}). Check `omadive audio-sources` or `wpctl status`."
                    )
                raise RuntimeError(f"Audio recording failed ({proc.returncode}): {detail}")

        return evaluate_ptt_pcm(bytes(self._buffer), self.config)

    async def cancel(self) -> None:
        proc = self._proc
        reader = self._reader_task
        self._proc = None
        self._reader_task = None
        self._buffer.clear()

        if proc is not None and proc.returncode is None:
            proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=1.5)
            except TimeoutError:
                proc.kill()
                await proc.wait()

        if reader is not None:
            if not reader.done():
                reader.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await reader
