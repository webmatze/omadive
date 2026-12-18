"""Low-latency streaming PipeWire raw PCM audio playback with instant barge-in interruption."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import signal


def build_playback_command(*, sample_rate: int = 24000, channels: int = 1) -> list[str]:
    """Build a raw 16-bit signed little-endian PCM playback command for PipeWire/PulseAudio."""
    if pw_cat := shutil.which("pw-cat"):
        return [
            pw_cat,
            "--playback",
            "--raw",
            "--rate",
            str(sample_rate),
            "--channels",
            str(channels),
            "--format",
            "s16",
            "--latency",
            "40ms",
            "-",
        ]
    if paplay := shutil.which("paplay"):
        return [
            paplay,
            "--raw",
            f"--rate={sample_rate}",
            f"--channels={channels}",
            "--format=s16le",
        ]
    raise RuntimeError("Neither 'pw-cat' nor 'paplay' was found on PATH for live audio playback.")


class PipeWireAudioPlayer:
    """Streams raw s16le PCM chunks to PipeWire with <20ms barge-in interruption."""

    def __init__(self, *, sample_rate: int = 24000, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    @property
    def is_playing(self) -> bool:
        return self._proc is not None and self._proc.returncode is None

    async def _ensure_started(self) -> asyncio.subprocess.Process:
        if self._proc is not None and self._proc.returncode is None and self._proc.stdin is not None:
            return self._proc
        cmd = build_playback_command(sample_rate=self.sample_rate, channels=self.channels)
        self._proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
            start_new_session=True,
        )
        return self._proc

    async def write(self, pcm_bytes: bytes) -> None:
        """Write raw s16le PCM bytes to the live playback stream."""
        if not pcm_bytes:
            return
        async with self._lock:
            try:
                proc = await self._ensure_started()
                assert proc.stdin is not None
                proc.stdin.write(pcm_bytes)
                await proc.stdin.drain()
            except (BrokenPipeError, ConnectionResetError, OSError):
                await self._terminate_proc()

    async def _terminate_proc(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        if proc.stdin is not None:
            with contextlib.suppress(Exception):
                proc.stdin.close()
        if proc.returncode is None:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
            except (ProcessLookupError, PermissionError, OSError):
                with contextlib.suppress(ProcessLookupError, OSError):
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), timeout=0.5)
            except TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()

    async def interrupt(self) -> None:
        """Immediately flush and stop playback (instant barge-in)."""
        async with self._lock:
            await self._terminate_proc()

    async def close(self) -> None:
        await self.interrupt()
