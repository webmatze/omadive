"""Low-latency streaming PipeWire raw PCM audio playback with non-blocking queue and instant barge-in."""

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
    """Streams raw s16le PCM chunks to PipeWire via a background writer task for instant <20ms barge-in."""

    def __init__(self, *, sample_rate: int = 24000, channels: int = 1, max_queue_chunks: int = 256) -> None:
        self.sample_rate = sample_rate
        self.channels = channels
        self._max_queue_chunks = max(8, int(max_queue_chunks))
        self._queue: asyncio.Queue[bytes | None] = asyncio.Queue(maxsize=self._max_queue_chunks)
        self._proc: asyncio.subprocess.Process | None = None
        self._writer_task: asyncio.Task[None] | None = None

    @property
    def is_playing(self) -> bool:
        return (self._proc is not None and self._proc.returncode is None) or not self._queue.empty()

    async def _ensure_proc(self) -> asyncio.subprocess.Process:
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

    async def _writer_loop(self) -> None:
        try:
            while True:
                chunk = await self._queue.get()
                if chunk is None:
                    break
                try:
                    proc = await self._ensure_proc()
                    assert proc.stdin is not None
                    proc.stdin.write(chunk)
                    await proc.stdin.drain()
                except (BrokenPipeError, ConnectionResetError, OSError):
                    await self._terminate_proc()
        except asyncio.CancelledError:
            await self._terminate_proc()
            raise

    def _ensure_writer(self) -> None:
        if self._writer_task is None or self._writer_task.done():
            self._writer_task = asyncio.create_task(self._writer_loop(), name="omadive-pcm-writer")

    async def write(self, pcm_bytes: bytes) -> None:
        """Enqueue raw s16le PCM bytes without blocking the live receive loop."""
        if not pcm_bytes:
            return
        self._ensure_writer()
        if self._queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            self._queue.put_nowait(pcm_bytes)

    def _drain_queue(self) -> None:
        while not self._queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._queue.get_nowait()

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
                await asyncio.wait_for(proc.wait(), timeout=0.4)
            except TimeoutError:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                with contextlib.suppress(Exception):
                    await proc.wait()

    async def interrupt(self) -> None:
        """Immediately drop all queued PCM and kill playback (instant barge-in)."""
        self._drain_queue()
        task = self._writer_task
        self._writer_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        await self._terminate_proc()

    async def close(self) -> None:
        await self.interrupt()
