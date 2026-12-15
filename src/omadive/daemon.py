"""Local Unix-socket daemon powering Push-to-Talk & VAD voice control and Omarchy BarWidget live status."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import signal
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from omadive.agent import AgentEvent, DesktopAgent
from omadive.audio.capture import (
    AudioEvent,
    PushToTalkClip,
    PushToTalkRecorder,
    stream_pipewire_utterances,
)
from omadive.config import AudioConfig, OmadiveConfig
from omadive.providers.factory import create_llm_provider, create_stt_provider
from omadive.tools import ToolRegistry, create_default_registry

AudioStreamFactory = Callable[[AudioConfig], AsyncIterator[AudioEvent]]
PTTRecorderFactory = Callable[[AudioConfig], Any]


class OmadiveDaemon:
    """Asyncio background daemon exposing a JSON-lines IPC control & event socket."""

    def __init__(
        self,
        config: OmadiveConfig,
        *,
        registry: ToolRegistry | None = None,
        agent: DesktopAgent | None = None,
        audio_stream_factory: AudioStreamFactory = stream_pipewire_utterances,
        ptt_recorder_factory: PTTRecorderFactory = PushToTalkRecorder,
    ) -> None:
        self.config = config
        self.registry = registry or create_default_registry()
        self._injected_agent = agent
        self._agent: DesktopAgent | None = agent
        self._audio_stream_factory = audio_stream_factory
        self._ptt_recorder_factory = ptt_recorder_factory

        self.active: bool = False
        self.state: str = "off"
        self.detail: str = "Bereit"
        self.last_reply: str = ""
        self.last_action: str = ""
        self.last_error: str = ""
        self.updated_at: float = time.time()

        self._voice_task: asyncio.Task[None] | None = None
        self._active_run_task: asyncio.Task[Any] | None = None
        self._ptt_recorder: Any | None = None
        self._ptt_forced: bool = False
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._server: asyncio.AbstractServer | None = None
        self._stop_event = asyncio.Event()

    def _idle_active_state(self) -> tuple[str, str]:
        if self.config.audio.activation_mode == "ptt":
            return "armed", "Bereit (Push-to-Talk halten)"
        return "listening", "Hört zu..."

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": self.active,
            "state": self.state,
            "mode": self.config.audio.activation_mode,
            "detail": self.detail,
            "provider": self.config.provider.provider,
            "model": self.config.provider.model,
            "safety_mode": self.config.safety.mode,
            "last_reply": self.last_reply,
            "last_action": self.last_action,
            "last_error": self.last_error,
            "updated_at": round(self.updated_at, 3),
        }

    def _set_state(
        self,
        state: str,
        *,
        detail: str | None = None,
        last_reply: str | None = None,
        last_action: str | None = None,
        last_error: str | None = None,
    ) -> None:
        self.state = state
        if detail is not None:
            self.detail = detail
        if last_reply is not None:
            self.last_reply = last_reply
        if last_action is not None:
            self.last_action = last_action
        if last_error is not None:
            self.last_error = last_error
        self.updated_at = time.time()
        self._broadcast(self.snapshot())

    def _broadcast(self, payload: dict[str, Any]) -> None:
        for queue in list(self._subscribers):
            if queue.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    queue.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                queue.put_nowait(payload)

    def _ensure_agent(self) -> DesktopAgent:
        if self._agent is None:
            llm = create_llm_provider(self.config)
            stt = create_stt_provider(self.config)
            self._agent = DesktopAgent(
                config=self.config,
                registry=self.registry,
                llm_provider=llm,
                stt_provider=stt,
                on_event=self._on_agent_event,
            )
        else:
            self._agent.on_event = self._on_agent_event
        return self._agent

    async def _on_agent_event(self, event: AgentEvent) -> None:
        self._set_state(
            event.state,
            detail=event.detail,
            last_action=event.tool if event.tool else None,
        )

    async def start_listening(self) -> dict[str, Any]:
        if self.active:
            if self.config.audio.activation_mode == "ptt":
                return self.snapshot()
            if self._voice_task and not self._voice_task.done():
                return self.snapshot()

        try:
            self._ensure_agent()
        except Exception as exc:
            self.active = False
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return self.snapshot()

        self.active = True
        self.last_error = ""
        if self.config.audio.activation_mode == "ptt":
            self._set_state("armed", detail="Bereit (Push-to-Talk halten)")
        else:
            self._set_state("listening", detail="Hört zu...")
            self._voice_task = asyncio.create_task(self._voice_loop(), name="omadive-voice-loop")
        return self.snapshot()

    async def stop_listening(self) -> dict[str, Any]:
        self.active = False
        self._ptt_forced = False

        if self._ptt_recorder is not None:
            with contextlib.suppress(Exception):
                await self._ptt_recorder.cancel()
            self._ptt_recorder = None

        if self._active_run_task and not self._active_run_task.done():
            self._active_run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._active_run_task
        self._active_run_task = None

        if self._voice_task and not self._voice_task.done():
            self._voice_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._voice_task
        self._voice_task = None

        self._set_state("off", detail="Inaktiv")
        return self.snapshot()

    async def toggle(self) -> dict[str, Any]:
        if self.active:
            return await self.stop_listening()
        return await self.start_listening()

    async def set_mode(self, mode: str) -> dict[str, Any]:
        norm = mode.strip().lower()
        if norm not in {"ptt", "vad"}:
            raise ValueError(f"Unsupported activation mode '{mode}'. Use 'ptt' or 'vad'.")
        was_active = self.active
        if was_active:
            await self.stop_listening()
        self.config.audio.activation_mode = norm  # type: ignore[assignment]
        if was_active:
            return await self.start_listening()
        self._set_state("off", detail=f"Modus: {norm.upper()} (Inaktiv)")
        return self.snapshot()

    async def ptt_start(self, *, force: bool = False) -> dict[str, Any]:
        """Start recording while the Push-to-Talk key is held."""
        if not self.active and not force:
            return {
                "ok": True,
                "ignored": True,
                "reason": "inactive",
                "status": self.snapshot(),
            }

        if self._ptt_recorder is not None and self._ptt_recorder.is_recording:
            return {"ok": True, "recording": True, "status": self.snapshot()}

        try:
            self._ensure_agent()
            recorder = self._ptt_recorder_factory(self.config.audio)
            await recorder.start()
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return {"ok": False, "error": str(exc), "status": self.snapshot()}

        self._ptt_recorder = recorder
        self._ptt_forced = force and not self.active
        self._set_state("recording", detail="Aufnahme (Push-to-Talk)...")
        return {"ok": True, "recording": True, "status": self.snapshot()}

    async def ptt_stop(self) -> dict[str, Any]:
        """Stop Push-to-Talk recording and dispatch audio to the agent only if speech was detected."""
        recorder = self._ptt_recorder
        forced = self._ptt_forced
        self._ptt_recorder = None
        self._ptt_forced = False

        if recorder is None:
            return {"ok": True, "sent": False, "reason": "not_recording", "status": self.snapshot()}

        try:
            clip: PushToTalkClip = await recorder.stop()
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return {"ok": False, "sent": False, "error": str(exc), "status": self.snapshot()}

        idle_state, idle_detail = self._idle_active_state() if self.active else ("off", "Inaktiv")

        if not clip.should_send:
            self._set_state(idle_state, detail=idle_detail)
            return {
                "ok": True,
                "sent": False,
                "discard_reason": clip.discard_reason,
                "duration_ms": clip.duration_ms,
                "status": self.snapshot(),
            }

        # Run agent processing asynchronously so key-release returns immediately
        self._active_run_task = asyncio.create_task(
            self._process_ptt_clip(clip, forced=forced),
            name="omadive-ptt-run",
        )
        return {
            "ok": True,
            "sent": True,
            "duration_ms": clip.duration_ms,
            "status": self.snapshot(),
        }

    async def _process_ptt_clip(self, clip: PushToTalkClip, *, forced: bool) -> None:
        agent = self._ensure_agent()
        try:
            result = await agent.run_audio(clip.wav_bytes)
        except asyncio.CancelledError:
            idle_state, idle_detail = self._idle_active_state() if self.active else ("off", "Inaktiv")
            self._set_state(idle_state, detail="Abgebrochen")
            raise
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return
        finally:
            self._active_run_task = None

        next_state, default_detail = self._idle_active_state() if (self.active and not forced) else ("off", "Inaktiv")

        if result.ok:
            if result.noop:
                self._set_state(next_state, detail=default_detail)
            else:
                last_act = result.actions[-1]["tool"] if result.actions else self.last_action
                self._set_state(
                    next_state,
                    detail=result.reply or "Ausgeführt",
                    last_reply=result.reply,
                    last_action=last_act,
                    last_error="",
                )
        else:
            self._set_state(
                next_state if self.active else "error",
                detail=f"Fehler: {result.error}",
                last_error=result.error or "Unbekannter Fehler",
            )

    async def run_text_command(self, text: str) -> dict[str, Any]:
        try:
            agent = self._ensure_agent()
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return {"ok": False, "error": str(exc), "status": self.snapshot()}

        prev_state, prev_detail = self._idle_active_state() if self.active else ("off", "Bereit")
        task = asyncio.create_task(agent.run_text(text))
        self._active_run_task = task
        try:
            result = await task
        except asyncio.CancelledError:
            self._set_state(prev_state, detail="Abgebrochen")
            return {"ok": False, "error": "Cancelled", "status": self.snapshot()}
        finally:
            self._active_run_task = None

        if result.ok:
            last_act = result.actions[-1]["tool"] if result.actions else self.last_action
            self._set_state(
                prev_state,
                detail=result.reply or prev_detail,
                last_reply=result.reply,
                last_action=last_act,
                last_error="",
            )
        else:
            self._set_state(
                "error" if not self.active else prev_state,
                detail=result.error or "Fehler",
                last_error=result.error or "Fehler",
            )
        return {
            "ok": result.ok,
            "reply": result.reply,
            "actions": result.actions,
            "error": result.error,
            "noop": result.noop,
            "status": self.snapshot(),
        }

    async def _voice_loop(self) -> None:
        agent = self._ensure_agent()
        try:
            async for event in self._audio_stream_factory(self.config.audio):
                if not self.active:
                    break
                if event.kind == "speech_start":
                    self._set_state("speech", detail="Sprache erkannt...")
                elif event.kind == "utterance":
                    task = asyncio.create_task(agent.run_audio(event.wav_bytes))
                    self._active_run_task = task
                    try:
                        result = await task
                    finally:
                        self._active_run_task = None

                    if not self.active:
                        break
                    if result.ok:
                        if result.noop:
                            self._set_state("listening", detail="Hört zu...")
                        else:
                            last_act = result.actions[-1]["tool"] if result.actions else self.last_action
                            self._set_state(
                                "listening",
                                detail=result.reply or "Ausgeführt",
                                last_reply=result.reply,
                                last_action=last_act,
                                last_error="",
                            )
                    else:
                        self._set_state(
                            "listening",
                            detail=f"Fehler: {result.error}",
                            last_error=result.error or "Unbekannter Fehler",
                        )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.active = False
            self._set_state("error", detail=str(exc), last_error=str(exc))

    async def _handle_client(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        try:
            raw_line = await asyncio.wait_for(reader.readline(), timeout=10.0)
            if not raw_line:
                return
            try:
                req = json.loads(raw_line.decode("utf-8"))
            except json.JSONDecodeError as exc:
                await self._write_json(writer, {"ok": False, "error": f"Invalid JSON: {exc}"})
                return

            cmd = str(req.get("cmd", "status")).strip().lower()
            if cmd == "status":
                await self._write_json(writer, {"ok": True, "status": self.snapshot()})
            elif cmd == "toggle":
                snap = await self.toggle()
                await self._write_json(writer, {"ok": True, "status": snap})
            elif cmd == "start":
                snap = await self.start_listening()
                await self._write_json(writer, {"ok": True, "status": snap})
            elif cmd in {"stop", "cancel"}:
                snap = await self.stop_listening()
                await self._write_json(writer, {"ok": True, "status": snap})
            elif cmd == "ptt_start":
                res = await self.ptt_start(force=bool(req.get("force", False)))
                await self._write_json(writer, res)
            elif cmd == "ptt_stop":
                res = await self.ptt_stop()
                await self._write_json(writer, res)
            elif cmd == "set_mode":
                try:
                    snap = await self.set_mode(str(req.get("mode", "")))
                    await self._write_json(writer, {"ok": True, "status": snap})
                except ValueError as exc:
                    await self._write_json(writer, {"ok": False, "error": str(exc)})
            elif cmd == "text":
                text = str(req.get("text", ""))
                res = await self.run_text_command(text)
                await self._write_json(writer, res)
            elif cmd == "subscribe":
                queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=32)
                self._subscribers.add(queue)
                try:
                    await self._write_json(writer, self.snapshot())
                    while not self._stop_event.is_set():
                        try:
                            payload = await asyncio.wait_for(queue.get(), timeout=30.0)
                        except TimeoutError:
                            payload = self.snapshot()
                        await self._write_json(writer, payload)
                except (ConnectionResetError, BrokenPipeError):
                    pass
                finally:
                    self._subscribers.discard(queue)
            else:
                await self._write_json(writer, {"ok": False, "error": f"Unknown command: {cmd}"})
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    @staticmethod
    async def _write_json(writer: asyncio.StreamWriter, payload: dict[str, Any]) -> None:
        writer.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        await writer.drain()

    async def start(self) -> None:
        sock = self.config.socket_path
        sock.parent.mkdir(parents=True, exist_ok=True)
        if sock.exists():
            sock.unlink()
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(sock))
        os.chmod(sock, 0o600)

    async def close(self) -> None:
        self._stop_event.set()
        await self.stop_listening()
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        sock = self.config.socket_path
        if sock.exists():
            with contextlib.suppress(OSError):
                sock.unlink()

    async def serve_forever(self) -> None:
        await self.start()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGINT, signal.SIGTERM):
            with contextlib.suppress(NotImplementedError):
                loop.add_signal_handler(sig, self._stop_event.set)
        try:
            await self._stop_event.wait()
        finally:
            await self.close()


async def send_daemon_command(
    socket_path: Path,
    payload: dict[str, Any],
    *,
    timeout: float = 30.0,
) -> dict[str, Any]:
    """Send a single JSON command to the running Omadive daemon."""
    reader, writer = await asyncio.wait_for(
        asyncio.open_unix_connection(str(socket_path)),
        timeout=3.0,
    )
    try:
        writer.write((json.dumps(payload, ensure_ascii=False) + "\n").encode("utf-8"))
        await writer.drain()
        raw = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not raw:
            raise RuntimeError("Daemon closed connection without response.")
        return json.loads(raw.decode("utf-8"))
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


async def watch_daemon_status(socket_path: Path) -> AsyncIterator[dict[str, Any]]:
    """Continuously yield daemon status snapshots, reconnecting if the daemon restarts."""
    while True:
        try:
            reader, writer = await asyncio.open_unix_connection(str(socket_path))
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            yield {
                "active": False,
                "state": "stopped",
                "mode": "ptt",
                "detail": "Daemon läuft nicht (Klick zum Starten)",
                "last_reply": "",
                "last_action": "",
                "last_error": "",
            }
            await asyncio.sleep(2.0)
            continue

        try:
            writer.write((json.dumps({"cmd": "subscribe"}) + "\n").encode("utf-8"))
            await writer.drain()
            while True:
                line = await reader.readline()
                if not line:
                    break
                yield json.loads(line.decode("utf-8"))
        except (ConnectionResetError, BrokenPipeError, OSError):
            pass
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()
        await asyncio.sleep(1.0)
