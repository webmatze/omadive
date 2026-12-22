"""Local Unix-socket daemon powering Push-to-Talk & VAD voice control, local confirmations, hot-swap providers, and Omarchy BarWidget live status."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import time
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any

from omadive.agent import AgentEvent, AgentRunResult, ConfirmationRequest, DesktopAgent, SessionMemory
from omadive.audio.capture import (
    AudioEvent,
    PushToTalkClip,
    PushToTalkRecorder,
    stream_pipewire_pcm,
    stream_pipewire_utterances,
)
from omadive.audio.playback import PipeWireAudioPlayer
from omadive.config import DEFAULT_PROVIDER_MODELS, AudioConfig, OmadiveConfig
from omadive.live import AudioPlayerFactory, LiveVoiceController, PcmStreamFactory
from omadive.motor import abort_active_motor_runs
from omadive.providers.base import LLMProvider, STTProvider
from omadive.providers.factory import create_llm_provider, create_stt_provider
from omadive.providers.omarchy_models import COMMAND_LOAD_WAIT_SECONDS, run_in_daemon_thread
from omadive.providers.realtime import RealtimeSession, create_realtime_session
from omadive.tools import ToolRegistry, create_default_registry
from omadive.tools.pointer import OverlayTarget, set_overlay_callback

AudioStreamFactory = Callable[[AudioConfig], AsyncIterator[AudioEvent]]
PTTRecorderFactory = Callable[[AudioConfig], Any]

# Show a loading state when creating the AI backend takes longer than this
LOADING_NOTICE_SECONDS = 0.5
# Answer `start` / `toggle` / `set_provider` after this long even if the model is still loading
START_REPLY_SECONDS = 5.0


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
        osd_runner: Callable[[str, str | None], Any] | None = None,
        tts_runner: Callable[[str, str | None], Any] | None = None,
        realtime_session_factory: Callable[[OmadiveConfig], RealtimeSession] = create_realtime_session,
        pcm_stream_factory: PcmStreamFactory = stream_pipewire_pcm,
        audio_player_factory: AudioPlayerFactory = PipeWireAudioPlayer,
    ) -> None:
        self.config = config
        self._initial_provider_config = config.provider.model_copy(deep=True)
        self.registry = registry or create_default_registry()
        self._injected_agent = agent
        self._agent: DesktopAgent | None = agent
        self._memory = (
            agent.memory
            if agent is not None
            else SessionMemory(max_turns=config.memory.max_turns if config.memory.enabled else 0)
        )
        self._audio_stream_factory = audio_stream_factory
        self._ptt_recorder_factory = ptt_recorder_factory
        self._osd_runner = osd_runner
        self._tts_runner = tts_runner
        self._realtime_session_factory = realtime_session_factory
        self._pcm_stream_factory = pcm_stream_factory
        self._audio_player_factory = audio_player_factory

        self.active: bool = False
        self.state: str = "off"
        self.detail: str = "Ready"
        self.last_reply: str = ""
        self.last_action: str = ""
        self.last_error: str = ""
        self.updated_at: float = time.time()

        self._agent_task: asyncio.Task[None] | None = None
        self._start_task: asyncio.Task[None] | None = None
        self._switch_task: asyncio.Task[tuple[LLMProvider, STTProvider | None]] | None = None
        self._switch_requests: set[asyncio.Task[dict[str, Any]]] = set()
        self._voice_task: asyncio.Task[None] | None = None
        self._live_task: asyncio.Task[None] | None = None
        self._live_controller: LiveVoiceController | None = None
        self._active_run_task: asyncio.Task[Any] | None = None
        self._ptt_recorder: Any | None = None
        self._ptt_forced: bool = False
        self._pending_confirmation: dict[str, Any] | None = None
        self._confirm_future: asyncio.Future[bool] | None = None
        self._overlay_target: dict[str, Any] | None = None
        self._overlay_clear_task: asyncio.Task[None] | None = None
        self._osd_toast: dict[str, Any] | None = None
        self._osd_seq: int = 0
        self._osd_clear_task: asyncio.Task[None] | None = None
        self._tts_proc: asyncio.subprocess.Process | None = None
        self._tts_task: asyncio.Task[None] | None = None
        self._tts_muted_until: float = 0.0
        self._subscribers: set[asyncio.Queue[dict[str, Any]]] = set()
        self._server: asyncio.AbstractServer | None = None
        self._stop_event = asyncio.Event()

    def _idle_active_state(self) -> tuple[str, str]:
        if self.config.audio.activation_mode == "ptt":
            return "armed", "Ready (hold Push-to-Talk)"
        if self.config.audio.activation_mode == "live":
            return "live", "Live streaming..."
        return "listening", "Listening..."

    def snapshot(self) -> dict[str, Any]:
        resolved_provider = self._agent.llm.name if self._agent is not None else self.config.provider.provider
        resolved_model = (
            getattr(self._agent.llm, "model", None) or self.config.provider.model
            if self._agent is not None
            else self.config.provider.model
        )
        resolved_stt = (
            (self._agent.stt.name if self._agent.stt is not None else "native")
            if self._agent is not None
            else self.config.provider.stt_provider
        )
        return {
            "active": self.active,
            "state": self.state,
            "mode": self.config.audio.activation_mode,
            "detail": self.detail,
            "provider": self.config.provider.provider,
            "resolved_provider": resolved_provider,
            "model": resolved_model,
            "stt_provider": self.config.provider.stt_provider,
            "resolved_stt": resolved_stt,
            "safety_mode": self.config.safety.mode,
            "speak_replies": self.config.safety.speak_replies,
            "pending_confirmation": self._pending_confirmation,
            "overlay_target": self._overlay_target,
            "osd_toast": self._osd_toast,
            "last_reply": self.last_reply,
            "last_action": self.last_action,
            "last_error": self.last_error,
            "updated_at": round(self.updated_at, 3),
        }

    @staticmethod
    def _resolve_osd_style(icon: str | None, kind: str | None) -> tuple[str, str]:
        """Map an OSD kind or freedesktop icon name to `(kind, nerd_font_glyph)`."""
        norm_kind = (kind or "").strip().lower()
        norm_icon = (icon or "").strip()
        if norm_kind == "confirm" or norm_icon == "dialog-warning":
            return "confirm", "󰀦"
        if norm_kind == "error" or norm_icon == "dialog-error":
            return "error", "󰅙"
        if norm_kind == "approved":
            return "success", "󰄬"
        if norm_kind == "rejected":
            return "error", "󰅖"
        if norm_kind == "listening" or norm_icon in {"audio-input-microphone", "listening"}:
            return "listening", "󰍬"
        glyph = norm_icon if (norm_icon and len(norm_icon) <= 2) else "󰍬"
        return (norm_kind or "info"), glyph

    def _clear_osd_toast(self, *, only_kind: str | None = None) -> None:
        if self._osd_toast is None:
            return
        if only_kind is not None and self._osd_toast.get("kind") != only_kind:
            return
        if self._osd_clear_task and not self._osd_clear_task.done():
            self._osd_clear_task.cancel()
        self._osd_clear_task = None
        self._osd_toast = None
        self._broadcast(self.snapshot())

    @staticmethod
    def _format_confirmation_summary(req: ConfirmationRequest) -> tuple[str, str]:
        """Produce a concise human-readable `(title, subtitle)` pair for the interactive confirmation OSD."""
        args = req.arguments or {}
        tool = req.tool
        if tool == "close_window":
            target = str(args.get("query") or "").strip()
            return (f"Close {target}" if target else "Close active window"), ""
        if tool == "handoff_coding_task":
            agent = str(args.get("agent") or "coding agent").strip()
            directory = str(args.get("directory") or "").strip()
            repo_name = Path(directory).name if directory else ""
            task = " ".join(str(args.get("task") or "").split())
            sub_parts = [p for p in (repo_name, task[:80]) if p]
            return f"Hand off to {agent}", " · ".join(sub_parts)
        if tool == "click_at":
            label = str(args.get("label") or "").strip()
            return (f"Click {label}" if label else "Click on screen"), ""
        if tool == "drag_mouse":
            label = str(args.get("label") or "").strip()
            return (f"Drag {label}" if label else "Drag pointer"), ""
        if tool == "run_vision_motor":
            goal = " ".join(str(args.get("goal") or "").split())
            return "Run vision-motor task", goal[:90]
        pretty = tool.replace("_", " ").strip().capitalize()
        return pretty, ""

    def _notify_osd(
        self,
        message: str,
        *,
        icon: str | None = None,
        kind: str | None = None,
        subtitle: str = "",
        duration_ms: int | None = None,
        expires_at: float | None = None,
        confirmation_id: str = "",
    ) -> None:
        """Display a multi-line Quickshell toast via BarWidget.qml (falling back to `omarchy osd` if headless)."""
        clean = " ".join(message.strip().split())
        if not clean:
            return
        resolved_kind, glyph = self._resolve_osd_style(icon, kind)
        if not self.config.safety.osd_feedback and resolved_kind != "confirm":
            return
        if self._osd_runner is not None:
            if self.config.safety.osd_feedback:
                with contextlib.suppress(Exception):
                    self._osd_runner(message, icon)
            return

        if duration_ms is not None:
            resolved_ms = max(600, min(60000, int(duration_ms)))
        elif resolved_kind == "confirm":
            resolved_ms = 30000
        elif resolved_kind == "error":
            resolved_ms = 4800
        else:
            # Scale reading time smoothly for multi-line replies
            resolved_ms = min(5600, max(2600, 1900 + len(clean) * 28))

        self._osd_seq += 1
        toast_payload: dict[str, Any] = {
            "id": self._osd_seq,
            "message": clean[:280],
            "subtitle": " ".join(subtitle.strip().split())[:140],
            "icon": glyph,
            "kind": resolved_kind,
            "duration_ms": resolved_ms,
        }
        if expires_at is not None:
            toast_payload["expires_at"] = round(float(expires_at), 3)
        if confirmation_id:
            toast_payload["confirmation_id"] = confirmation_id

        self._osd_toast = toast_payload
        self._broadcast(self.snapshot())

        if self._osd_clear_task and not self._osd_clear_task.done():
            self._osd_clear_task.cancel()

        async def _clear_toast_after(delay_s: float, toast_id: int) -> None:
            try:
                await asyncio.sleep(delay_s)
                if self._osd_toast is not None and self._osd_toast.get("id") == toast_id:
                    self._osd_toast = None
                    self._broadcast(self.snapshot())
            except asyncio.CancelledError:
                pass

        with contextlib.suppress(RuntimeError):
            self._osd_clear_task = asyncio.create_task(
                _clear_toast_after(resolved_ms / 1000.0, self._osd_seq),
                name="omadive-osd-clear",
            )

        # When the Omadive Quickshell BarWidget is subscribed, it renders the multi-line toast natively.
        if self._subscribers or not self.config.safety.osd_feedback:
            return

        # Headless / CLI-only fallback: invoke system `omarchy osd` with a valid short Nerd Font glyph.
        omarchy_bin = shutil.which("omarchy")
        if not omarchy_bin:
            return
        cmd = [omarchy_bin, "osd", "-i", glyph, "-m", clean[:120]]

        async def _fire() -> None:
            proc: asyncio.subprocess.Process | None = None
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                )
                await asyncio.wait_for(proc.wait(), timeout=2.0)
            except (asyncio.CancelledError, TimeoutError, Exception):
                if proc is not None and proc.returncode is None:
                    with contextlib.suppress(ProcessLookupError, OSError):
                        proc.kill()
                    with contextlib.suppress(Exception):
                        await proc.wait()

        with contextlib.suppress(RuntimeError):
            asyncio.create_task(_fire())

    @staticmethod
    def _signal_tts_group(proc: asyncio.subprocess.Process, sig: signal.Signals) -> None:
        """Signal the entire TTS process group so wrapper scripts (`omarchy` -> `omarchy-voice` -> python) stop together."""
        if proc.returncode is not None:
            return
        try:
            os.killpg(os.getpgid(proc.pid), sig)
            return
        except (ProcessLookupError, PermissionError, OSError):
            pass
        with contextlib.suppress(ProcessLookupError, OSError):
            if sig == signal.SIGKILL:
                proc.kill()
            else:
                proc.terminate()

    def _is_tts_active_or_tail(self) -> bool:
        """Return True while TTS is speaking or within its post-speech acoustic echo tail."""
        if self._tts_task is not None and not self._tts_task.done():
            return True
        return time.monotonic() < self._tts_muted_until

    def _is_simulated_result(
        self,
        result: Any,
        *,
        dry_run: bool | None = None,
        preview_only: bool = False,
    ) -> bool:
        """Return True when a command ran in dry-run or `--show` preview mode (never speak simulated replies)."""
        if bool(dry_run) or bool(preview_only) or self.config.safety.mode == "dry-run":
            return True
        for act in getattr(result, "actions", None) or []:
            if not isinstance(act, dict):
                continue
            if act.get("dry_run") is True:
                return True
            inner = act.get("result")
            if isinstance(inner, dict) and inner.get("preview") is True:
                return True
        return False

    def _cancel_tts(self) -> None:
        """Immediately stop any in-flight spoken TTS reply and its entire process group (barge-in / abort)."""
        if self._tts_proc is not None and self._tts_proc.returncode is None:
            self._signal_tts_group(self._tts_proc, signal.SIGTERM)
        if self._tts_task is not None and not self._tts_task.done():
            self._tts_task.cancel()
        self._tts_muted_until = 0.0

    async def _stop_tts(self) -> None:
        """Cancel and await any active TTS task so the process group is fully terminated and reaped."""
        task = self._tts_task
        self._cancel_tts()
        if task is not None and not task.done():
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._tts_task is task:
            self._tts_task = None

    def _speak_reply(self, message: str, *, simulated: bool = False) -> None:
        """Speak a short reply non-blockingly via `omarchy voice say` when enabled."""
        if not self.config.safety.speak_replies or simulated:
            return
        clean = " ".join(message.strip().split())
        if not clean or clean.startswith("[dry-run]") or clean.startswith("[preview]"):
            return
        clean = clean[:240]
        self._cancel_tts()
        voice = self.config.safety.tts_voice
        if self._tts_runner is not None:
            with contextlib.suppress(Exception):
                self._tts_runner(clean, voice)
            self._tts_muted_until = time.monotonic() + 0.6
            return

        omarchy_bin = shutil.which("omarchy")
        if not omarchy_bin:
            return
        cmd = [omarchy_bin, "voice", "say"]
        if voice:
            cmd.extend(["--voice", voice])
        cmd.append(clean)

        async def _run_tts() -> None:
            proc: asyncio.subprocess.Process | None = None
            cancelled = False
            try:
                proc = await asyncio.create_subprocess_exec(
                    *cmd,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.DEVNULL,
                    stderr=asyncio.subprocess.DEVNULL,
                    start_new_session=True,
                )
                self._tts_proc = proc
                await asyncio.wait_for(proc.wait(), timeout=30.0)
            except (asyncio.CancelledError, TimeoutError) as exc:
                cancelled = isinstance(exc, asyncio.CancelledError)
                if proc is not None and proc.returncode is None:
                    self._signal_tts_group(proc, signal.SIGTERM)
                    try:
                        await asyncio.wait_for(proc.wait(), timeout=1.0)
                    except (TimeoutError, asyncio.CancelledError):
                        self._signal_tts_group(proc, signal.SIGKILL)
                        with contextlib.suppress(Exception):
                            await proc.wait()
            except Exception:
                pass
            finally:
                if self._tts_proc is proc:
                    self._tts_proc = None
                if not cancelled:
                    self._tts_muted_until = time.monotonic() + 0.6

        with contextlib.suppress(RuntimeError):
            self._tts_task = asyncio.create_task(_run_tts(), name="omadive-tts")

    def set_tts(self, enabled: bool | None = None, *, voice: str | None = None) -> dict[str, Any]:
        """Enable, disable, or toggle spoken TTS replies live."""
        if enabled is not None and not isinstance(enabled, bool):
            raise ValueError("'enabled' must be a boolean or omitted.")
        if voice is not None and not isinstance(voice, str):
            raise ValueError("'voice' must be a string or omitted.")
        if enabled is None:
            self.config.safety.speak_replies = not self.config.safety.speak_replies
        else:
            self.config.safety.speak_replies = enabled
        if voice is not None:
            self.config.safety.tts_voice = voice.strip() or None
        if not self.config.safety.speak_replies:
            self._cancel_tts()
        label = "Spoken replies ON" if self.config.safety.speak_replies else "Spoken replies OFF"
        self._set_state(self.state, detail=label)
        self._notify_osd(f"Omadive: {label}")
        return self.snapshot()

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

    def _build_agent(self, llm: LLMProvider, stt: STTProvider | None) -> DesktopAgent:
        return DesktopAgent(
            config=self.config,
            registry=self.registry,
            llm_provider=llm,
            stt_provider=stt,
            on_event=self._on_agent_event,
            on_confirm=self._request_confirmation,
            memory=self._memory,
        )

    @staticmethod
    def _create_providers(config: OmadiveConfig) -> tuple[LLMProvider, STTProvider | None]:
        """Blocking: may start a stopped local model and wait until it is loaded."""
        llm = create_llm_provider(config)
        return llm, create_stt_provider(config, llm_provider=llm)

    async def _load_agent(self) -> None:
        # Private config copy: the event loop may change settings while the thread reads them
        config = self.config.model_copy(deep=True)
        llm, stt = await run_in_daemon_thread(self._create_providers, config)
        if self._agent is None:
            self._agent = self._build_agent(llm, stt)

    def _preload_agent(self) -> asyncio.Task[None] | None:
        """Start (or join) loading the AI backend without waiting; None when it is already loaded."""
        if self._agent is not None:
            return None
        if self._agent_task is None or self._agent_task.done():
            self._agent_task = asyncio.create_task(self._load_agent(), name="omadive-agent-load")
            # Retrieve the exception even if nobody is waiting any more
            self._agent_task.add_done_callback(lambda t: t.cancelled() or t.exception())
        return self._agent_task

    async def _ensure_agent(self) -> DesktopAgent:
        """Return the agent, loading its AI backend off the event loop. Cancelling the caller keeps the load going."""
        announced = False
        while self._agent is None:
            task = self._preload_agent()
            assert task is not None
            await asyncio.wait({task}, timeout=LOADING_NOTICE_SECONDS)
            if self._agent is not None:  # loaded, or replaced by a provider switch meanwhile
                break
            if task.done():
                if not task.cancelled():
                    task.result()
            elif not announced:
                announced = True
                self._set_state("thinking", detail="Loading AI model...")
        self._agent.on_event = self._on_agent_event
        self._agent.on_confirm = self._request_confirmation
        return self._agent

    async def _agent_for_command(self) -> DesktopAgent:
        """Like `_ensure_agent`, but gives up on a slow load instead of running a stale command later."""
        try:
            return await asyncio.wait_for(self._ensure_agent(), timeout=COMMAND_LOAD_WAIT_SECONDS)
        except TimeoutError:
            raise RuntimeError("AI model is still loading. Try again when it is ready.") from None

    async def _on_agent_event(self, event: AgentEvent) -> None:
        self._set_state(
            event.state,
            detail=event.detail,
            last_action=event.tool if event.tool else None,
        )

    async def _on_overlay_target(self, target: OverlayTarget) -> None:
        """Broadcast a click-through visual target overlay to BarWidget.qml and auto-clear it."""
        if self._overlay_clear_task and not self._overlay_clear_task.done():
            self._overlay_clear_task.cancel()
        payload = target.to_dict()
        payload["expires_at"] = round(time.time() + (target.duration_ms / 1000.0), 3)
        self._overlay_target = payload
        self._broadcast(self.snapshot())

        async def _clear_after(delay_s: float, expected: dict[str, Any]) -> None:
            try:
                await asyncio.sleep(delay_s)
                if self._overlay_target is expected:
                    self._overlay_target = None
                    self._broadcast(self.snapshot())
            except asyncio.CancelledError:
                pass

        self._overlay_clear_task = asyncio.create_task(
            _clear_after(max(0.3, target.duration_ms / 1000.0), payload),
            name="omadive-overlay-clear",
        )

    async def _request_confirmation(self, req: ConfirmationRequest) -> bool:
        """Hardware-gated local approval hook: waits for bar click or CLI `omadive confirm`/`reject`."""
        loop = asyncio.get_running_loop()
        future: asyncio.Future[bool] = loop.create_future()
        self._confirm_future = future
        expires_at = round(time.time() + req.timeout_seconds, 3)
        self._pending_confirmation = {
            "id": req.id,
            "tool": req.tool,
            "arguments": req.arguments,
            "risk": req.risk,
            "reason": req.reason,
            "expires_at": expires_at,
        }
        arg_preview = json.dumps(req.arguments, ensure_ascii=False) if req.arguments else ""
        detail = f"Confirm {req.tool}{(' ' + arg_preview) if arg_preview else ''}? (Click OSD/bar or run omadive confirm)"
        self._set_state("confirming", detail=detail)
        confirm_title, confirm_sub = self._format_confirmation_summary(req)
        self._notify_osd(
            confirm_title,
            icon="dialog-warning",
            kind="confirm",
            subtitle=confirm_sub,
            duration_ms=int(req.timeout_seconds * 1000),
            expires_at=expires_at,
            confirmation_id=req.id,
        )

        try:
            return bool(await asyncio.wait_for(future, timeout=req.timeout_seconds))
        except TimeoutError:
            return False
        finally:
            if self._confirm_future is future:
                self._pending_confirmation = None
                self._confirm_future = None
            # Clear confirmation highlight overlay & confirm toast once resolved/timed out
            if self._overlay_target is not None:
                self._overlay_target = None
                self._broadcast(self.snapshot())
            self._clear_osd_toast(only_kind="confirm")

    def resolve_confirmation(
        self,
        approved: bool,
        *,
        confirmation_id: str | None = None,
    ) -> dict[str, Any]:
        """Approve or reject the currently pending local confirmation request."""
        pending = self._pending_confirmation
        future = self._confirm_future
        if pending is None or future is None or future.done():
            return {
                "ok": False,
                "error": "No pending confirmation request.",
                "status": self.snapshot(),
            }
        if confirmation_id and pending.get("id") != confirmation_id:
            return {
                "ok": False,
                "error": f"Confirmation ID mismatch (expected {pending.get('id')}).",
                "status": self.snapshot(),
            }
        future.set_result(bool(approved))
        verb = "Approved" if approved else "Rejected"
        self._notify_osd(
            f"{verb}: {pending.get('tool')}",
            kind="approved" if approved else "rejected",
            duration_ms=2200,
        )
        return {
            "ok": True,
            "approved": bool(approved),
            "confirmation": pending,
            "status": self.snapshot(),
        }

    async def set_provider(
        self,
        provider: str,
        *,
        model: str | None = None,
        stt_provider: str | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        """Hot-swap the active LLM / STT provider without restarting the daemon."""
        norm = provider.strip().lower()
        valid = {"auto", "gemini", "openai", "anthropic", "openrouter", "ollama", "omarchy"}
        if norm not in valid:
            raise ValueError(f"Unsupported provider '{provider}'. Choose from {sorted(valid)}.")

        # Build and load the new settings on a copy, so the running provider stays usable until the switch succeeds
        candidate = self.config.model_copy(deep=True)
        new_cfg = candidate.provider
        provider_changed = new_cfg.provider != norm
        initial = self._initial_provider_config
        returning_to_initial = norm == initial.provider.lower()
        new_cfg.provider = norm  # type: ignore[assignment]
        if model:
            new_cfg.model = model.strip()
        elif provider_changed:
            new_cfg.model = initial.model if returning_to_initial else DEFAULT_PROVIDER_MODELS.get(norm, new_cfg.model)
        if stt_provider:
            new_cfg.stt_provider = stt_provider.strip().lower()  # type: ignore[assignment]
        elif provider_changed:
            new_cfg.stt_provider = initial.stt_provider if returning_to_initial else "auto"
        if base_url is not None:
            new_cfg.base_url = base_url.strip() or None
        elif provider_changed:
            new_cfg.base_url = initial.base_url if returning_to_initial else None
        if provider_changed:
            # Under `auto`, `api_key_env` means Gemini's key (see OmadiveConfig.resolve_api_key)
            keep_key_env = returning_to_initial or (norm == "gemini" and initial.provider == "auto")
            new_cfg.api_key_env = initial.api_key_env if keep_key_env else None
            new_cfg.extra_headers = dict(initial.extra_headers) if returning_to_initial else {}

        # The newest switch wins: don't make it wait for an earlier one that is still loading a model
        if self._switch_task is not None and not self._switch_task.done():
            self._switch_task.cancel()
        switch = asyncio.create_task(
            run_in_daemon_thread(self._create_providers, candidate), name="omadive-provider-switch"
        )
        self._switch_task = switch
        try:
            done, _ = await asyncio.wait({switch}, timeout=LOADING_NOTICE_SECONDS)
            if not done:
                self._set_state(self.state, detail=f"Loading {norm} model...")
                await asyncio.wait({switch})
            if switch.cancelled():
                raise RuntimeError(f"Switch to '{norm}' was cancelled.")
            llm, stt = switch.result()

            if self.active and self.config.audio.activation_mode == "live":
                # Verify the new provider supports live streaming before restarting the live session
                _ = self._realtime_session_factory(candidate)
        except Exception as exc:
            if self._switch_task is switch:
                self._set_state(self.state, detail=str(exc), last_error=str(exc))
            raise
        finally:
            if self._switch_task is switch:
                self._switch_task = None

        self.config.provider = new_cfg
        self._agent = self._build_agent(llm, stt)
        if self._agent_task is not None and not self._agent_task.done():
            self._agent_task.cancel()  # was loading the previous provider
        self._agent_task = None
        resolved_label = f"{llm.name}/{getattr(llm, 'model', self.config.provider.model)}"
        detail = f"Provider switched to {resolved_label}"
        if self.active and self.config.audio.activation_mode == "live":
            await self.stop_listening()
            await self.start_listening()
        self._set_state(self.state, detail=detail, last_error="")
        self._notify_osd(detail)
        return self.snapshot()

    async def abort_current_action(self) -> dict[str, Any]:
        """Emergency kill-switch: immediately cancel any in-flight recording, confirmation, or tool loop."""
        await self._cancel_start()
        if self._ptt_recorder is not None:
            with contextlib.suppress(Exception):
                await self._ptt_recorder.cancel()
            self._ptt_recorder = None
            self._ptt_forced = False

        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.cancel()
        self._pending_confirmation = None
        self._confirm_future = None

        await self._stop_tts()

        abort_active_motor_runs()

        if self._live_controller is not None:
            await self._live_controller.abort()

        if self._active_run_task and not self._active_run_task.done():
            self._active_run_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._active_run_task
        self._active_run_task = None

        next_state, _ = self._idle_active_state() if self.active else ("off", "Inactive")
        self._set_state(next_state, detail="Aborted")
        self._notify_osd("Omadive: Aborted")
        return self.snapshot()

    async def start_listening(self) -> dict[str, Any]:
        if self.active:
            if self.config.audio.activation_mode == "ptt":
                return self.snapshot()
            if self.config.audio.activation_mode == "live" and self._live_task and not self._live_task.done():
                return self.snapshot()
            if self._voice_task and not self._voice_task.done():
                return self.snapshot()

        if not self._is_starting():
            self._start_task = asyncio.create_task(self._finish_start(), name="omadive-start")
            # A slow model load continues in the background; status shows it, and stop/toggle/abort cancel it
            await asyncio.wait({self._start_task}, timeout=START_REPLY_SECONDS)
        return self.snapshot()

    def _is_starting(self) -> bool:
        return self._start_task is not None and not self._start_task.done()

    async def _cancel_start(self) -> None:
        task = self._start_task
        self._start_task = None
        if task is not None and not task.done():
            task.cancel()
            await asyncio.wait({task})

    async def _finish_start(self) -> None:
        try:
            agent = await self._ensure_agent()
            live_session: RealtimeSession | None = None
            if self.config.audio.activation_mode == "live":
                live_session = self._realtime_session_factory(self.config)
        except Exception as exc:
            self.active = False
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return

        self.active = True
        self.last_error = ""
        if self.config.audio.activation_mode == "ptt":
            self._set_state("armed", detail="Ready (hold Push-to-Talk)")
        elif self.config.audio.activation_mode == "live":
            assert live_session is not None
            self._live_controller = LiveVoiceController(
                config=self.config,
                agent=agent,
                session=live_session,
                pcm_stream_factory=self._pcm_stream_factory,
                audio_player_factory=self._audio_player_factory,
                on_state=self._set_state,
                on_osd=self._notify_osd,
            )
            self._set_state("live", detail=f"Connecting live ({live_session.name})...")
            self._live_task = asyncio.create_task(self._live_loop(), name="omadive-live-loop")
        else:
            self._set_state("listening", detail="Listening...")
            self._voice_task = asyncio.create_task(self._voice_loop(), name="omadive-voice-loop")

    async def _live_loop(self) -> None:
        controller = self._live_controller
        if controller is None:
            return
        try:
            await controller.run()
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self.active = False
            self._set_state("error", detail=str(exc), last_error=str(exc))
        else:
            # If the remote live session or mic stream closed cleanly on its own, do not stay falsely active!
            if self.active and self._live_controller is controller:
                self.active = False
                self._set_state("off", detail="Live session ended")
        finally:
            if self._live_controller is controller:
                self._live_controller = None

    async def stop_listening(self) -> dict[str, Any]:
        await self._cancel_start()
        self.active = False
        self._ptt_forced = False
        await self._stop_tts()

        if self._confirm_future is not None and not self._confirm_future.done():
            self._confirm_future.cancel()
        self._pending_confirmation = None
        self._confirm_future = None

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

        if self._live_task and not self._live_task.done():
            self._live_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._live_task
        self._live_task = None
        if self._live_controller is not None:
            with contextlib.suppress(Exception):
                await self._live_controller.close()
            self._live_controller = None

        self._set_state("off", detail="Inactive")
        return self.snapshot()

    async def toggle(self) -> dict[str, Any]:
        if self.active or self._is_starting():
            return await self.stop_listening()
        return await self.start_listening()

    async def set_mode(self, mode: str) -> dict[str, Any]:
        norm = mode.strip().lower()
        if norm not in {"ptt", "vad", "live"}:
            raise ValueError(f"Unsupported activation mode '{mode}'. Use 'ptt', 'vad', or 'live'.")
        was_active = self.active or self._is_starting()
        if was_active:
            await self.stop_listening()
        self.config.audio.activation_mode = norm  # type: ignore[assignment]
        if was_active:
            return await self.start_listening()
        self._set_state("off", detail=f"Mode: {norm.upper()} (Inactive)")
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

        if self._pending_confirmation is not None or (
            self._active_run_task is not None and not self._active_run_task.done()
        ):
            return {
                "ok": False,
                "error": "Another command or confirmation is already in progress. Confirm, reject, or abort it first.",
                "status": self.snapshot(),
            }

        if self._ptt_recorder is not None:
            return {"ok": True, "recording": True, "status": self.snapshot()}

        try:
            self._preload_agent()  # usually loaded already; otherwise the clip waits for it after release
            recorder = self._ptt_recorder_factory(self.config.audio)
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return {"ok": False, "error": str(exc), "status": self.snapshot()}

        # Reserve the slot before awaiting so a concurrent press can't open a second capture
        self._ptt_recorder = recorder
        self._ptt_forced = force and not self.active
        try:
            await recorder.start()
        except Exception as exc:
            if self._ptt_recorder is recorder:
                self._ptt_recorder = None
                self._ptt_forced = False
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return {"ok": False, "error": str(exc), "status": self.snapshot()}

        if self._ptt_recorder is not recorder:
            # Key released (or aborted) while the microphone was still opening: close it again
            with contextlib.suppress(Exception):
                await recorder.cancel()
            return {"ok": True, "recording": False, "reason": "released", "status": self.snapshot()}

        self._cancel_tts()
        self._set_state("recording", detail="Recording (Push-to-Talk)...")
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

        idle_state, idle_detail = self._idle_active_state() if self.active else ("off", "Inactive")

        if not clip.should_send:
            self._set_state(idle_state, detail=idle_detail)
            return {
                "ok": True,
                "sent": False,
                "discard_reason": clip.discard_reason,
                "duration_ms": clip.duration_ms,
                "status": self.snapshot(),
            }

        if self._pending_confirmation is not None or (
            self._active_run_task is not None and not self._active_run_task.done()
        ):
            return {
                "ok": False,
                "sent": False,
                "error": "Another command or confirmation is already in progress. Confirm, reject, or abort it first.",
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
        try:
            agent = await self._agent_for_command()
            result = await agent.run_audio(clip.wav_bytes)
        except asyncio.CancelledError:
            idle_state, _ = self._idle_active_state() if self.active else ("off", "Inactive")
            self._set_state(idle_state, detail="Cancelled")
            raise
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return
        finally:
            self._active_run_task = None

        next_state, default_detail = self._idle_active_state() if (self.active and not forced) else ("off", "Inactive")

        if result.ok:
            if result.noop:
                self._set_state(next_state, detail=default_detail)
            else:
                last_act = result.actions[-1]["tool"] if result.actions else self.last_action
                reply_text = result.reply or "Done"
                self._set_state(
                    next_state,
                    detail=reply_text,
                    last_reply=result.reply,
                    last_action=last_act,
                    last_error="",
                )
                self._notify_osd(reply_text)
                if result.reply:
                    self._speak_reply(result.reply, simulated=self._is_simulated_result(result))
        else:
            self._set_state(
                next_state if self.active else "error",
                detail=f"Error: {result.error}",
                last_error=result.error or "Unknown error",
            )
            self._notify_osd(f"Error: {result.error}", icon="dialog-error")

    async def run_text_command(
        self,
        text: str,
        *,
        dry_run: bool | None = None,
        preview_only: bool = False,
    ) -> dict[str, Any]:
        if self._pending_confirmation is not None or (
            self._active_run_task is not None and not self._active_run_task.done()
        ):
            return {
                "ok": False,
                "error": "Another command or confirmation is already in progress. Confirm, reject, or abort it first.",
                "status": self.snapshot(),
            }

        async def _run() -> AgentRunResult:
            agent = await self._agent_for_command()
            return await agent.run_text(text, dry_run=dry_run, preview_only=preview_only)

        prev_state, prev_detail = self._idle_active_state() if self.active else ("off", "Ready")
        # Loading is part of the run, so it blocks other commands and can be aborted
        task = asyncio.create_task(_run())
        self._active_run_task = task
        try:
            result = await task
        except asyncio.CancelledError:
            self._set_state(prev_state, detail="Cancelled")
            return {"ok": False, "error": "Cancelled", "status": self.snapshot()}
        except Exception as exc:
            self._set_state("error", detail=str(exc), last_error=str(exc))
            return {"ok": False, "error": str(exc), "status": self.snapshot()}
        finally:
            if self._active_run_task is task:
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
            if result.reply and not result.noop:
                self._notify_osd(result.reply)
                self._speak_reply(
                    result.reply,
                    simulated=self._is_simulated_result(result, dry_run=dry_run, preview_only=preview_only),
                )
        else:
            self._set_state(
                "error" if not self.active else prev_state,
                detail=result.error or "Error",
                last_error=result.error or "Error",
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
        await self._ensure_agent()
        try:
            async for event in self._audio_stream_factory(self.config.audio):
                if not self.active:
                    break
                if event.kind == "wake_word":
                    if (
                        not self._is_tts_active_or_tail()
                        and self._pending_confirmation is None
                        and (self._active_run_task is None or self._active_run_task.done())
                    ):
                        label = event.wake_word or "wake word"
                        self._set_state("speech", detail=f"Wake word ({label}) — speak now...")
                        self._notify_osd(f"Omadive: Listening ({label})...")
                elif event.kind == "wake_timeout":
                    if (
                        not self._is_tts_active_or_tail()
                        and self._pending_confirmation is None
                        and (self._active_run_task is None or self._active_run_task.done())
                        and self.state == "speech"
                    ):
                        self._set_state("listening", detail="Listening...")
                elif event.kind == "speech_start":
                    if (
                        not self._is_tts_active_or_tail()
                        and self._pending_confirmation is None
                        and (self._active_run_task is None or self._active_run_task.done())
                    ):
                        self._set_state("speech", detail="Speech detected...")
                elif event.kind == "utterance":
                    if (
                        self._is_tts_active_or_tail()
                        or self._pending_confirmation is not None
                        or (self._active_run_task is not None and not self._active_run_task.done())
                    ):
                        continue
                    agent = await self._ensure_agent()
                    task = asyncio.create_task(agent.run_audio(event.wav_bytes))
                    self._active_run_task = task
                    try:
                        result = await task
                    except asyncio.CancelledError:
                        current = asyncio.current_task()
                        if not self.active or (current is not None and current.cancelling() > 0):
                            raise
                        self._set_state("listening", detail="Aborted")
                        continue
                    finally:
                        if self._active_run_task is task:
                            self._active_run_task = None

                    if not self.active:
                        break
                    if result.ok:
                        if result.noop:
                            self._set_state("listening", detail="Listening...")
                        else:
                            last_act = result.actions[-1]["tool"] if result.actions else self.last_action
                            reply_text = result.reply or "Done"
                            self._set_state(
                                "listening",
                                detail=reply_text,
                                last_reply=result.reply,
                                last_action=last_act,
                                last_error="",
                            )
                            self._notify_osd(reply_text)
                            if result.reply:
                                self._speak_reply(result.reply, simulated=self._is_simulated_result(result))
                    else:
                        self._set_state(
                            "listening",
                            detail=f"Error: {result.error}",
                            last_error=result.error or "Unknown error",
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
            elif cmd == "abort":
                snap = await self.abort_current_action()
                await self._write_json(writer, {"ok": True, "status": snap})
            elif cmd == "confirm":
                res = self.resolve_confirmation(True, confirmation_id=req.get("id"))
                await self._write_json(writer, res)
            elif cmd == "reject":
                res = self.resolve_confirmation(False, confirmation_id=req.get("id"))
                await self._write_json(writer, res)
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
            elif cmd == "set_tts":
                try:
                    raw_enabled = req.get("enabled")
                    if raw_enabled is not None and not isinstance(raw_enabled, bool):
                        raise ValueError("'enabled' must be a boolean or omitted.")
                    raw_voice = req.get("voice")
                    if raw_voice is not None and not isinstance(raw_voice, str):
                        raise ValueError("'voice' must be a string or omitted.")
                    snap = self.set_tts(raw_enabled, voice=raw_voice)
                    await self._write_json(writer, {"ok": True, "status": snap})
                except ValueError as exc:
                    await self._write_json(writer, {"ok": False, "error": str(exc), "status": self.snapshot()})
            elif cmd == "set_provider":
                try:
                    request = asyncio.create_task(
                        self.set_provider(
                            str(req.get("provider", "")),
                            model=req.get("model"),
                            stt_provider=req.get("stt_provider"),
                            base_url=req.get("base_url"),
                        ),
                        name="omadive-set-provider",
                    )
                    self._switch_requests.add(request)
                    request.add_done_callback(self._switch_requests.discard)
                    request.add_done_callback(lambda t: t.cancelled() or t.exception())
                    # A slow model load continues in the background; its outcome is reported via status
                    done, _ = await asyncio.wait({request}, timeout=START_REPLY_SECONDS)
                    if done:
                        await self._write_json(writer, {"ok": True, "status": request.result()})
                    else:
                        await self._write_json(writer, {"ok": True, "loading": True, "status": self.snapshot()})
                except Exception as exc:
                    await self._write_json(writer, {"ok": False, "error": str(exc), "status": self.snapshot()})
            elif cmd == "clear_memory":
                self._memory.clear()
                await self._write_json(writer, {"ok": True, "status": self.snapshot()})
            elif cmd == "live_frame":
                if self._live_controller is None:
                    await self._write_json(
                        writer,
                        {"ok": False, "error": "No active live streaming session.", "status": self.snapshot()},
                    )
                else:
                    scope = str(req.get("scope", "active_window"))
                    cap = await self.registry.execute("capture_screen", {"scope": scope})
                    if cap.ok and cap.image_bytes:
                        await self._live_controller.send_screen_frame(
                            cap.image_bytes,
                            mime_type=cap.image_mime_type,
                        )
                        await self._write_json(writer, {"ok": True, "status": self.snapshot()})
                    else:
                        await self._write_json(
                            writer,
                            {"ok": False, "error": cap.error or "Screen capture failed.", "status": self.snapshot()},
                        )
            elif cmd == "text":
                text = str(req.get("text", ""))
                req_dry_run = bool(req.get("dry_run")) if req.get("dry_run") is not None else False
                req_preview = bool(req.get("preview_only", False))
                res = await self.run_text_command(
                    text,
                    dry_run=True if req_dry_run else None,
                    preview_only=req_preview,
                )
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
        set_overlay_callback(self._on_overlay_target)
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(sock))
        os.chmod(sock, 0o600)

    async def close(self) -> None:
        self._stop_event.set()
        await self._stop_tts()
        set_overlay_callback(None)
        if self._overlay_clear_task and not self._overlay_clear_task.done():
            self._overlay_clear_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._overlay_clear_task
        self._overlay_target = None
        if self._osd_clear_task and not self._osd_clear_task.done():
            self._osd_clear_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._osd_clear_task
        self._osd_toast = None
        await self.stop_listening()
        for load in (self._agent_task, self._switch_task):
            if load is not None:
                load.cancel()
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
                "detail": "Daemon not running (click to start)",
                "pending_confirmation": None,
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
