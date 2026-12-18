"""Full-duplex real-time voice streaming coordinator with instant barge-in and full safety gating."""

from __future__ import annotations

import asyncio
import contextlib
import time
from collections.abc import AsyncIterator, Callable
from typing import Any

from omadive.agent import DesktopAgent, MemoryTurn, build_system_prompt
from omadive.audio.capture import stream_pipewire_pcm
from omadive.audio.playback import PipeWireAudioPlayer
from omadive.config import AudioConfig, OmadiveConfig
from omadive.providers.base import ToolCall, ToolResponse
from omadive.providers.realtime import RealtimeEvent, RealtimeSession
from omadive.tools.pointer import is_preview_only_mode
from omadive.tools.registry import ToolResult

PcmStreamFactory = Callable[..., AsyncIterator[bytes]]
AudioPlayerFactory = Callable[..., Any]
LiveStateCallback = Callable[..., None]


class LiveVoiceController:
    """Runs a bidirectional RealtimeSession alongside PipeWire mic capture, playback, and guarded tools."""

    def __init__(
        self,
        *,
        config: OmadiveConfig,
        agent: DesktopAgent,
        session: RealtimeSession,
        pcm_stream_factory: PcmStreamFactory = stream_pipewire_pcm,
        audio_player_factory: AudioPlayerFactory = PipeWireAudioPlayer,
        on_state: LiveStateCallback | None = None,
        on_osd: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config
        self.agent = agent
        self.session = session
        self._pcm_stream_factory = pcm_stream_factory
        self._audio_player_factory = audio_player_factory
        self._on_state = on_state
        self._on_osd = on_osd

        self._player: Any | None = None
        self._mic_task: asyncio.Task[None] | None = None
        self._tool_queue: asyncio.Queue[list[ToolCall]] = asyncio.Queue()
        self._tool_worker_task: asyncio.Task[None] | None = None
        self._active_tool_task: asyncio.Task[None] | None = None
        self._active_call_ids: set[str] = set()
        self._drop_audio_until_next_turn: bool = False
        self._stopped = False

        # Per-turn telemetry for session memory, max_steps circuit breaker, and audit logging
        self._turn_started: float = time.monotonic()
        self._input_parts: list[str] = []
        self._output_parts: list[str] = []
        self._turn_actions: list[dict[str, Any]] = []
        self._turn_steps: int = 0

    def _emit_state(
        self,
        state: str,
        *,
        detail: str | None = None,
        last_reply: str | None = None,
        last_action: str | None = None,
        last_error: str | None = None,
    ) -> None:
        if self._on_state is not None:
            self._on_state(
                state,
                detail=detail,
                last_reply=last_reply,
                last_action=last_action,
                last_error=last_error,
            )

    def _reset_turn(self) -> None:
        self._turn_started = time.monotonic()
        self._input_parts.clear()
        self._output_parts.clear()
        self._turn_actions.clear()
        self._turn_steps = 0

    def _has_pending_tools(self) -> bool:
        return (self._active_tool_task is not None and not self._active_tool_task.done()) or not self._tool_queue.empty()

    def _drain_tool_queue(self) -> None:
        while not self._tool_queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._tool_queue.get_nowait()

    async def _cancel_active_tools(self) -> None:
        self._drain_tool_queue()
        task = self._active_tool_task
        self._active_call_ids.clear()
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task
        if self._active_tool_task is task:
            self._active_tool_task = None

    async def _handle_barge_in(
        self,
        *,
        notify_server: bool = False,
        detail: str = "Listening (barge-in)...",
    ) -> None:
        """Immediately flush audio output, suppress trailing audio chunks, and cancel in-flight tools."""
        self._drop_audio_until_next_turn = True
        if self._player is not None:
            with contextlib.suppress(Exception):
                await self._player.interrupt()
        await self._cancel_active_tools()
        if notify_server:
            with contextlib.suppress(Exception):
                await self.session.cancel_response()
        self._output_parts.clear()
        self._emit_state("speech" if not notify_server else "live", detail=detail)

    async def abort(self) -> None:
        """Explicit user abort (`omadive abort`): cancel playback/tools, audit partial actions, stay live."""
        await self._handle_barge_in(notify_server=True, detail="Aborted (still live)")
        if self._turn_actions or self._input_parts:
            transcript = " ".join(p.strip() for p in self._input_parts if p.strip()).strip()
            duration_ms = int((time.monotonic() - self._turn_started) * 1000)
            self.agent.audit.record(
                source="live",
                provider=self.session.name,
                model=self.session.model,
                command=transcript or "(live voice)",
                actions=list(self._turn_actions),
                ok=False,
                error="Aborted",
                duration_ms=duration_ms,
            )
        self._reset_turn()

    async def send_screen_frame(self, image_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        """Push an on-demand screenshot frame directly into the active live session."""
        if image_bytes:
            await self.session.send_image(image_bytes, mime_type=mime_type)

    async def _execute_tool_batch(self, tool_calls: list[ToolCall]) -> None:
        dry_run = self.config.safety.mode == "dry-run"
        effective_preview = is_preview_only_mode()
        allow_destructive = self.config.safety.allow_close_window or self.config.safety.mode == "permissive"
        max_steps = max(1, self.config.safety.max_steps)

        responses: list[ToolResponse] = []
        self._active_call_ids = {tc.id for tc in tool_calls}
        try:
            for tc in tool_calls:
                if self._turn_steps >= max_steps:
                    err = f"Safety circuit breaker: exceeded max_steps ({max_steps})."
                    res = ToolResult(ok=False, tool=tc.name, error=err)
                    self._emit_state("error", detail=err, last_error=err)
                elif tc.parse_error:
                    res = ToolResult(
                        ok=False,
                        tool=tc.name,
                        error=f"Refused to execute '{tc.name}' due to malformed arguments: {tc.parse_error}",
                    )
                else:
                    res = await self.agent._gate_and_execute_tool(
                        tc.name,
                        tc.arguments,
                        dry_run=dry_run,
                        effective_preview=effective_preview,
                        allow_destructive=allow_destructive,
                        detail_prefix="Live",
                    )

                self._turn_steps += 1
                payload = res.to_dict()
                self._turn_actions.append(payload)
                responses.append(
                    ToolResponse(
                        call_id=tc.id,
                        name=tc.name,
                        payload=payload,
                        image_bytes=res.image_bytes,
                        image_mime_type=res.image_mime_type,
                    )
                )

            if responses:
                await self.session.send_tool_responses(responses)
        finally:
            self._active_call_ids.clear()

    async def _tool_worker_loop(self) -> None:
        """Execute queued tool batches off the receive loop so barge-in and stop never block."""
        while not self._stopped:
            batch = await self._tool_queue.get()
            if self._stopped:
                break
            task = asyncio.create_task(self._execute_tool_batch(batch), name="omadive-live-tools")
            self._active_tool_task = task
            try:
                await task
            except asyncio.CancelledError:
                # If the worker itself is being cancelled (shutdown), propagate cancellation immediately!
                current = asyncio.current_task()
                if self._stopped or (current is not None and current.cancelling() > 0):
                    if not task.done():
                        task.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await task
                    raise
                # Otherwise only the active tool batch was cancelled by barge-in/abort; keep worker alive.
            finally:
                if self._active_tool_task is task:
                    self._active_tool_task = None

    def _finalize_turn(self) -> None:
        transcript = " ".join(p.strip() for p in self._input_parts if p.strip()).strip()
        reply = "".join(self._output_parts).strip()
        actions = list(self._turn_actions)
        if not transcript and not reply and not actions:
            self._reset_turn()
            self._emit_state("live", detail="Live streaming...")
            return

        duration_ms = int((time.monotonic() - self._turn_started) * 1000)
        all_ok = all(bool(a.get("ok", True)) for a in actions)
        last_act = str(actions[-1]["tool"]) if actions and actions[-1].get("tool") else None
        any_simulated = (
            self.config.safety.mode == "dry-run"
            or is_preview_only_mode()
            or any(
                bool(a.get("dry_run"))
                or (isinstance(a.get("result"), dict) and bool(a["result"].get("preview")))
                for a in actions
            )
        )

        if not any_simulated:
            self.agent.memory.add(
                MemoryTurn(
                    command=transcript or "(live voice)",
                    actions=[str(a.get("tool", "")) for a in actions if a.get("tool")],
                    reply=reply,
                    ok=all_ok,
                )
            )
        self.agent.audit.record(
            source="live",
            provider=self.session.name,
            model=self.session.model,
            command=transcript or "(live voice)",
            actions=actions,
            reply=reply,
            ok=all_ok,
            duration_ms=duration_ms,
        )

        self._emit_state(
            "live",
            detail=reply or "Live streaming...",
            last_reply=reply if reply else None,
            last_action=last_act,
            last_error="",
        )
        if reply and self._on_osd is not None:
            self._on_osd(reply)
        self._reset_turn()

    async def _mic_pump(self) -> None:
        audio_cfg: AudioConfig = self.config.audio
        async for chunk in self._pcm_stream_factory(audio_cfg, sample_rate=self.session.input_sample_rate):
            if self._stopped:
                break
            await self.session.send_audio(chunk)

    async def _receive_loop(self) -> None:
        async for event in self.session.receive():
            if self._stopped:
                break
            await self._dispatch_event(event)

    async def run(self) -> None:
        """Connect the live session and pump bidirectional audio, vision, and tool calls until closed/cancelled."""
        self._stopped = False
        self._drop_audio_until_next_turn = False
        self._reset_turn()

        snapshot = await self.agent._fetch_desktop_snapshot()
        memory_ctx = self.agent.memory.format_context()
        system_prompt = build_system_prompt(self.config.language)
        extra = [
            "Live voice session mode is active. Keep spoken confirmations ultra-brief (1 short sentence). "
            "If the user interrupts you, stop immediately. Because desktop state changes over time during a live "
            "session, call `get_desktop_state` when you need fresh window/workspace state.",
            f"Initial Hyprland desktop state (JSON):\n{snapshot}",
        ]
        if memory_ctx:
            extra.append(memory_ctx)
        full_prompt = system_prompt + "\n\n" + "\n\n".join(extra)

        if self.config.provider.live_audio_output:
            self._player = self._audio_player_factory(sample_rate=self.session.output_sample_rate, channels=1)

        await self.session.connect(system_prompt=full_prompt, tools=self.agent.registry.list_specs())
        self._emit_state("live", detail=f"Live streaming ({self.session.name})...")

        self._tool_worker_task = asyncio.create_task(self._tool_worker_loop(), name="omadive-live-tool-worker")
        self._mic_task = asyncio.create_task(self._mic_pump(), name="omadive-live-mic")
        recv_task = asyncio.create_task(self._receive_loop(), name="omadive-live-recv")
        try:
            done, pending = await asyncio.wait(
                {self._mic_task, recv_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            # If either the microphone stream or remote session exits, shut down the peer cleanly
            # so we never stay silently deaf or half-open.
            for task in pending:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task
            for task in done:
                if not task.cancelled():
                    exc = task.exception()
                    if exc is not None:
                        raise exc
        finally:
            if not recv_task.done():
                recv_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await recv_task
            await self.close()

    async def _dispatch_event(self, event: RealtimeEvent) -> None:
        if event.kind == "ready":
            self._emit_state("live", detail=f"Live streaming ({self.session.name})...")
        elif event.kind == "input_transcript" and event.text:
            self._drop_audio_until_next_turn = False
            self._input_parts.append(event.text)
            self._emit_state("speech", detail=event.text.strip()[:120])
        elif event.kind in {"output_transcript", "text"} and event.text:
            if not self._drop_audio_until_next_turn:
                self._output_parts.append(event.text)
        elif event.kind == "audio" and event.audio_bytes:
            if self._drop_audio_until_next_turn:
                return
            if self.config.provider.live_audio_output and self._player is not None:
                self._emit_state("speaking", detail="Speaking...")
                await self._player.write(event.audio_bytes)
        elif event.kind == "interrupted":
            await self._handle_barge_in(notify_server=False)
        elif event.kind == "tool_call_cancel":
            if self._active_call_ids.intersection(event.cancelled_call_ids):
                await self._cancel_active_tools()
        elif event.kind == "tool_call" and event.tool_calls:
            # Never await tool execution on the receive loop: enqueue immediately so barge-in & stop are instant!
            self._drop_audio_until_next_turn = False
            self._tool_queue.put_nowait(event.tool_calls)
        elif event.kind == "turn_complete":
            was_suppressed = self._drop_audio_until_next_turn
            self._drop_audio_until_next_turn = False
            if was_suppressed:
                self._emit_state("live", detail="Live streaming...")
                return
            # Only finalize & reset max_steps when no tool calls from this turn are still pending/running
            if not self._has_pending_tools():
                self._finalize_turn()
        elif event.kind == "error":
            err = event.error or "Live session error"
            self._emit_state("error", detail=f"Error: {err}", last_error=err)

    async def close(self) -> None:
        self._stopped = True
        await self._cancel_active_tools()
        if self._tool_worker_task is not None and not self._tool_worker_task.done():
            self._tool_worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._tool_worker_task
        self._tool_worker_task = None
        if self._mic_task is not None and not self._mic_task.done():
            self._mic_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._mic_task
        self._mic_task = None
        if self._player is not None:
            with contextlib.suppress(Exception):
                await self._player.close()
            self._player = None
        with contextlib.suppress(Exception):
            await self.session.close()
