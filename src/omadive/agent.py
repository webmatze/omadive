"""Core desktop voice/text agent loop with session memory, safety confirmation gates, and audit logging."""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections import deque
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from omadive.audit import AuditLogger
from omadive.config import OmadiveConfig
from omadive.fast_path import FastPathMatch, FastPathRouter
from omadive.providers.base import LLMProvider, Message, STTProvider, ToolResponse
from omadive.tools.coding import resolve_handoff_target, set_default_coding_agent
from omadive.tools.motor import set_default_motor_config
from omadive.tools.pointer import is_preview_only_mode, resolve_target_coordinates
from omadive.tools.registry import ToolRegistry, ToolResult, ToolRisk

_POINTER_PREVIEW_TOOLS = frozenset(
    {"move_mouse", "click_at", "drag_mouse", "scroll_at", "show_target_overlay", "run_vision_motor"}
)
logger = logging.getLogger(__name__)


@dataclass(slots=True)
class AgentEvent:
    """Live telemetry emitted during agent execution for UI / daemon subscribers."""

    state: str
    detail: str = ""
    tool: str | None = None
    ok: bool | None = None


@dataclass(slots=True)
class ConfirmationRequest:
    """Hardware-gated local approval request for destructive or guarded tool calls."""

    id: str
    tool: str
    arguments: dict[str, Any]
    risk: str
    reason: str
    timeout_seconds: float


@dataclass(slots=True)
class AgentRunResult:
    """Final outcome of a single voice or text command."""

    ok: bool
    reply: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    noop: bool = False
    transcript: str | None = None


@dataclass(slots=True)
class MemoryTurn:
    """Compact summary of a completed turn for short-term cross-app session memory."""

    command: str
    actions: list[str]
    reply: str
    ok: bool
    timestamp: float = field(default_factory=time.time)


class SessionMemory:
    """Bounded ring buffer storing recent command history for follow-up voice references."""

    def __init__(self, max_turns: int = 6) -> None:
        self.max_turns = max(0, int(max_turns))
        self._turns: deque[MemoryTurn] = deque(maxlen=max(1, self.max_turns)) if self.max_turns > 0 else deque(maxlen=1)

    def add(self, turn: MemoryTurn) -> None:
        if self.max_turns <= 0:
            return
        self._turns.append(turn)

    def clear(self) -> None:
        self._turns.clear()

    def recent(self) -> list[MemoryTurn]:
        if self.max_turns <= 0:
            return []
        return list(self._turns)

    def format_context(self) -> str:
        turns = self.recent()
        if not turns:
            return ""
        lines = ["Recent session history (oldest to newest):"]
        for idx, t in enumerate(turns, start=1):
            acts = ", ".join(t.actions) if t.actions else "none"
            lines.append(f"{idx}. Command: {t.command} | Tools: {acts} | Reply: {t.reply}")
        return "\n".join(lines)


EventCallback = Callable[[AgentEvent], Awaitable[None]]
ConfirmCallback = Callable[[ConfirmationRequest], Awaitable[bool]]


def build_system_prompt(language: str = "en") -> str:
    return (
        "You are Omadive, a fast, precise real-time voice desktop assistant for Omarchy Linux (Hyprland / Wayland).\n"
        f"Preferred response language: {language}.\n\n"
        "Rules:\n"
        "1. Prefer deterministic OS tools first: Hyprland window/workspace/app tools, Omarchy native tools (themes, "
        "nightlight, DND, stay-awake, gaps, transparency, brightness, power profile, reminders, OSD), typing, "
        "clipboard, volume, and media controls.\n"
        "2. For in-app UI interactions (clicking buttons, links, form fields, scrolling, or inspecting screen content), "
        "follow 'Semantic-First, Pixels-Second': call `get_ui_elements` (AT-SPI) first; if elements aren't exposed or "
        "visual context is needed, call `capture_screen(scope='active_window')` (privacy-first). Then use `click_at`, "
        "`move_mouse`, `drag_mouse`, or `scroll_at` with matching `coord_space` and normalized 0-1000 coordinates. "
        "For continuous fine visual-motor tasks (dragging sliders, drawing, continuous positioning), you may delegate "
        "to `run_vision_motor` when a vision-motor worker is configured.\n"
        "3. For software engineering, code editing, debugging, git, or repository tasks, prefer `handoff_coding_task` "
        "to delegate cleanly to the user's local coding agent CLI instead of clicking inside an editor.\n"
        "4. Each user turn includes a live JSON snapshot of open windows, the active window, workspaces, and monitors, "
        "and may include recent session history. Use addresses/workspace IDs from that snapshot directly.\n"
        "5. You may chain multiple tool calls when a single user request requires several steps.\n"
        "6. If the audio contains only background noise, silence, coughs, or speech clearly not addressed as a command, "
        "do NOT invoke any tool and reply with the exact token: NOOP\n"
        "7. If a tool reports that confirmation was denied, timed out, or physical mouse takeover occurred, respect it and do not retry.\n"
        "8. After executing tools, reply in one concise sentence confirming what you did (or clearly explain why an action failed)."
    )


class DesktopAgent:
    """Orchestrates live desktop state capture, session memory, AI planning, and guarded tool execution."""

    def __init__(
        self,
        *,
        config: OmadiveConfig,
        registry: ToolRegistry,
        llm_provider: LLMProvider,
        stt_provider: STTProvider | None = None,
        on_event: EventCallback | None = None,
        on_confirm: ConfirmCallback | None = None,
        memory: SessionMemory | None = None,
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.llm = llm_provider
        self.stt = stt_provider
        self.on_event = on_event
        self.on_confirm = on_confirm
        self.memory = memory or SessionMemory(
            max_turns=config.memory.max_turns if config.memory.enabled else 0
        )
        self.audit = audit_logger or AuditLogger(
            config.safety.audit_log_path,
            enabled=config.safety.audit_log,
            max_bytes=config.safety.audit_max_bytes,
            backup_count=config.safety.audit_backup_count,
        )
        self.fast_path = FastPathRouter(config.fast_path)
        set_default_coding_agent(config.safety.coding_agent)
        set_default_motor_config(config.motor)
        for idx, macro in enumerate(config.fast_path.macros):
            for act in macro.actions:
                if act.tool and self.registry.get(act.tool) is None:
                    logger.warning(
                        "Fast-path macro #%d (%s) references unknown tool %r; "
                        "matching phrases will fall through to the LLM.",
                        idx,
                        ", ".join(macro.phrases[:3]),
                        act.tool,
                    )

    async def _emit(self, event: AgentEvent) -> None:
        if self.on_event is not None:
            await self.on_event(event)

    async def _fetch_desktop_snapshot(self) -> str:
        res = await self.registry.execute("get_desktop_state")
        if res.ok:
            return json.dumps(res.result, ensure_ascii=False)
        return json.dumps({"note": "Hyprland state unavailable", "error": res.error})

    def _needs_confirmation(self, tool_name: str, *, dry_run: bool) -> tuple[bool, str]:
        if dry_run or self.config.safety.mode == "permissive":
            return False, ""
        spec = self.registry.get(tool_name)
        if spec is None:
            return False, ""
        if tool_name in self.config.safety.confirm_tools:
            return True, f"Tool '{tool_name}' requires local confirmation by safety policy."
        if self.config.safety.confirm_pointer and tool_name in {"click_at", "drag_mouse", "run_vision_motor"}:
            return True, f"Pointer tool '{tool_name}' requires local confirmation (safety.confirm_pointer = true)."
        if spec.risk == ToolRisk.DESTRUCTIVE and self.config.safety.confirm_destructive:
            return True, f"Destructive tool '{tool_name}' requires local confirmation."
        return False, ""

    async def _gate_and_execute_tool(
        self,
        tool_name: str,
        raw_args: dict[str, Any],
        *,
        dry_run: bool,
        effective_preview: bool,
        allow_destructive: bool,
        detail_prefix: str = "Running",
    ) -> ToolResult:
        """Apply preview/dry-run flags, pointer coordinate pinning, confirmation gate, and execute one tool."""
        exec_args = dict(raw_args)
        tool_dry_run = dry_run
        if effective_preview:
            if tool_name in {"move_mouse", "click_at", "drag_mouse", "scroll_at", "run_vision_motor"}:
                exec_args["preview_only"] = True
            elif tool_name != "show_target_overlay":
                tool_dry_run = True

        needs_confirm, reason = self._needs_confirmation(
            tool_name,
            dry_run=tool_dry_run or bool(exec_args.get("preview_only")),
        )
        if not needs_confirm:
            await self._emit(AgentEvent(state="executing", detail=f"{detail_prefix} {tool_name}...", tool=tool_name))
            return await self.registry.execute(
                tool_name,
                exec_args,
                dry_run=tool_dry_run,
                allow_destructive=allow_destructive,
            )

        if self.on_confirm is None:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=(
                    f"Tool '{tool_name}' requires local confirmation, but no confirmation handler is active. "
                    "Run via daemon/interactive CLI or set safety.confirm_destructive = false."
                ),
            )

        spec = self.registry.get(tool_name)
        # Pin coding handoff directory + resolved agent ONCE before confirmation so the user sees
        # the exact target repo & CLI and switching terminals to run `omadive confirm` cannot retarget it.
        if tool_name == "handoff_coding_task":
            try:
                resolved_agent, _, resolved_dir, dir_src = await resolve_handoff_target(
                    agent=str(exec_args.get("agent", "auto")),
                    directory=exec_args.get("directory") if isinstance(exec_args.get("directory"), str) else None,
                    mode=str(exec_args.get("mode", "interactive")),
                )
            except Exception as exc:
                return ToolResult(ok=False, tool=tool_name, error=str(exc))
            exec_args["agent"] = resolved_agent
            exec_args["directory"] = str(resolved_dir)
            reason = f"{reason} Target: {resolved_agent} in {resolved_dir} ({dir_src})."

        # Pin pointer coordinates to absolute logical layout ONCE before confirmation
        # so focus changes while confirming cannot redirect the approved click/drag.
        if tool_name in {"click_at", "drag_mouse"}:
            c_space = str(exec_args.get("coord_space", "active_window"))
            try:
                if tool_name == "click_at" and "x" in exec_args and "y" in exec_args:
                    plx, ply, _, _ = await resolve_target_coordinates(exec_args["x"], exec_args["y"], c_space)
                    exec_args["x"] = plx
                    exec_args["y"] = ply
                    exec_args["coord_space"] = "absolute"
                    overlay_args: dict[str, Any] | None = {
                        "x": plx,
                        "y": ply,
                        "coord_space": "absolute",
                        "label": f"Confirm click: {exec_args.get('label', '')}".strip(": "),
                        "duration_ms": int(max(1000, self.config.safety.confirm_timeout_seconds * 1000)),
                    }
                elif (
                    tool_name == "drag_mouse"
                    and "start_x" in exec_args
                    and "start_y" in exec_args
                    and "end_x" in exec_args
                    and "end_y" in exec_args
                ):
                    slx, sly, _, _ = await resolve_target_coordinates(
                        exec_args["start_x"], exec_args["start_y"], c_space
                    )
                    elx, ely, _, _ = await resolve_target_coordinates(
                        exec_args["end_x"], exec_args["end_y"], c_space
                    )
                    exec_args["start_x"] = slx
                    exec_args["start_y"] = sly
                    exec_args["end_x"] = elx
                    exec_args["end_y"] = ely
                    exec_args["coord_space"] = "absolute"
                    overlay_args = {
                        "x": min(slx, elx),
                        "y": min(sly, ely),
                        "width": max(24, abs(elx - slx)),
                        "height": max(24, abs(ely - sly)),
                        "coord_space": "absolute",
                        "label": f"Confirm drag: {exec_args.get('label', '')}".strip(": "),
                        "duration_ms": int(max(1000, self.config.safety.confirm_timeout_seconds * 1000)),
                    }
                else:
                    overlay_args = None
                if overlay_args and self.registry.get("show_target_overlay"):
                    await self.registry.execute("show_target_overlay", overlay_args)
            except Exception:
                pass

        req = ConfirmationRequest(
            id=uuid.uuid4().hex[:8],
            tool=tool_name,
            arguments=dict(exec_args),
            risk=spec.risk.value if spec else "action",
            reason=reason,
            timeout_seconds=self.config.safety.confirm_timeout_seconds,
        )
        await self._emit(AgentEvent(state="confirming", detail=f"Confirm {tool_name}?", tool=tool_name))
        approved = await self.on_confirm(req)
        if not approved:
            return ToolResult(
                ok=False,
                tool=tool_name,
                error=f"Action '{tool_name}' was rejected or timed out at local confirmation gate.",
            )

        await self._emit(AgentEvent(state="executing", detail=f"{detail_prefix} {tool_name}...", tool=tool_name))
        return await self.registry.execute(
            tool_name,
            exec_args,
            dry_run=tool_dry_run,
            allow_destructive=allow_destructive,
        )

    async def _run_fast_path(
        self,
        match: FastPathMatch,
        *,
        command_text: str,
        source: str,
        dry_run_override: bool | None = None,
        preview_only: bool = False,
    ) -> AgentRunResult:
        """Execute a deterministic local fast-path match with full safety gates, memory, and audit logging."""
        started = time.monotonic()
        dry_run = (self.config.safety.mode == "dry-run") or bool(dry_run_override)
        effective_preview = bool(preview_only) or is_preview_only_mode()
        allow_destructive = self.config.safety.allow_close_window or self.config.safety.mode == "permissive"
        max_steps = max(1, self.config.safety.max_steps)
        executed_actions: list[dict[str, Any]] = []
        total_steps = 0
        all_ok = True
        first_err: str | None = None

        try:
            for tool_name, raw_args in match.actions:
                if total_steps >= max_steps:
                    all_ok = False
                    first_err = f"Safety circuit breaker: exceeded max_steps ({max_steps})."
                    await self._emit(AgentEvent(state="error", detail=first_err, ok=False))
                    break

                result = await self._gate_and_execute_tool(
                    tool_name,
                    raw_args,
                    dry_run=dry_run,
                    effective_preview=effective_preview,
                    allow_destructive=allow_destructive,
                    detail_prefix="Fast-path",
                )
                total_steps += 1
                executed_actions.append(result.to_dict())
                if not result.ok:
                    all_ok = False
                    first_err = first_err or result.error
                    break
        except asyncio.CancelledError:
            duration_ms = int((time.monotonic() - started) * 1000)
            self.audit.record(
                source=source,
                provider="fast-path",
                model=match.rule,
                command=command_text,
                actions=executed_actions,
                ok=False,
                error="Aborted",
                duration_ms=duration_ms,
            )
            raise

        duration_ms = int((time.monotonic() - started) * 1000)
        any_dry_run = any(bool(a.get("dry_run")) for a in executed_actions)
        any_preview = any(
            isinstance(a.get("result"), dict) and bool(a["result"].get("preview"))
            for a in executed_actions
        )
        tool_names = [str(a.get("tool", "")) for a in executed_actions if a.get("tool")]

        if not all_ok:
            reply = f"Failed: {first_err}"
        elif any_dry_run:
            reply = f"[dry-run] Would execute {', '.join(tool_names)}."
        elif any_preview:
            reply = f"[preview] Highlighted target for {', '.join(tool_names)} without executing."
        else:
            reply = match.reply
            if self.config.safety.notify_on_action and executed_actions:
                await self.registry.execute(
                    "send_notification",
                    {"title": "Omadive", "body": reply or f"Executed {len(executed_actions)} action(s)"},
                )

        if not any_dry_run and not any_preview:
            self.memory.add(
                MemoryTurn(
                    command=command_text,
                    actions=tool_names,
                    reply=reply,
                    ok=all_ok,
                )
            )
        self.audit.record(
            source=source,
            provider="fast-path",
            model=match.rule,
            command=command_text,
            actions=executed_actions,
            reply=reply,
            ok=all_ok,
            error=first_err,
            duration_ms=duration_ms,
        )
        return AgentRunResult(
            ok=all_ok,
            reply=reply,
            actions=executed_actions,
            error=first_err,
            transcript=command_text if source == "voice" else None,
        )

    async def run_text(
        self,
        command_text: str,
        *,
        source: str = "text",
        dry_run: bool | None = None,
        preview_only: bool = False,
    ) -> AgentRunResult:
        """Execute a natural-language desktop command given as text."""
        text = command_text.strip()
        if not text:
            return AgentRunResult(ok=True, reply="", noop=True)

        # Tier 0: Local <30ms deterministic fast-path (skips snapshot + LLM roundtrip)
        if fp_match := self.fast_path.match(text):
            if all(self.registry.get(t) is not None for t, _ in fp_match.actions):
                return await self._run_fast_path(
                    fp_match,
                    command_text=text,
                    source=source,
                    dry_run_override=dry_run,
                    preview_only=preview_only,
                )

        snapshot = await self._fetch_desktop_snapshot()
        memory_ctx = self.memory.format_context()
        sections = [f"Current Hyprland desktop state (JSON):\n{snapshot}"]
        if memory_ctx:
            sections.append(memory_ctx)
        sections.append(f"User command:\n{text}")
        prompt = "\n\n".join(sections)

        return await self._run_loop(
            [Message(role="user", text=prompt)],
            command_summary=text,
            source=source,
            transcript=text if source == "voice" else None,
            dry_run_override=dry_run,
            preview_only=preview_only,
        )

    async def run_audio(self, wav_bytes: bytes, *, mime_type: str = "audio/wav") -> AgentRunResult:
        """Execute a spoken desktop command from WAV audio bytes.

        When an STT provider is configured (e.g. local ``whisper-cli`` or ``openai-whisper``,
        including all non-Gemini LLMs), the transcript flows through :meth:`run_text` and hits
        the local `<30ms` fast-path router first. When using Gemini native-audio mode
        (``provider = "gemini"`` with ``stt_provider = "auto"``), raw audio is sent directly to
        Gemini without local transcription and bypasses the text fast-path.
        """
        if not wav_bytes:
            return AgentRunResult(ok=True, reply="", noop=True)

        if self.stt is not None or not self.llm.supports_native_audio:
            if self.stt is None:
                return AgentRunResult(
                    ok=False,
                    error=(
                        f"Provider '{self.llm.name}' does not support native audio input "
                        "and no STT provider is configured."
                    ),
                )
            await self._emit(AgentEvent(state="thinking", detail=f"Transcribing speech ({self.stt.name})..."))
            try:
                transcript = await self.stt.transcribe(
                    wav_bytes,
                    mime_type=mime_type,
                    language=self.config.language,
                )
            except Exception as exc:
                await self._emit(AgentEvent(state="error", detail=str(exc), ok=False))
                return AgentRunResult(ok=False, error=str(exc))

            if not transcript.strip():
                return AgentRunResult(ok=True, reply="", noop=True, transcript="")
            return await self.run_text(transcript, source="voice")

        snapshot = await self._fetch_desktop_snapshot()
        memory_ctx = self.memory.format_context()
        sections = [f"Current Hyprland desktop state (JSON):\n{snapshot}"]
        if memory_ctx:
            sections.append(memory_ctx)
        sections.append(
            "Listen carefully to the attached audio clip. If it contains a desktop/system command, "
            "execute the appropriate tool(s). If it is silence, noise, or not a command, reply with NOOP."
        )
        user_msg = Message(
            role="user",
            text="\n\n".join(sections),
            audio_bytes=wav_bytes,
            audio_mime_type=mime_type,
        )
        return await self._run_loop([user_msg], command_summary="<native-audio>", source="voice")

    async def _run_loop(
        self,
        messages: list[Message],
        *,
        command_summary: str,
        source: str,
        transcript: str | None = None,
        dry_run_override: bool | None = None,
        preview_only: bool = False,
    ) -> AgentRunResult:
        started = time.monotonic()
        system_prompt = build_system_prompt(self.config.language)
        all_tools = self.registry.list_specs()
        if not getattr(self.llm, "supports_vision", True):
            tools = [t for t in all_tools if t.name != "capture_screen"]
        else:
            tools = all_tools
        executed_actions: list[dict[str, Any]] = []
        dry_run = (self.config.safety.mode == "dry-run") or bool(dry_run_override)
        effective_preview = bool(preview_only) or is_preview_only_mode()
        allow_destructive = self.config.safety.allow_close_window or self.config.safety.mode == "permissive"
        max_steps = max(1, int(self.config.safety.max_steps))
        max_consecutive_errors = max(1, int(self.config.safety.max_consecutive_errors))

        total_steps = 0
        consecutive_errors = 0

        def _finalize(res: AgentRunResult) -> AgentRunResult:
            duration_ms = int((time.monotonic() - started) * 1000)
            if not res.noop:
                self.memory.add(
                    MemoryTurn(
                        command=command_summary,
                        actions=[str(a.get("tool", "")) for a in res.actions if a.get("tool")],
                        reply=res.reply or (res.error or ""),
                        ok=res.ok,
                    )
                )
            self.audit.record(
                source=source,
                # The backend that actually ran, not the configured one (which may be `auto`)
                provider=self.llm.name,
                model=getattr(self.llm, "model", None) or self.config.provider.model,
                command=command_summary,
                actions=res.actions,
                reply=res.reply,
                ok=res.ok,
                noop=res.noop,
                error=res.error,
                duration_ms=duration_ms,
            )
            return res

        try:
            for _ in range(self.config.provider.max_tool_rounds):
                await self._emit(AgentEvent(state="thinking", detail="Processing command..."))
                try:
                    turn = await self.llm.generate(
                        system_prompt=system_prompt,
                        messages=messages,
                        tools=tools,
                    )
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    await self._emit(AgentEvent(state="error", detail=str(exc), ok=False))
                    return _finalize(
                        AgentRunResult(
                            ok=False,
                            actions=executed_actions,
                            error=str(exc),
                            transcript=transcript,
                        )
                    )

                if not turn.tool_calls:
                    reply = turn.text.strip()
                    is_noop = reply.upper() == "NOOP" or (not reply and not executed_actions)
                    if not is_noop and self.config.safety.notify_on_action and executed_actions:
                        await self.registry.execute(
                            "send_notification",
                            {"title": "Omadive", "body": reply or f"Executed {len(executed_actions)} action(s)"},
                        )
                    return _finalize(
                        AgentRunResult(
                            ok=True,
                            reply="" if is_noop else reply,
                            actions=executed_actions,
                            noop=is_noop,
                            transcript=transcript,
                        )
                    )

                messages.append(
                    Message(
                        role="assistant",
                        text=turn.text or None,
                        tool_calls=turn.tool_calls,
                        raw_content=turn.raw_content,
                    )
                )

                tool_responses: list[ToolResponse] = []
                for tc in turn.tool_calls:
                    if total_steps >= max_steps:
                        err = f"Safety circuit breaker: exceeded max_steps ({max_steps})."
                        await self._emit(AgentEvent(state="error", detail=err, ok=False))
                        return _finalize(
                            AgentRunResult(
                                ok=False,
                                actions=executed_actions,
                                error=err,
                                transcript=transcript,
                            )
                        )

                    if tc.parse_error:
                        result = ToolResult(
                            ok=False,
                            tool=tc.name,
                            error=f"Refused to execute '{tc.name}' due to malformed arguments: {tc.parse_error}",
                        )
                    else:
                        result = await self._gate_and_execute_tool(
                            tc.name,
                            tc.arguments,
                            dry_run=dry_run,
                            effective_preview=effective_preview,
                            allow_destructive=allow_destructive,
                            detail_prefix="Running",
                        )

                    total_steps += 1
                    payload = result.to_dict()
                    executed_actions.append(payload)
                    tool_responses.append(
                        ToolResponse(
                            call_id=tc.id,
                            name=tc.name,
                            payload=payload,
                            image_bytes=result.image_bytes,
                            image_mime_type=result.image_mime_type,
                        )
                    )

                    if result.ok:
                        consecutive_errors = 0
                    else:
                        consecutive_errors += 1
                        if consecutive_errors >= max_consecutive_errors:
                            err = (
                                f"Safety circuit breaker: aborted after {consecutive_errors} consecutive tool failures "
                                f"(last: {result.error})."
                            )
                            await self._emit(AgentEvent(state="error", detail=err, ok=False))
                            return _finalize(
                                AgentRunResult(
                                    ok=False,
                                    actions=executed_actions,
                                    error=err,
                                    transcript=transcript,
                                )
                            )

                messages.append(Message(role="tool", tool_responses=tool_responses))
        except asyncio.CancelledError:
            _finalize(
                AgentRunResult(
                    ok=False,
                    actions=executed_actions,
                    error="Aborted",
                    transcript=transcript,
                )
            )
            raise

        return _finalize(
            AgentRunResult(
                ok=False,
                actions=executed_actions,
                error=f"Exceeded max tool rounds ({self.config.provider.max_tool_rounds}).",
                transcript=transcript,
            )
        )
