"""Core desktop voice/text agent loop connecting providers to the canonical ToolRegistry."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from omadive.config import OmadiveConfig
from omadive.providers.base import LLMProvider, Message, STTProvider, ToolResponse
from omadive.tools.registry import ToolRegistry, ToolResult


@dataclass(slots=True)
class AgentEvent:
    """Live telemetry emitted during agent execution for UI / daemon subscribers."""

    state: str
    detail: str = ""
    tool: str | None = None
    ok: bool | None = None


@dataclass(slots=True)
class AgentRunResult:
    """Final outcome of a single voice or text command."""

    ok: bool
    reply: str = ""
    actions: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None
    noop: bool = False


EventCallback = Callable[[AgentEvent], Awaitable[None]]


def build_system_prompt(language: str = "de") -> str:
    return (
        "You are Omadive, a fast, precise real-time voice desktop assistant for Omarchy Linux (Hyprland / Wayland).\n"
        f"Preferred response language: {language}.\n\n"
        "Rules:\n"
        "1. Use the provided tools immediately to fulfill desktop, window, workspace, typing, clipboard, volume, or media commands.\n"
        "2. Each user turn includes a live JSON snapshot of open windows, the active window, workspaces, and monitors. "
        "Use addresses/workspace IDs from that snapshot directly instead of making unnecessary inspection calls.\n"
        "3. You may chain multiple tool calls when a single user request requires several steps "
        "(e.g., open an app and move it to workspace 3, or focus a window and make it wider).\n"
        "4. If the audio contains only background noise, silence, coughs, or speech clearly not addressed as a command, "
        "do NOT invoke any tool and reply with the exact token: NOOP\n"
        "5. After executing tools, reply in one concise sentence confirming what you did (or clearly explain why an action failed)."
    )


class DesktopAgent:
    """Orchestrates live desktop state capture, AI planning, and safe tool execution."""

    def __init__(
        self,
        *,
        config: OmadiveConfig,
        registry: ToolRegistry,
        llm_provider: LLMProvider,
        stt_provider: STTProvider | None = None,
        on_event: EventCallback | None = None,
    ) -> None:
        self.config = config
        self.registry = registry
        self.llm = llm_provider
        self.stt = stt_provider
        self.on_event = on_event

    async def _emit(self, event: AgentEvent) -> None:
        if self.on_event is not None:
            await self.on_event(event)

    async def _fetch_desktop_snapshot(self) -> str:
        res = await self.registry.execute("get_desktop_state")
        if res.ok:
            return json.dumps(res.result, ensure_ascii=False)
        return json.dumps({"note": "Hyprland state unavailable", "error": res.error})

    async def run_text(self, command_text: str) -> AgentRunResult:
        """Execute a natural-language desktop command given as text."""
        text = command_text.strip()
        if not text:
            return AgentRunResult(ok=True, reply="", noop=True)

        snapshot = await self._fetch_desktop_snapshot()
        prompt = (
            f"Current Hyprland desktop state (JSON):\n{snapshot}\n\n"
            f"User command:\n{text}"
        )
        return await self._run_loop([Message(role="user", text=prompt)])

    async def run_audio(self, wav_bytes: bytes, *, mime_type: str = "audio/wav") -> AgentRunResult:
        """Execute a spoken desktop command from WAV audio bytes."""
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
            await self._emit(AgentEvent(state="thinking", detail="Transkribiere Sprache..."))
            transcript = await self.stt.transcribe(
                wav_bytes,
                mime_type=mime_type,
                language=self.config.language,
            )
            if not transcript.strip():
                return AgentRunResult(ok=True, reply="", noop=True)
            return await self.run_text(transcript)

        snapshot = await self._fetch_desktop_snapshot()
        prompt = (
            f"Current Hyprland desktop state (JSON):\n{snapshot}\n\n"
            "Listen carefully to the attached audio clip. If it contains a desktop/system command, "
            "execute the appropriate tool(s). If it is silence, noise, or not a command, reply with NOOP."
        )
        user_msg = Message(
            role="user",
            text=prompt,
            audio_bytes=wav_bytes,
            audio_mime_type=mime_type,
        )
        return await self._run_loop([user_msg])

    async def _run_loop(self, messages: list[Message]) -> AgentRunResult:
        system_prompt = build_system_prompt(self.config.language)
        tools = self.registry.list_specs()
        executed_actions: list[dict[str, Any]] = []
        dry_run = self.config.safety.mode == "dry-run"
        allow_destructive = self.config.safety.allow_close_window or self.config.safety.mode == "permissive"

        for _ in range(self.config.provider.max_tool_rounds):
            await self._emit(AgentEvent(state="thinking", detail="Verarbeite Befehl..."))
            try:
                turn = await self.llm.generate(
                    system_prompt=system_prompt,
                    messages=messages,
                    tools=tools,
                )
            except Exception as exc:
                await self._emit(AgentEvent(state="error", detail=str(exc), ok=False))
                return AgentRunResult(ok=False, actions=executed_actions, error=str(exc))

            if not turn.tool_calls:
                reply = turn.text.strip()
                is_noop = reply.upper() == "NOOP" or (not reply and not executed_actions)
                if not is_noop and self.config.safety.notify_on_action and executed_actions:
                    await self.registry.execute(
                        "send_notification",
                        {"title": "Omadive", "body": reply or f"{len(executed_actions)} Aktion(en) ausgeführt"},
                    )
                return AgentRunResult(
                    ok=True,
                    reply="" if is_noop else reply,
                    actions=executed_actions,
                    noop=is_noop,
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
                await self._emit(
                    AgentEvent(state="executing", detail=f"Führe {tc.name} aus...", tool=tc.name)
                )
                result: ToolResult = await self.registry.execute(
                    tc.name,
                    tc.arguments,
                    dry_run=dry_run,
                    allow_destructive=allow_destructive,
                )
                payload = result.to_dict()
                executed_actions.append(payload)
                tool_responses.append(
                    ToolResponse(call_id=tc.id, name=tc.name, payload=payload)
                )

            messages.append(Message(role="tool", tool_responses=tool_responses))

        return AgentRunResult(
            ok=False,
            actions=executed_actions,
            error=f"Exceeded max tool rounds ({self.config.provider.max_tool_rounds}).",
        )
