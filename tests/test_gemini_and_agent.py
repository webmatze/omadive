"""Tests for GeminiProvider and DesktopAgent multi-round tool-calling loop."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from omadive.agent import AgentEvent, DesktopAgent
from omadive.config import OmadiveConfig
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.providers.gemini import GeminiProvider, messages_to_gemini_contents, tool_specs_to_gemini_tools
from omadive.tools import ToolRegistry, ToolRisk, create_default_registry


def test_gemini_schema_and_message_conversion() -> None:
    registry = create_default_registry()
    tools = tool_specs_to_gemini_tools(registry.list_specs())
    assert len(tools) == 1
    assert len(tools[0].function_declarations) == len(registry.names())

    contents = messages_to_gemini_contents(
        [
            Message(role="user", text="Make the window larger", audio_bytes=b"RIFF....", audio_mime_type="audio/wav"),
            Message(
                role="assistant",
                tool_calls=[ToolCall(id="1", name="resize_window", arguments={"preset": "larger"})],
            ),
        ]
    )
    assert len(contents) == 2
    assert contents[0].role == "user"
    assert len(contents[0].parts) == 2  # audio bytes + text
    assert contents[1].role == "model"


@pytest.mark.asyncio
async def test_gemini_provider_generate_parses_tool_calls() -> None:
    captured: dict[str, Any] = {}

    class FakeModels:
        async def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
            captured["model"] = model
            captured["contents"] = contents
            captured["config"] = config
            return SimpleNamespace(
                function_calls=[
                    SimpleNamespace(id="fc_1", name="switch_workspace", args={"target": "2"}),
                ],
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[SimpleNamespace(text="", thought=False)]
                        )
                    )
                ],
                text="",
            )

    fake_client = SimpleNamespace(aio=SimpleNamespace(models=FakeModels()))
    provider = GeminiProvider(client=fake_client, model="gemini-3.5-flash-lite")
    reg = create_default_registry()

    turn = await provider.generate(
        system_prompt="You control Hyprland.",
        messages=[Message(role="user", text="Switch to workspace 2")],
        tools=reg.list_specs(),
    )
    assert captured["model"] == "gemini-3.5-flash-lite"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].name == "switch_workspace"
    assert turn.tool_calls[0].arguments == {"target": "2"}


class SequenceMockProvider(LLMProvider):
    name = "mock"
    supports_native_audio = True

    def __init__(self, turns: list[ProviderTurn]) -> None:
        self._turns = list(turns)
        self.calls: list[list[Message]] = []

    async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
        self.calls.append(list(messages))
        return self._turns.pop(0)


@pytest.mark.asyncio
async def test_agent_executes_audio_tool_loop_and_emits_events() -> None:
    reg = ToolRegistry()
    executed: list[tuple[str, dict[str, Any]]] = []

    async def fake_state() -> dict[str, Any]:
        return {"active_workspace": {"id": 1}, "windows": []}

    async def fake_switch(target: str) -> dict[str, Any]:
        executed.append(("switch_workspace", {"target": target}))
        return {"workspace": target}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="switch_workspace", description="switch", parameters={"type": "object", "properties": {"target": {"type": "string"}}}, handler=fake_switch, risk=ToolRisk.ACTION)

    provider = SequenceMockProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="1", name="switch_workspace", arguments={"target": "3"})]),
            ProviderTurn(text="Switched to workspace 3."),
        ]
    )
    events: list[AgentEvent] = []

    async def on_event(ev: AgentEvent) -> None:
        events.append(ev)

    agent = DesktopAgent(
        config=OmadiveConfig(),
        registry=reg,
        llm_provider=provider,
        on_event=on_event,
    )

    result = await agent.run_audio(b"RIFFfakewav")
    assert result.ok
    assert not result.noop
    assert "workspace 3" in result.reply.lower()
    assert executed == [("switch_workspace", {"target": "3"})]
    assert any(e.state == "executing" and e.tool == "switch_workspace" for e in events)
    assert len(provider.calls) == 2


@pytest.mark.asyncio
async def test_agent_handles_noop_audio() -> None:
    reg = ToolRegistry()

    async def fake_state() -> dict[str, Any]:
        return {"windows": []}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)

    provider = SequenceMockProvider([ProviderTurn(text="NOOP")])
    agent = DesktopAgent(config=OmadiveConfig(), registry=reg, llm_provider=provider)

    result = await agent.run_audio(b"RIFFsilence")
    assert result.ok
    assert result.noop
    assert result.reply == ""
    assert result.actions == []
