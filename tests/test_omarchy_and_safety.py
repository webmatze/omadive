"""Tests for Omarchy native tools, SessionMemory, Confirmation Gates, Circuit Breakers, Audit Log, Doctor, and Daemon Hot-Swap."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import pytest

from omadive.agent import ConfirmationRequest, DesktopAgent, SessionMemory
from omadive.audit import AuditLogger, read_audit_history
from omadive.config import MemoryConfig, OmadiveConfig, ProviderConfig, SafetyConfig
from omadive.daemon import OmadiveDaemon, send_daemon_command
from omadive.doctor import doctor_to_json, format_doctor_report, run_doctor
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.tools import ToolRegistry, ToolRisk, create_default_registry
from omadive.tools import omarchy as omarchy_mod


@pytest.mark.asyncio
async def test_omarchy_native_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    invocations: list[list[str]] = []

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        invocations.append(cmd)
        if cmd == ["omarchy", "theme", "list"]:
            return 0, "Catppuccin\nGruvbox\nNord\nRose Pine\n", ""
        if cmd == ["omarchy", "theme", "current"]:
            return 0, "Catppuccin", ""
        if cmd == ["omarchy", "reminder", "show", "--json"]:
            return 0, json.dumps([{"minutes": 10, "message": "Check build"}]), ""
        return 0, "ok", ""

    monkeypatch.setattr(omarchy_mod, "run_subprocess", fake_run)
    reg = create_default_registry()

    themes = await reg.execute("list_themes")
    assert themes.ok and themes.result["current"] == "Catppuccin"
    assert "Nord" in themes.result["themes"]

    # Fuzzy case-insensitive match for "rose pine"
    set_t = await reg.execute("set_theme", {"name": "rose"})
    assert set_t.ok and set_t.result["theme"] == "Rose Pine"
    assert ["omarchy", "theme", "set", "Rose Pine"] in invocations

    assert (await reg.execute("toggle_nightlight")).ok
    assert ["omarchy", "toggle", "nightlight"] in invocations

    assert (await reg.execute("toggle_dnd")).ok
    assert ["omarchy", "toggle", "notification", "silencing"] in invocations

    assert (await reg.execute("toggle_stay_awake", {"mode": "stay-awake"})).ok
    assert ["omarchy", "toggle", "idle", "stay-awake"] in invocations

    assert (await reg.execute("toggle_fullscreen_desktop", {"state": "on"})).ok
    assert ["omarchy", "toggle", "fullscreen", "desktop", "on"] in invocations

    assert (await reg.execute("toggle_window_gaps")).ok
    assert ["omarchy", "hyprland", "window", "gaps", "toggle"] in invocations

    assert (await reg.execute("toggle_window_transparency", {"mode": "glassy"})).ok
    assert ["omarchy", "hyprland", "window", "transparency", "glassy"] in invocations

    assert (await reg.execute("cycle_workspace_layout", {"layout": "scrolling"})).ok
    assert ["omarchy", "hyprland", "workspace", "layout", "toggle", "scrolling"] in invocations

    assert (await reg.execute("set_brightness", {"delta": -15})).ok
    assert ["omarchy", "brightness", "display", "15%-"] in invocations

    assert (await reg.execute("set_power_profile", {"profile": "performance"})).ok
    assert ["omarchy", "powerprofiles", "set", "autodetect", "performance"] in invocations

    assert (await reg.execute("manage_reminders", {"action": "add", "minutes": 5, "message": "Coffee"})).ok
    assert ["omarchy", "reminder", "5", "Coffee"] in invocations

    rem_list = await reg.execute("manage_reminders", {"action": "list"})
    assert rem_list.ok and rem_list.result["reminders"][0]["message"] == "Check build"

    assert (await reg.execute("show_osd", {"message": "Done", "icon": "microphone"})).ok
    assert ["omarchy", "osd", "-m", "Done", "-i", "microphone"] in invocations


class ScriptedProvider(LLMProvider):
    name = "scripted"
    supports_native_audio = False

    def __init__(self, turns: list[ProviderTurn]) -> None:
        self.turns = list(turns)
        self.seen_prompts: list[str] = []

    async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
        if messages and messages[0].text:
            self.seen_prompts.append(messages[0].text)
        return self.turns.pop(0)


@pytest.mark.asyncio
async def test_agent_session_memory_and_audit_log(tmp_path: Path) -> None:
    audit_path = tmp_path / "history.jsonl"
    reg = ToolRegistry()

    async def fake_state() -> dict[str, Any]:
        return {"active_workspace": {"id": 1}, "windows": []}

    async def fake_open(app: str) -> dict[str, Any]:
        return {"opened": app}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="open_app", description="open", parameters={"type": "object", "properties": {"app": {"type": "string"}}}, handler=fake_open, risk=ToolRisk.ACTION)

    provider = ScriptedProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="1", name="open_app", arguments={"app": "firefox"})]),
            ProviderTurn(text="Opened Firefox."),
            ProviderTurn(text="Firefox was just opened on workspace 1."),
        ]
    )
    cfg = OmadiveConfig(
        safety=SafetyConfig(audit_log=True, audit_log_path=audit_path),
        memory=MemoryConfig(enabled=True, max_turns=4),
    )
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=provider)

    res1 = await agent.run_text("Open Firefox")
    assert res1.ok and res1.reply == "Opened Firefox."

    res2 = await agent.run_text("What did I just open?")
    assert res2.ok
    # Second turn prompt MUST include the first turn from SessionMemory
    assert "Recent session history" in provider.seen_prompts[-1]
    assert "Open Firefox" in provider.seen_prompts[-1]

    # Audit log must contain both turns
    history = read_audit_history(audit_path, limit=10)
    assert len(history) == 2
    assert history[0]["command"] == "Open Firefox"
    assert history[0]["actions"][0]["tool"] == "open_app"


@pytest.mark.asyncio
async def test_agent_confirmation_gate_and_circuit_breakers(tmp_path: Path) -> None:
    reg = ToolRegistry()
    closed_windows: list[str] = []

    async def fake_state() -> dict[str, Any]:
        return {"windows": []}

    async def fake_close(query: str = "active") -> dict[str, Any]:
        closed_windows.append(query)
        return {"closed": query}

    async def always_fail() -> dict[str, Any]:
        raise RuntimeError("boom")

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="close_window", description="close", parameters={"type": "object", "properties": {"query": {"type": "string"}}}, handler=fake_close, risk=ToolRisk.DESTRUCTIVE)
    reg.register(name="flaky", description="fail", parameters={"type": "object", "properties": {}}, handler=always_fail, risk=ToolRisk.ACTION)

    # 1. Rejection blocks destructive tool execution
    seen_reqs: list[ConfirmationRequest] = []

    async def reject_confirm(req: ConfirmationRequest) -> bool:
        seen_reqs.append(req)
        return False

    cfg = OmadiveConfig(safety=SafetyConfig(confirm_destructive=True, audit_log=False))
    provider_reject = ScriptedProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="1", name="close_window", arguments={"query": "firefox"})]),
            ProviderTurn(text="Cancelled closing Firefox."),
        ]
    )
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=provider_reject, on_confirm=reject_confirm)
    res_rej = await agent.run_text("Close Firefox")
    assert res_rej.ok
    assert len(seen_reqs) == 1 and seen_reqs[0].tool == "close_window"
    assert closed_windows == []
    assert res_rej.actions[0]["ok"] is False

    # 2. Approval allows destructive tool execution
    async def approve_confirm(_req: ConfirmationRequest) -> bool:
        return True

    provider_ok = ScriptedProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="2", name="close_window", arguments={"query": "firefox"})]),
            ProviderTurn(text="Closed Firefox."),
        ]
    )
    agent_ok = DesktopAgent(config=cfg, registry=reg, llm_provider=provider_ok, on_confirm=approve_confirm)
    res_ok = await agent_ok.run_text("Close Firefox")
    assert res_ok.ok
    assert closed_windows == ["firefox"]

    # 3. Consecutive error circuit breaker aborts runaway loops
    cfg_cb = OmadiveConfig(safety=SafetyConfig(max_consecutive_errors=2, audit_log=False))
    provider_fail = ScriptedProvider(
        [
            ProviderTurn(
                tool_calls=[
                    ToolCall(id="a", name="flaky", arguments={}),
                    ToolCall(id="b", name="flaky", arguments={}),
                    ToolCall(id="c", name="flaky", arguments={}),
                ]
            )
        ]
    )
    agent_cb = DesktopAgent(config=cfg_cb, registry=reg, llm_provider=provider_fail)
    res_cb = await agent_cb.run_text("Run flaky")
    assert not res_cb.ok
    assert "circuit breaker" in (res_cb.error or "").lower()
    assert len(res_cb.actions) == 2


@pytest.mark.asyncio
async def test_daemon_confirmation_ipc_and_provider_hotswap(tmp_path: Path) -> None:
    sock = tmp_path / "omadive-confirm.sock"
    cfg = OmadiveConfig(
        socket_path=sock,
        safety=SafetyConfig(confirm_destructive=True, osd_feedback=False, audit_log=False),
    )

    reg = ToolRegistry()
    closed: list[str] = []

    async def fake_state() -> dict[str, Any]:
        return {"windows": []}

    async def fake_close() -> dict[str, Any]:
        closed.append("closed")
        return {"closed": True}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="close_window", description="close", parameters={"type": "object", "properties": {}}, handler=fake_close, risk=ToolRisk.DESTRUCTIVE)

    provider = ScriptedProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="0", name="close_window", arguments={})]),
            ProviderTurn(text="Planned dry-run close."),
            ProviderTurn(tool_calls=[ToolCall(id="1", name="close_window", arguments={})]),
            ProviderTurn(text="Closed active window."),
        ]
    )
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=provider)
    daemon = OmadiveDaemon(cfg, registry=reg, agent=agent)
    await daemon.start()

    try:
        # Per-request dry_run via daemon IPC must NOT mutate the desktop or prompt for confirmation
        dry_res = await send_daemon_command(sock, {"cmd": "text", "text": "Close window", "dry_run": True})
        assert dry_res["ok"]
        assert dry_res["actions"][0]["dry_run"] is True
        assert closed == []

        # Trigger destructive text command in background -> daemon enters confirming state
        cmd_task = asyncio.create_task(send_daemon_command(sock, {"cmd": "text", "text": "Close window"}))
        for _ in range(30):
            st = await send_daemon_command(sock, {"cmd": "status"})
            if st["status"]["state"] == "confirming":
                break
            await asyncio.sleep(0.03)
        assert st["status"]["state"] == "confirming"
        assert st["status"]["pending_confirmation"]["tool"] == "close_window"

        # Approve via IPC (just like clicking the Omarchy BarWidget)
        conf = await send_daemon_command(sock, {"cmd": "confirm"})
        assert conf["ok"] and conf["approved"] is True

        res = await asyncio.wait_for(cmd_task, timeout=3.0)
        assert res["ok"] and res["reply"] == "Closed active window."
        assert closed == ["closed"]

        # Hot-swap provider to local Ollama without restarting daemon
        swapped = await send_daemon_command(
            sock,
            {"cmd": "set_provider", "provider": "ollama", "model": "qwen2.5:7b", "stt_provider": "whisper-cli"},
        )
        assert swapped["ok"]
        assert swapped["status"]["provider"] == "ollama"
        assert swapped["status"]["model"] == "qwen2.5:7b"
        assert swapped["status"]["stt_provider"] == "whisper-cli"
    finally:
        await daemon.close()


def test_doctor_runs_and_formats_json(tmp_path: Path) -> None:
    cfg = OmadiveConfig(
        socket_path=tmp_path / "missing.sock",
        provider=ProviderConfig(provider="ollama", model="qwen2.5:7b"),
    )
    checks = run_doctor(cfg)
    assert len(checks) >= 6
    report = format_doctor_report(checks)
    assert "Omadive Doctor" in report
    parsed = json.loads(doctor_to_json(checks))
    assert "checks" in parsed
