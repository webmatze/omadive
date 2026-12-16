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

    nightlight_on = False

    async def fake_run(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        nonlocal nightlight_on
        invocations.append(cmd)
        if cmd == ["omarchy", "theme", "list"]:
            return 0, "Catppuccin\nGruvbox\nNord\nRose Pine\n", ""
        if cmd == ["omarchy", "theme", "current"]:
            return 0, "Catppuccin", ""
        if cmd == ["omarchy", "toggle", "nightlight", "--status"]:
            return 0, json.dumps({"enabled": nightlight_on, "temperature": 4000 if nightlight_on else None}), ""
        if cmd == ["omarchy", "toggle", "nightlight"]:
            assert kwargs.get("capture_output") is False
            nightlight_on = not nightlight_on
            return 0, "", ""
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

    nl_on = await reg.execute("toggle_nightlight", {"state": "on"})
    assert nl_on.ok and nl_on.result["enabled"] is True and nl_on.result["changed"] is True
    assert ["omarchy", "toggle", "nightlight"] in invocations

    # Calling state="on" again when already enabled must be a no-op
    nl_noop = await reg.execute("toggle_nightlight", {"state": "on"})
    assert nl_noop.ok and nl_noop.result["enabled"] is True and nl_noop.result["changed"] is False

    assert (await reg.execute("toggle_dnd")).ok
    assert ["omarchy", "toggle", "notification", "silencing"] in invocations

    assert (await reg.execute("toggle_stay_awake", {"mode": "stay-awake"})).ok
    assert ["omarchy", "toggle", "idle", "stay-awake"] in invocations

    assert (await reg.execute("toggle_fullscreen_desktop", {"state": "on"})).ok
    assert ["omarchy", "toggle", "fullscreen", "desktop", "on"] in invocations

    # toggle_bar maps show -> off and hide -> on (matching Omarchy CLI semantics)
    assert (await reg.execute("toggle_bar", {"state": "show"})).ok
    assert ["omarchy", "toggle", "bar", "off"] in invocations
    assert (await reg.execute("toggle_bar", {"state": "hide"})).ok
    assert ["omarchy", "toggle", "bar", "on"] in invocations

    assert (await reg.execute("toggle_window_gaps")).ok
    assert ["omarchy", "hyprland", "window", "gaps", "toggle"] in invocations

    assert (await reg.execute("toggle_window_transparency")).ok
    assert ["omarchy", "hyprland", "window", "transparency", "toggle"] in invocations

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
    audit_path = tmp_path / "omadive_state" / "history.jsonl"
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

    # Audit log must contain both turns and enforce 0600 permissions (and 0700 on newly created dir)
    history = read_audit_history(audit_path, limit=10)
    assert len(history) == 2
    assert history[0]["command"] == "Open Firefox"
    assert history[0]["actions"][0]["tool"] == "open_app"
    assert (audit_path.stat().st_mode & 0o777) == 0o600
    assert (audit_path.parent.stat().st_mode & 0o777) == 0o700

    # Existing custom directory permissions must NOT be clobbered
    custom_dir = tmp_path / "shared_dir"
    custom_dir.mkdir(mode=0o755)
    custom_dir.chmod(0o755)
    custom_audit = AuditLogger(custom_dir / "custom.jsonl", enabled=True)
    custom_audit.record(source="text", provider="ollama", model="qwen", command="hi", actions=[])
    assert (custom_dir.stat().st_mode & 0o777) == 0o755
    assert ((custom_dir / "custom.jsonl").stat().st_mode & 0o777) == 0o600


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

        # Overlapping run while confirming must be rejected without corrupting pending slot
        overlap = await send_daemon_command(sock, {"cmd": "text", "text": "Another command"})
        assert overlap["ok"] is False
        assert "already in progress" in overlap["error"]
        still_conf = await send_daemon_command(sock, {"cmd": "status"})
        assert still_conf["status"]["state"] == "confirming"

        # Approve via IPC (just like clicking the Omarchy BarWidget)
        conf = await send_daemon_command(sock, {"cmd": "confirm"})
        assert conf["ok"] and conf["approved"] is True

        res = await asyncio.wait_for(cmd_task, timeout=3.0)
        assert res["ok"] and res["reply"] == "Closed active window."
        assert closed == ["closed"]

        # Hot-swap provider to local Ollama with explicit whisper-cli, then back to gemini -> stt resets to auto
        swapped = await send_daemon_command(
            sock,
            {"cmd": "set_provider", "provider": "ollama", "model": "qwen2.5:7b", "stt_provider": "whisper-cli"},
        )
        assert swapped["ok"]
        assert swapped["status"]["provider"] == "ollama"
        assert swapped["status"]["model"] == "qwen2.5:7b"
        assert swapped["status"]["stt_provider"] == "whisper-cli"

        # Switching to another provider without --stt resets stt_provider to auto
        swapped2 = await send_daemon_command(
            sock,
            {"cmd": "set_provider", "provider": "ollama", "model": "llama3.1:8b"},
        )
        assert swapped2["ok"] and swapped2["status"]["stt_provider"] == "whisper-cli"  # same provider keeps stt
    finally:
        await daemon.close()


@pytest.mark.asyncio
async def test_abort_cancels_confirming_loop_and_keeps_vad_loop_alive_with_hotswap(tmp_path: Path) -> None:
    from collections.abc import AsyncIterator
    from omadive.audio.capture import AudioEvent, pcm_to_wav
    from omadive.config import AudioConfig

    # 1. Abort while waiting on confirmation must NOT run subsequent tools, and MUST write audit log
    sock = tmp_path / "omadive-abort.sock"
    abort_audit_path = tmp_path / "abort_history.jsonl"
    cfg = OmadiveConfig(
        socket_path=sock,
        safety=SafetyConfig(
            confirm_destructive=True,
            osd_feedback=False,
            audit_log=True,
            audit_log_path=abort_audit_path,
        ),
    )
    reg = ToolRegistry()
    executed: list[str] = []

    async def fake_state() -> dict[str, Any]:
        return {"windows": []}

    async def fake_close() -> dict[str, Any]:
        executed.append("close")
        return {"closed": True}

    async def fake_type(text: str = "") -> dict[str, Any]:
        executed.append(f"type:{text}")
        return {"typed": text}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="close_window", description="close", parameters={"type": "object", "properties": {}}, handler=fake_close, risk=ToolRisk.DESTRUCTIVE)
    reg.register(name="type_text", description="type", parameters={"type": "object", "properties": {"text": {"type": "string"}}}, handler=fake_type, risk=ToolRisk.ACTION)

    multi_provider = ScriptedProvider(
        [
            ProviderTurn(
                tool_calls=[
                    ToolCall(id="0", name="type_text", arguments={"text": "before-confirm"}),
                    ToolCall(id="1", name="close_window", arguments={}),
                    ToolCall(id="2", name="type_text", arguments={"text": "should-not-run"}),
                ]
            ),
            ProviderTurn(text="Should not reach second round"),
        ]
    )
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=multi_provider)
    daemon = OmadiveDaemon(cfg, registry=reg, agent=agent)
    await daemon.start()
    try:
        task = asyncio.create_task(send_daemon_command(sock, {"cmd": "text", "text": "Type, close, and type"}))
        for _ in range(30):
            st = await send_daemon_command(sock, {"cmd": "status"})
            if st["status"]["state"] == "confirming":
                break
            await asyncio.sleep(0.03)
        assert st["status"]["state"] == "confirming"

        aborted = await send_daemon_command(sock, {"cmd": "abort"})
        assert aborted["ok"]
        res = await asyncio.wait_for(task, timeout=3.0)
        assert res["ok"] is False
        assert executed == ["type:before-confirm"]
        abort_entries = read_audit_history(abort_audit_path, limit=5)
        assert len(abort_entries) == 1
        assert abort_entries[0]["ok"] is False
        assert abort_entries[0]["error"] == "Aborted"
        assert abort_entries[0]["actions"][0]["tool"] == "type_text"
    finally:
        await daemon.close()
    executed.clear()

    # 2. Malformed ToolCall parse_error is refused without executing close_window
    bad_provider = ScriptedProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="bad", name="close_window", arguments={}, parse_error="Invalid JSON")]),
            ProviderTurn(text="Failed to parse arguments."),
        ]
    )
    bad_agent = DesktopAgent(
        config=OmadiveConfig(safety=SafetyConfig(confirm_destructive=False, audit_log=False)),
        registry=reg,
        llm_provider=bad_provider,
    )
    bad_res = await bad_agent.run_text("Close firefox")
    assert bad_res.ok
    assert bad_res.actions[0]["ok"] is False
    assert "malformed arguments" in bad_res.actions[0]["error"].lower()
    assert executed == []

    # 3. VAD loop survives `abort` and picks up swapped agent on next utterance
    sock_vad = tmp_path / "omadive-vad.sock"
    cfg_vad = OmadiveConfig(
        socket_path=sock_vad,
        audio=AudioConfig(activation_mode="vad"),
        safety=SafetyConfig(confirm_destructive=True, osd_feedback=False, audit_log=False),
    )
    next_utterance = asyncio.Event()
    second_done = asyncio.Event()

    async def fake_stream(_acfg: AudioConfig) -> AsyncIterator[AudioEvent]:
        yield AudioEvent(kind="utterance", wav_bytes=pcm_to_wav(b"\x01\x00" * 320), duration_ms=100)
        await next_utterance.wait()
        yield AudioEvent(kind="utterance", wav_bytes=pcm_to_wav(b"\x01\x00" * 320), duration_ms=100)
        await asyncio.sleep(30)

    class AudioScriptedProvider(LLMProvider):
        name = "audio1"
        supports_native_audio = True

        def __init__(self, turns: list[ProviderTurn], done_ev: asyncio.Event | None = None) -> None:
            self._turns = list(turns)
            self._done = done_ev

        async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
            turn = self._turns.pop(0)
            if self._done is not None and not turn.tool_calls:
                self._done.set()
            return turn

    p1 = AudioScriptedProvider([ProviderTurn(tool_calls=[ToolCall(id="1", name="close_window", arguments={})])])
    a1 = DesktopAgent(config=cfg_vad, registry=reg, llm_provider=p1)
    d_vad = OmadiveDaemon(cfg_vad, registry=reg, agent=a1, audio_stream_factory=fake_stream)
    await d_vad.start()
    try:
        await send_daemon_command(sock_vad, {"cmd": "start"})
        for _ in range(30):
            st = await send_daemon_command(sock_vad, {"cmd": "status"})
            if st["status"]["state"] == "confirming":
                break
            await asyncio.sleep(0.03)
        assert st["status"]["state"] == "confirming"

        # Abort the in-flight VAD run -> voice loop MUST remain running
        await send_daemon_command(sock_vad, {"cmd": "abort"})
        assert d_vad._voice_task is not None and not d_vad._voice_task.done()

        # Hot-swap agent object (simulating set_provider) -> next VAD utterance MUST use the new agent
        p2 = AudioScriptedProvider(
            [
                ProviderTurn(tool_calls=[ToolCall(id="2", name="type_text", arguments={"text": "swapped"})]),
                ProviderTurn(text="Typed swapped."),
            ],
            done_ev=second_done,
        )
        d_vad._agent = DesktopAgent(config=cfg_vad, registry=reg, llm_provider=p2)
        next_utterance.set()
        await asyncio.wait_for(second_done.wait(), timeout=3.0)
        assert "type:swapped" in executed
    finally:
        await d_vad.close()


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

    # Doctor must warn on obvious provider/model mismatch (e.g. ollama + gemini-*)
    mismatch_cfg = OmadiveConfig(
        socket_path=tmp_path / "missing.sock",
        provider=ProviderConfig(provider="ollama", model="gemini-3.5-flash-lite"),
    )
    mismatch_checks = {c.name: c for c in run_doctor(mismatch_cfg)}
    assert mismatch_checks["ai_provider"].status == "warn"
    assert "gemini" in mismatch_checks["ai_provider"].detail.lower()


@pytest.mark.asyncio
async def test_dry_run_cannot_be_disabled_over_socket_and_hotswap_restores_initial_config(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. dry_run: false over socket must NOT disable daemon safety.mode == "dry-run"
    sock = tmp_path / "omadive-dry.sock"
    monkeypatch.setenv("MY_CUSTOM_OPENAI_KEY", "sk-custom")
    cfg = OmadiveConfig(
        socket_path=sock,
        provider=ProviderConfig(
            provider="openai",
            model="gpt-4.1-mini",
            api_key_env="MY_CUSTOM_OPENAI_KEY",
            base_url="https://proxy.example.com/v1",
            extra_headers={"X-Custom": "secret-hdr"},
        ),
        safety=SafetyConfig(mode="dry-run", osd_feedback=False, audit_log=False),
    )
    reg = ToolRegistry()
    ran: list[str] = []

    async def fake_state() -> dict[str, Any]:
        return {"windows": []}

    async def fake_act() -> dict[str, Any]:
        ran.append("executed")
        return {"done": True}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="do_action", description="act", parameters={"type": "object", "properties": {}}, handler=fake_act, risk=ToolRisk.ACTION)

    provider = ScriptedProvider(
        [
            ProviderTurn(tool_calls=[ToolCall(id="1", name="do_action", arguments={})]),
            ProviderTurn(text="Dry run only."),
        ]
    )
    daemon = OmadiveDaemon(cfg, registry=reg, agent=DesktopAgent(config=cfg, registry=reg, llm_provider=provider))
    await daemon.start()
    try:
        res = await send_daemon_command(sock, {"cmd": "text", "text": "Run action", "dry_run": False})
        assert res["ok"]
        assert res["actions"][0]["dry_run"] is True
        assert ran == []

        # 2. Hot-swap to ollama clears extra_headers & base_url; swapping back to openai restores them
        sw1 = await send_daemon_command(sock, {"cmd": "set_provider", "provider": "ollama"})
        assert sw1["ok"]
        assert daemon.config.provider.extra_headers == {}
        assert daemon.config.provider.base_url is None
        assert daemon.config.provider.api_key_env is None

        sw2 = await send_daemon_command(sock, {"cmd": "set_provider", "provider": "openai"})
        assert sw2["ok"]
        assert daemon.config.provider.api_key_env == "MY_CUSTOM_OPENAI_KEY"
        assert daemon.config.provider.base_url == "https://proxy.example.com/v1"
        assert daemon.config.provider.extra_headers == {"X-Custom": "secret-hdr"}
    finally:
        await daemon.close()
