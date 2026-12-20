"""Tests for ToolRegistry, Hyprland tools, input tools, and system tools."""

from __future__ import annotations

import json
from typing import Any

import pytest

from omadive.tools import ToolRegistry, ToolRisk, create_default_registry
from omadive.tools import hyprland as hypr_mod
from omadive.tools import input as input_mod
from omadive.tools import system as system_mod


@pytest.mark.asyncio
async def test_registry_dry_run_and_destructive_policy() -> None:
    reg = ToolRegistry()
    called: list[str] = []

    async def read_tool() -> dict[str, Any]:
        called.append("read")
        return {"ok": True}

    async def action_tool(x: int = 1) -> dict[str, Any]:
        called.append("action")
        return {"x": x}

    async def destructive_tool() -> dict[str, Any]:
        called.append("destructive")
        return {"deleted": True}

    reg.register(name="r", description="read", parameters={"type": "object", "properties": {}}, handler=read_tool, risk=ToolRisk.READ)
    reg.register(name="a", description="act", parameters={"type": "object", "properties": {}}, handler=action_tool, risk=ToolRisk.ACTION)
    reg.register(name="d", description="del", parameters={"type": "object", "properties": {}}, handler=destructive_tool, risk=ToolRisk.DESTRUCTIVE)

    # Dry-run executes READ but skips ACTION
    res_r = await reg.execute("r", dry_run=True)
    res_a = await reg.execute("a", {"x": 42}, dry_run=True)
    assert res_r.ok and not res_r.dry_run
    assert res_a.ok and res_a.dry_run
    assert called == ["read"]

    # Destructive blocked when allow_destructive=False
    res_d = await reg.execute("d", allow_destructive=False)
    assert not res_d.ok
    assert "blocked" in (res_d.error or "")

    # Unknown tool returns clean error
    res_unknown = await reg.execute("does_not_exist")
    assert not res_unknown.ok


@pytest.mark.asyncio
async def test_hyprland_tools_with_mocked_hyprctl(monkeypatch: pytest.MonkeyPatch) -> None:
    invocations: list[list[str]] = []

    sample_clients = [
        {
            "address": "0x111",
            "class": "Alacritty",
            "title": "zsh",
            "workspace": {"id": 1, "name": "1"},
            "floating": False,
            "fullscreen": 0,
            "pinned": False,
            "at": [10, 40],
            "size": [900, 1000],
            "monitor": 0,
        },
        {
            "address": "0x222",
            "class": "firefox",
            "title": "GitHub - omadive",
            "workspace": {"id": 2, "name": "2"},
            "floating": False,
            "fullscreen": 0,
            "pinned": False,
            "at": [10, 40],
            "size": [1900, 1000],
            "monitor": 0,
        },
    ]

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        invocations.append(cmd)
        if cmd[:2] == ["hyprctl", "-j"]:
            sub = cmd[2]
            if sub == "clients":
                return 0, json.dumps(sample_clients), ""
            if sub == "activewindow":
                return 0, json.dumps(sample_clients[0]), ""
            if sub == "workspaces":
                return 0, json.dumps([{"id": 1, "name": "1", "monitor": "DP-1", "windows": 1}]), ""
            if sub == "activeworkspace":
                return 0, json.dumps({"id": 1, "name": "1"}), ""
            if sub == "monitors":
                return 0, json.dumps([{"id": 0, "name": "DP-1", "width": 1920, "height": 1080, "focused": True, "activeWorkspace": {"id": 1}}]), ""
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    reg = create_default_registry()

    state = await reg.execute("get_desktop_state")
    assert state.ok
    assert state.result["active_workspace"]["id"] == 1
    assert len(state.result["windows"]) == 2

    res_move = await reg.execute("move_window_to_workspace", {"workspace": "3", "query": "firefox", "follow": False})
    assert res_move.ok
    assert [
        "hyprctl",
        "dispatch",
        'hl.dsp.window.move({ workspace = "3", follow = false, window = "address:0x222" })',
    ] in invocations

    res_resize = await reg.execute("resize_window", {"preset": "wider", "step": 150})
    assert res_resize.ok
    assert [
        "hyprctl",
        "dispatch",
        "hl.dsp.window.resize({ x = 150, y = 0, relative = true })",
    ] in invocations

    res_ws = await reg.execute("switch_workspace", {"target": "next"})
    assert res_ws.ok
    assert ["hyprctl", "dispatch", 'hl.dsp.focus({ workspace = "e+1" })'] in invocations

    res_focus = await reg.execute("focus_window", {"query": "github"})
    assert res_focus.ok
    assert ["hyprctl", "dispatch", 'hl.dsp.focus({ window = "address:0x222" })'] in invocations

    res_close = await reg.execute("close_window", {"query": "alacritty"})
    assert res_close.ok
    assert ["hyprctl", "dispatch", 'hl.dsp.window.close({ window = "address:0x111" })'] in invocations

    res_open = await reg.execute("open_app", {"app": "alacritty", "workspace": 2})
    assert res_open.ok
    assert ["hyprctl", "dispatch", 'hl.dsp.focus({ workspace = "2" })'] in invocations
    assert ["hyprctl", "dispatch", 'hl.dsp.exec_cmd("alacritty", { workspace = "2" })'] in invocations

    # Security: open_app must refuse shell commands, metacharacters, omadive, and hyprctl
    for unsafe_cmd in [
        "sh -c 'sleep 2; omadive confirm'",
        "hyprctl dispatch killactive",
        "omadive confirm",
        "firefox; rm -rf /",
        "/usr/bin/bash",
        "poweroff",
        "reboot",
    ]:
        bad_open = await reg.execute("open_app", {"app": unsafe_cmd})
        assert not bad_open.ok, f"Expected open_app({unsafe_cmd!r}) to be rejected"


@pytest.mark.asyncio
async def test_open_app_silent_relocates_single_instance_browser(monkeypatch: pytest.MonkeyPatch) -> None:
    invocations: list[list[str]] = []
    client_queries = 0

    existing = [{"address": "0x111", "class": "chromium", "title": "Tab 1", "workspace": {"id": 1, "name": "1"}}]
    spawned = existing + [
        {"address": "0x333", "class": "chromium", "title": "New Tab", "workspace": {"id": 1, "name": "1"}}
    ]

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        nonlocal client_queries
        invocations.append(cmd)
        if cmd == ["hyprctl", "-j", "clients"]:
            client_queries += 1
            return 0, json.dumps(existing if client_queries == 1 else spawned), ""
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    reg = create_default_registry()
    res = await reg.execute("open_app", {"app": "chromium", "workspace": 3, "follow": False})
    assert res.ok
    assert res.result["relocated_window"] == "0x333"
    assert [
        "hyprctl",
        "dispatch",
        'hl.dsp.window.move({ workspace = "3", follow = false, window = "address:0x333" })',
    ] in invocations


@pytest.mark.asyncio
async def test_input_and_system_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    invocations: list[tuple[list[str], bytes | None]] = []

    async def fake_run(cmd: list[str], *, input_bytes: bytes | None = None, **_kwargs: Any) -> tuple[int, str, str]:
        invocations.append((cmd, input_bytes))
        if cmd[:2] == ["wpctl", "get-volume"]:
            return 0, "Volume: 0.60", ""
        return 0, "", ""

    monkeypatch.setattr(input_mod, "run_subprocess", fake_run)
    monkeypatch.setattr(system_mod, "run_subprocess", fake_run)

    reg = create_default_registry()

    res_keys = await reg.execute("press_keys", {"shortcut": "ctrl+shift+t"})
    assert res_keys.ok
    assert invocations[0][0] == ["wtype", "-M", "ctrl", "-M", "shift", "-k", "t", "-m", "shift", "-m", "ctrl"]

    res_type = await reg.execute("type_text", {"text": "Hello world", "press_enter": True})
    assert res_type.ok
    assert invocations[1] == (["wtype", "-"], b"Hello world")
    assert "Hello world" not in invocations[1][0]
    assert invocations[2] == (["wtype", "-k", "Return"], None)

    res_type_delay = await reg.execute("type_text", {"text": "private-note", "delay_ms": 15})
    assert res_type_delay.ok
    assert invocations[3] == (["wtype", "-d", "15", "-"], b"private-note")
    assert "private-note" not in invocations[3][0]

    res_clip = await reg.execute("set_clipboard", {"text": "copied"})
    assert res_clip.ok
    assert invocations[4] == (["wl-copy"], b"copied")

    res_vol = await reg.execute("set_volume", {"delta": -10})
    assert res_vol.ok
    assert ["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", "10%-"] == invocations[5][0]

    res_bad_url = await reg.execute("open_url", {"url": "javascript:alert(1)"})
    assert not res_bad_url.ok
