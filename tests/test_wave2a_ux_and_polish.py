"""Tests for Wave 2A: XDG .desktop app allowlist, OpenAI reasoning models, audit rotation, gaps state, TTS & popup."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audit import AuditLogger, read_audit_history
from omadive.config import FastPathConfig, OmadiveConfig, SafetyConfig
from omadive.daemon import OmadiveDaemon, send_daemon_command
from omadive.providers.base import LLMProvider, Message, ProviderTurn
from omadive.providers.openai_compat import OpenAICompatibleProvider, _is_openai_reasoning_model
from omadive.tools import ToolRegistry, hyprland as hl_mod, omarchy as omarchy_mod
from omadive.tools.desktop_apps import (
    invalidate_desktop_app_cache,
    lookup_desktop_app,
    parse_desktop_file,
)


# ---------------------------------------------------------------------------
# 1. XDG .desktop App Allowlist (#12)
# ---------------------------------------------------------------------------

def test_xdg_desktop_app_index_resolves_friendly_names_and_blocks_unsafe_exec(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    user_apps = tmp_path / "user" / "applications"
    sys_apps = tmp_path / "sys" / "applications"
    user_apps.mkdir(parents=True)
    sys_apps.mkdir(parents=True)

    # Normal multi-word GUI app with %U field code and localized German Name
    (sys_apps / "com.obsproject.Studio.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=OBS Studio\n"
        "Name[de]=OBS Aufnahmestudio\n"
        "StartupWMClass=com.obsproject.Studio\n"
        "Exec=env QT_QPA_PLATFORM=wayland obs --minimize-to-tray %U\n",
        encoding="utf-8",
    )

    # Terminal app wraps cleanly with xdg-terminal-exec
    (sys_apps / "btop.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=System Monitor\n"
        "Terminal=true\n"
        "Exec=btop\n",
        encoding="utf-8",
    )

    # Hidden / NoDisplay entries must be ignored
    (sys_apps / "hidden.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Secret Tool\n"
        "NoDisplay=true\n"
        "Exec=secrettool\n",
        encoding="utf-8",
    )

    # Blocked shell executable and shell injection must NEVER be indexed
    (sys_apps / "evil-shell.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Evil Shell\n"
        "Exec=bash -c 'rm -rf /'\n",
        encoding="utf-8",
    )
    (sys_apps / "evil-meta.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Evil Meta\n"
        "Exec=firefox; id\n",
        encoding="utf-8",
    )

    # User override beats system entry for same desktop ID
    (sys_apps / "myeditor.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=My Editor\nExec=gedit %F\n",
        encoding="utf-8",
    )
    (user_apps / "myeditor.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=My Editor\nExec=zed %F\n",
        encoding="utf-8",
    )

    blocked = hl_mod._BLOCKED_APP_EXECUTABLES
    dirs = (user_apps, sys_apps)

    assert lookup_desktop_app("OBS Studio", blocked_executables=blocked, search_dirs=dirs) == "obs --minimize-to-tray"
    assert lookup_desktop_app("OBS Aufnahmestudio", blocked_executables=blocked, search_dirs=dirs) == "obs --minimize-to-tray"
    assert lookup_desktop_app("System Monitor", blocked_executables=blocked, search_dirs=dirs) == "xdg-terminal-exec btop"
    assert lookup_desktop_app("My Editor", blocked_executables=blocked, search_dirs=dirs) == "zed"
    assert lookup_desktop_app("Secret Tool", blocked_executables=blocked, search_dirs=dirs) is None
    assert lookup_desktop_app("Evil Shell", blocked_executables=blocked, search_dirs=dirs) is None
    assert lookup_desktop_app("Evil Meta", blocked_executables=blocked, search_dirs=dirs) is None
    assert parse_desktop_file(sys_apps / "evil-shell.desktop", blocked_executables=blocked) is None

    # End-to-end via hyprland._resolve_app_command with XDG env vars
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "user"))
    monkeypatch.setenv("XDG_DATA_DIRS", str(tmp_path / "sys"))
    invalidate_desktop_app_cache()
    try:
        assert hl_mod._resolve_app_command("OBS Studio") == "obs --minimize-to-tray"
        assert hl_mod._resolve_app_command("My Editor") == "zed"
        with pytest.raises(ValueError, match="metacharacters"):
            hl_mod._resolve_app_command("OBS Studio; rm -rf /")
    finally:
        invalidate_desktop_app_cache()


# ---------------------------------------------------------------------------
# 2. OpenAI Reasoning Model Support (#12)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "model,expected",
    [
        ("o1", True),
        ("o1-mini", True),
        ("o3", True),
        ("o3-mini", True),
        ("o4-mini", True),
        ("openai/o3-mini", True),
        ("openai/o4-mini-high", True),
        ("gpt-4.1-mini", False),
        ("gpt-4o", False),
        ("qwen2.5:7b", False),
        ("ollama/llama3", False),
    ],
)
def test_openai_reasoning_model_detection(model: str, expected: bool) -> None:
    assert _is_openai_reasoning_model(model) is expected


@pytest.mark.asyncio
async def test_openai_compatible_omits_temperature_for_reasoning_models() -> None:
    sent_payloads: list[dict[str, Any]] = []

    async def fake_post(url: str, payload: dict[str, Any], *, headers: dict[str, str], timeout: float) -> dict[str, Any]:
        sent_payloads.append(payload)
        return {"choices": [{"message": {"content": "Done."}}]}

    reasoning = OpenAICompatibleProvider(
        name="openai",
        model="o4-mini",
        api_key="test-key",
        temperature=0.2,
        http_post=fake_post,
    )
    await reasoning.generate(system_prompt="sys", messages=[Message(role="user", text="hi")], tools=[])
    assert "temperature" not in sent_payloads[-1]

    standard = OpenAICompatibleProvider(
        name="openai",
        model="gpt-4.1-mini",
        api_key="test-key",
        temperature=0.2,
        http_post=fake_post,
    )
    await standard.generate(system_prompt="sys", messages=[Message(role="user", text="hi")], tools=[])
    assert sent_payloads[-1]["temperature"] == 0.2


# ---------------------------------------------------------------------------
# 3. Audit Log Rotation (#12)
# ---------------------------------------------------------------------------

def test_audit_logger_rotates_files_with_private_permissions(tmp_path: Path) -> None:
    log_path = tmp_path / "state" / "history.jsonl"
    logger = AuditLogger(log_path, enabled=True, max_bytes=350, backup_count=2)

    for idx in range(8):
        logger.record(
            source="text",
            provider="fast-path",
            model="workspace_number",
            command=f"switch to workspace {idx}",
            actions=[{"tool": "switch_workspace", "ok": True}],
            reply=f"Switched to workspace {idx}.",
            ok=True,
            duration_ms=2,
        )

    assert log_path.is_file()
    b1 = log_path.with_name("history.jsonl.1")
    b2 = log_path.with_name("history.jsonl.2")
    b3 = log_path.with_name("history.jsonl.3")
    assert b1.is_file()
    assert b2.is_file()
    assert not b3.exists()  # Strictly bounded by backup_count=2
    for f in (log_path, b1, b2):
        assert (f.stat().st_mode & 0o777) == 0o600
    assert len(read_audit_history(log_path, limit=10)) >= 1


# ---------------------------------------------------------------------------
# 4. toggle_window_gaps State Tracking (#12)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_toggle_window_gaps_reads_resulting_hyprctl_state(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_subproc(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        if cmd[:4] == ["omarchy", "hyprland", "window", "gaps"]:
            return (0, "toggled", "")
        if cmd[:3] == ["hyprctl", "-j", "getoption"]:
            return (0, '{"option":"general:gaps_out","custom":"0 0 0 0"}', "")
        return (1, "", "unknown")

    monkeypatch.setattr(omarchy_mod, "run_subprocess", fake_subproc)
    res = await omarchy_mod.toggle_window_gaps()
    assert res["toggled"] is True
    assert res["gaps_out"] == "0 0 0 0"
    assert res["gaps_enabled"] is False


# ---------------------------------------------------------------------------
# 5. Optional Local TTS (`omarchy voice say`) + Daemon IPC (#11)
# ---------------------------------------------------------------------------

class _StubLLM(LLMProvider):
    name = "stub"

    async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
        return ProviderTurn(text="Window maximized.")


@pytest.mark.asyncio
async def test_daemon_tts_speaks_replies_toggles_via_ipc_and_cancels_on_abort(tmp_path: Path) -> None:
    sock = tmp_path / "omadive-tts.sock"
    cfg = OmadiveConfig(
        socket_path=sock,
        safety=SafetyConfig(
            osd_feedback=False,
            speak_replies=False,
            tts_voice="woman",
            audit_log=False,
        ),
        fast_path=FastPathConfig(enabled=False),
    )
    reg = ToolRegistry()
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=_StubLLM())

    spoken: list[tuple[str, str | None]] = []
    daemon = OmadiveDaemon(
        cfg,
        registry=reg,
        agent=agent,
        tts_runner=lambda msg, voice: spoken.append((msg, voice)),
    )
    await daemon.start()
    try:
        # Initially off -> no TTS spoken
        res1 = await send_daemon_command(sock, {"cmd": "text", "text": "Maximize"})
        assert res1["ok"]
        assert spoken == []
        assert res1["status"]["speak_replies"] is False

        # Enable via IPC `set_tts`
        res_on = await send_daemon_command(sock, {"cmd": "set_tts", "enabled": True, "voice": "man"})
        assert res_on["ok"]
        assert res_on["status"]["speak_replies"] is True

        # Now replies are spoken with the configured voice
        res2 = await send_daemon_command(sock, {"cmd": "text", "text": "Maximize"})
        assert res2["ok"]
        assert spoken == [("Window maximized.", "man")]

        # Dry-run replies are NOT spoken
        spoken.clear()
        daemon._speak_reply("[dry-run] Would execute switch_workspace.")
        assert spoken == []

        # Verify `_cancel_tts()` terminates an active subprocess cleanly on abort
        proc = await asyncio.create_subprocess_exec(
            "sleep",
            "30",
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        daemon._tts_proc = proc
        await daemon.abort_current_action()
        await asyncio.wait_for(proc.wait(), timeout=3.0)
        assert proc.returncode is not None
    finally:
        await daemon.close()


# ---------------------------------------------------------------------------
# 6. Quickshell Bar Popup Card Smoke Check (#11)
# ---------------------------------------------------------------------------

def test_bar_widget_qml_contains_quick_settings_popup_controls() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    qml = (repo_root / "plugin" / "omadive" / "BarWidget.qml").read_text(encoding="utf-8")
    for required in (
        "PopupWindow",
        "Push-to-Talk",
        "Always-On VAD",
        "TTS On",
        "providerOptions",
        "recentHistory",
        "Approve",
        "Reject",
    ):
        assert required in qml, f"Missing expected popup control {required!r} in BarWidget.qml"
