"""Tests for Wave 2A: XDG .desktop app allowlist, OpenAI reasoning models, audit rotation, gaps state, TTS & popup."""

from __future__ import annotations

import asyncio
import os
import shlex
import time
from pathlib import Path
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audio.capture import AudioEvent
from omadive.audit import AuditLogger, read_audit_history
from omadive.config import AudioConfig, FastPathConfig, OmadiveConfig, SafetyConfig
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

    # Blocked shell executable, wrapper-invoked shell, and shell injection must NEVER be indexed
    (sys_apps / "evil-shell.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Evil Shell\n"
        "Exec=bash -c 'rm -rf /'\n",
        encoding="utf-8",
    )
    (sys_apps / "evil-wrapper.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Evil Wrapper\n"
        "Exec=nice bash\n",
        encoding="utf-8",
    )
    (sys_apps / "evil-meta.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Evil Meta\n"
        "Exec=firefox; id\n",
        encoding="utf-8",
    )

    # Standard Flatpak app with 5+ args must NOT truncate the app ID
    fake_flatpak = tmp_path / "bin" / "flatpak"
    fake_flatpak.parent.mkdir(parents=True)
    fake_flatpak.write_text("#!/bin/sh\n", encoding="utf-8")
    (sys_apps / "com.spotify.Client.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Spotify Flatpak\n"
        f"Exec={fake_flatpak} run --branch=stable --arch=x86_64 --command=spotify com.spotify.Client @@u %U @@\n",
        encoding="utf-8",
    )

    # Executable path and flag values containing spaces must stay properly shell-quoted
    spaced_dir = tmp_path / "My App"
    spaced_dir.mkdir(parents=True)
    spaced_bin = spaced_dir / "app"
    spaced_bin.write_text("#!/bin/sh\n", encoding="utf-8")
    (sys_apps / "spaced.desktop").write_text(
        "[Desktop Entry]\n"
        "Type=Application\n"
        "Name=Spaced App\n"
        f'Exec="{spaced_bin}" --class "My Window" --app=https://x.com/?a=b %U\n',
        encoding="utf-8",
    )

    # Exact Name takes precedence over another app's GenericName
    (sys_apps / "aaa-generic.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Alpha Browser\nGenericName=Zeta App\nExec=alpha\n",
        encoding="utf-8",
    )
    (sys_apps / "zzz-exact.desktop").write_text(
        "[Desktop Entry]\nType=Application\nName=Zeta App\nExec=zeta\n",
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
    assert lookup_desktop_app("Evil Wrapper", blocked_executables=blocked, search_dirs=dirs) is None
    assert lookup_desktop_app("Evil Meta", blocked_executables=blocked, search_dirs=dirs) is None
    assert parse_desktop_file(sys_apps / "evil-shell.desktop", blocked_executables=blocked) is None

    # Flatpak keeps all 5 args including app ID (never truncated)
    fp_cmd = lookup_desktop_app("Spotify Flatpak", blocked_executables=blocked, search_dirs=dirs)
    assert fp_cmd is not None
    assert shlex.split(fp_cmd) == [
        str(fake_flatpak),
        "run",
        "--branch=stable",
        "--arch=x86_64",
        "--command=spotify",
        "com.spotify.Client",
    ]

    # Paths & args with spaces and query URLs stay intact and shell-quoted via shlex.join
    sp_cmd = lookup_desktop_app("Spaced App", blocked_executables=blocked, search_dirs=dirs)
    assert sp_cmd is not None
    assert shlex.split(sp_cmd) == [str(spaced_bin), "--class", "My Window", "--app=https://x.com/?a=b"]

    # Exact Name wins over alphabetically earlier GenericName
    assert lookup_desktop_app("Zeta App", blocked_executables=blocked, search_dirs=dirs) == "zeta"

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
        ("gpt-5", True),
        ("gpt-5-mini", True),
        ("openai/gpt-5", True),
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
    logger = AuditLogger(log_path, enabled=True, max_bytes=800, backup_count=2)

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
    # Reading past the live file spans rotated backups (.1, .2) seamlessly in chronological order
    recent = read_audit_history(log_path, limit=5)
    assert len(recent) == 5
    assert [e["command"] for e in recent] == [f"switch to workspace {i}" for i in range(3, 8)]


# ---------------------------------------------------------------------------
# 4. toggle_window_gaps State Tracking (#12)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_toggle_window_gaps_reads_resulting_hyprctl_state(monkeypatch: pytest.MonkeyPatch) -> None:
    responses = [
        '{"option": "general:gaps_out", "css": "0 0 0 0", "set": true}',
        '{"option": "general:gaps_out", "css": "10 10 10 10", "set": true}',
    ]

    async def fake_subproc(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        if cmd[:4] == ["omarchy", "hyprland", "window", "gaps"]:
            return (0, "toggled", "")
        if cmd[:3] == ["hyprctl", "-j", "getoption"]:
            return (0, responses.pop(0), "")
        return (1, "", "unknown")

    monkeypatch.setattr(omarchy_mod, "run_subprocess", fake_subproc)
    res_off = await omarchy_mod.toggle_window_gaps()
    assert res_off["toggled"] is True
    assert res_off["gaps_out"] == "0 0 0 0"
    assert res_off["gaps_enabled"] is False

    res_on = await omarchy_mod.toggle_window_gaps()
    assert res_on["gaps_out"] == "10 10 10 10"
    assert res_on["gaps_enabled"] is True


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

        # Invalid IPC types for `set_tts` are rejected cleanly
        bad_bool = await send_daemon_command(sock, {"cmd": "set_tts", "enabled": "false"})
        assert bad_bool["ok"] is False
        bad_voice = await send_daemon_command(sock, {"cmd": "set_tts", "voice": 123})
        assert bad_voice["ok"] is False

        # Enable via IPC `set_tts`
        res_on = await send_daemon_command(sock, {"cmd": "set_tts", "enabled": True, "voice": "man"})
        assert res_on["ok"]
        assert res_on["status"]["speak_replies"] is True

        # Now replies are spoken with the configured voice
        res2 = await send_daemon_command(sock, {"cmd": "text", "text": "Maximize"})
        assert res2["ok"]
        assert spoken == [("Window maximized.", "man")]

        # LLM-path replies under --dry-run or --show MUST NOT be spoken even without `[dry-run]` prefix
        spoken.clear()
        res_dry = await send_daemon_command(sock, {"cmd": "text", "text": "Maximize", "dry_run": True})
        assert res_dry["ok"] and res_dry["reply"] == "Window maximized."
        assert spoken == []

        res_prev = await send_daemon_command(sock, {"cmd": "text", "text": "Maximize", "preview_only": True})
        assert res_prev["ok"] and res_prev["reply"] == "Window maximized."
        assert spoken == []
    finally:
        await daemon.close()


@pytest.mark.asyncio
async def test_daemon_tts_real_subprocess_group_kill_and_vad_echo_suppression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Real subprocess test: wrapper script spawns a child `sleep 30` (mirrors `omarchy` -> `omarchy-voice` -> python)
    child_pid_file = tmp_path / "child.pid"
    fake_omarchy = tmp_path / "omarchy"
    fake_omarchy.write_text(
        "#!/bin/sh\n"
        "sleep 30 &\n"
        f"echo $! > {shlex.quote(str(child_pid_file))}\n"
        "wait\n",
        encoding="utf-8",
    )
    os.chmod(fake_omarchy, 0o755)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ.get('PATH', '')}")

    cfg = OmadiveConfig(
        socket_path=tmp_path / "omadive-pg.sock",
        safety=SafetyConfig(osd_feedback=False, speak_replies=True, audit_log=False),
        fast_path=FastPathConfig(enabled=False),
    )
    reg = ToolRegistry()
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=_StubLLM())
    daemon = OmadiveDaemon(cfg, registry=reg, agent=agent)

    daemon._speak_reply("Speaking through wrapper")
    for _ in range(40):
        if child_pid_file.is_file() and child_pid_file.read_text(encoding="utf-8").strip():
            break
        await asyncio.sleep(0.05)
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())

    # Abort must kill the ENTIRE process group, including the spawned child process
    await daemon.abort_current_action()
    child_gone = False
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
            # In sandbox/containers where PID 1 doesn't reap orphans immediately, a dead child may briefly be 'Z'
            stat_path = Path(f"/proc/{child_pid}/stat")
            if stat_path.is_file() and " Z " in stat_path.read_text(encoding="utf-8", errors="replace"):
                child_gone = True
                break
        except (ProcessLookupError, FileNotFoundError):
            child_gone = True
            break
        await asyncio.sleep(0.05)
    assert child_gone, f"Spawned child process {child_pid} survived TTS abort!"

    # 2. Always-on VAD suppresses utterances emitted while TTS is playing or within echo tail
    calls = 0

    class _CountingLLM(LLMProvider):
        name = "counting"
        supports_native_audio = True

        async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
            nonlocal calls
            calls += 1
            return ProviderTurn(text="OK")

    async def fake_stream(_cfg: AudioConfig):
        yield AudioEvent(kind="speech_start")
        yield AudioEvent(kind="utterance", wav_bytes=b"RIFF....", duration_ms=500)
        await asyncio.sleep(0.05)

    vad_cfg = OmadiveConfig(
        socket_path=tmp_path / "omadive-vad.sock",
        audio=AudioConfig(activation_mode="vad"),
        safety=SafetyConfig(osd_feedback=False, speak_replies=True, audit_log=False),
        fast_path=FastPathConfig(enabled=False),
    )
    vad_agent = DesktopAgent(config=vad_cfg, registry=reg, llm_provider=_CountingLLM())
    vad_daemon = OmadiveDaemon(vad_cfg, registry=reg, agent=vad_agent, audio_stream_factory=fake_stream)
    vad_daemon._tts_muted_until = time.monotonic() + 5.0
    await vad_daemon.start_listening()
    await asyncio.sleep(0.15)
    await vad_daemon.stop_listening()
    assert calls == 0


# ---------------------------------------------------------------------------
# 6. Quickshell Bar Popup Card Smoke Check (#11)
# ---------------------------------------------------------------------------

def test_bar_widget_qml_uses_real_omarchy_colors_and_popup_controls() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    qml = (repo_root / "plugin" / "omadive" / "BarWidget.qml").read_text(encoding="utf-8")
    assert "Commons.Theme" not in qml, "Commons.Theme does not exist in Omarchy shell; use Commons.Color"
    for required in (
        "Commons.Color.popups.background",
        "Commons.Color.popups.border",
        "Commons.Color.popups.text",
        "Commons.Color.accent",
        "PopupWindow",
        "popupBackdrop",
        "abortProcess",
        "popupError",
        '"PTT"',
        '"VAD"',
        '"Live"',
        "TTS On",
        "providerOptions",
        "recentHistory",
        "Approve",
        "Reject",
        "osdToastWindow",
        "osd_toast",
        "Text.WordWrap",
        "countdownRing",
        "osdConfirmCardMask",
        "cancelBtn",
        "approveBtn",
    ):
        assert required in qml, f"Missing expected popup control {required!r} in BarWidget.qml"


@pytest.mark.asyncio
async def test_daemon_emits_structured_multiline_osd_toast_and_auto_clears(tmp_path: Path) -> None:
    cfg = OmadiveConfig(
        socket_path=tmp_path / "osd.sock",
        safety=SafetyConfig(osd_feedback=True, audit_log=False),
    )
    daemon = OmadiveDaemon(cfg)
    sub_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
    daemon._subscribers.add(sub_q)

    long_msg = (
        "Opened Chromium on workspace 2, switched the theme to Tokyo Night, "
        "and turned on nightlight across all displays."
    )
    daemon._notify_osd(long_msg, duration_ms=600)

    snap = sub_q.get_nowait()
    toast = snap["osd_toast"]
    assert toast is not None
    assert toast["message"] == long_msg
    assert toast["kind"] == "info"
    assert toast["icon"] == "󰍬"
    assert toast["duration_ms"] == 600

    # Confirmation warning maps freedesktop icon name to Nerd Font glyph and carries countdown metadata
    daemon._notify_osd(
        "Close active window",
        icon="dialog-warning",
        kind="confirm",
        subtitle="",
        duration_ms=600,
        expires_at=1234567890.5,
        confirmation_id="confirm-42",
    )
    snap2 = sub_q.get_nowait()
    toast2 = snap2["osd_toast"]
    assert toast2 is not None
    assert toast2["kind"] == "confirm"
    assert toast2["icon"] == "󰀦"
    assert toast2["expires_at"] == 1234567890.5
    assert toast2["confirmation_id"] == "confirm-42"

    # Wait for auto-clear task to dismiss the toast cleanly
    await asyncio.sleep(0.75)
    assert daemon.snapshot()["osd_toast"] is None
    await daemon.close()
