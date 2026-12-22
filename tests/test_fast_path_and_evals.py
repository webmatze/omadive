"""Tests for local <30ms FastPathRouter, custom voice macros, `omadive setup`, and deterministic offline evaluation suite."""

from __future__ import annotations

import json
import logging
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest

from omadive import __version__
from omadive.agent import DesktopAgent
from omadive.audit import read_audit_history
from omadive.cli import main as cli_main
from omadive.config import (
    FastPathAction,
    FastPathConfig,
    FastPathMacro,
    OmadiveConfig,
    SafetyConfig,
)
from omadive.fast_path import FastPathRouter
from omadive.providers.anthropic import tool_specs_to_anthropic_tools
from omadive.providers.base import LLMProvider, Message, ProviderTurn
from omadive.providers.gemini import tool_specs_to_gemini_tools
from omadive.providers.openai_compat import tool_specs_to_openai_tools
from omadive.tools import ToolRegistry, ToolRisk, create_default_registry


# ---------------------------------------------------------------------------
# Fast-Path Router & Custom Macros (#5)
# ---------------------------------------------------------------------------

FAST_PATH_POSITIVE_CASES: list[tuple[str, str, dict[str, Any]]] = [
    ("workspace 2", "switch_workspace", {"target": "2"}),
    ("Switch to workspace 4.", "switch_workspace", {"target": "4"}),
    ("Wechsle auf Workspace 3!", "switch_workspace", {"target": "3"}),
    ("next workspace", "switch_workspace", {"target": "next"}),
    ("previous workspace", "switch_workspace", {"target": "previous"}),
    ("empty workspace", "switch_workspace", {"target": "empty"}),
    ("mute", "set_volume", {"mute": "on"}),
    ("ton aus", "set_volume", {"mute": "on"}),
    ("unmute", "set_volume", {"mute": "off"}),
    ("volume up", "set_volume", {"delta": 10}),
    ("lauter", "set_volume", {"delta": 10}),
    ("volume down", "set_volume", {"delta": -10}),
    ("Set volume to 65%", "set_volume", {"percent": 65}),
    ("Lautstärke auf 40 Prozent", "set_volume", {"percent": 40}),
    ("pause", "media_control", {"action": "pause"}),
    ("next track", "media_control", {"action": "next"}),
    ("toggle nightlight", "toggle_nightlight", {"state": "toggle"}),
    ("Turn on nightlight.", "toggle_nightlight", {"state": "on"}),
    ("Nachtlicht aus", "toggle_nightlight", {"state": "off"}),
    ("toggle dnd", "toggle_dnd", {}),
    ("toggle window gaps", "toggle_window_gaps", {}),
    ("zen mode", "toggle_fullscreen_desktop", {"state": "toggle"}),
    ("hide the top bar", "toggle_bar", {"state": "hide"}),
    ("show top bar", "toggle_bar", {"state": "show"}),
    ("stay awake", "toggle_stay_awake", {"mode": "stay-awake"}),
    ("toggle floating", "toggle_floating", {}),
    ("fullscreen", "toggle_fullscreen", {"mode": "full"}),
    ("maximize", "toggle_fullscreen", {"mode": "maximize"}),
]


@pytest.mark.parametrize("phrase,expected_tool,expected_args", FAST_PATH_POSITIVE_CASES)
def test_fast_path_deterministic_eval_positive(
    phrase: str,
    expected_tool: str,
    expected_args: dict[str, Any],
) -> None:
    router = FastPathRouter()
    match = router.match(phrase)
    assert match is not None, f"Expected fast-path match for {phrase!r}"
    assert match.actions == [(expected_tool, expected_args)]


FAST_PATH_FALLTHROUGH_CASES: list[str] = [
    "Switch to workspace 2 and open Firefox",
    "Wechsle auf Workspace 3 und mache das Terminal breiter",
    "Mute, then pause music",
    "Open a terminal on workspace 2",
    "Close Firefox",
    "Click the Submit button",
    "Switch theme to Nord",
    "Remind me in 10 minutes to check the build",
    "What is on my screen?",
]


@pytest.mark.parametrize("phrase", FAST_PATH_FALLTHROUGH_CASES)
def test_fast_path_never_hijacks_complex_or_ambiguous_commands(phrase: str) -> None:
    router = FastPathRouter()
    assert router.match(phrase) is None, f"Fast-path should fall through to LLM for {phrase!r}"


class ExplodingLLM(LLMProvider):
    """LLM stub that raises if invoked — proves fast-path used 0 LLM tokens."""

    name = "exploding"

    async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
        raise AssertionError("LLM should not have been called on a fast-path hit!")


@pytest.mark.asyncio
async def test_agent_fast_path_executes_locally_with_zero_llm_calls_and_respects_safety(tmp_path: Path) -> None:
    audit_path = tmp_path / "fp_state" / "history.jsonl"
    reg = ToolRegistry()
    ran: list[tuple[str, dict[str, Any]]] = []

    async def fake_ws(target: str) -> dict[str, Any]:
        ran.append(("switch_workspace", {"target": target}))
        return {"workspace": target}

    async def fake_dnd() -> dict[str, Any]:
        ran.append(("toggle_dnd", {}))
        return {"toggled": True}

    async def fake_close() -> dict[str, Any]:
        ran.append(("close_window", {}))
        return {"closed": True}

    reg.register(name="switch_workspace", description="ws", parameters={"type": "object", "properties": {}}, handler=fake_ws, risk=ToolRisk.ACTION)
    reg.register(name="toggle_dnd", description="dnd", parameters={"type": "object", "properties": {}}, handler=fake_dnd, risk=ToolRisk.ACTION)
    reg.register(name="close_window", description="close", parameters={"type": "object", "properties": {}}, handler=fake_close, risk=ToolRisk.DESTRUCTIVE)

    cfg = OmadiveConfig(
        safety=SafetyConfig(confirm_destructive=True, audit_log=True, audit_log_path=audit_path),
        fast_path=FastPathConfig(
            enabled=True,
            macros=[
                FastPathMacro(
                    phrases=["deep focus", "focus mode"],
                    actions=[
                        FastPathAction(tool="switch_workspace", arguments={"target": "5"}),
                        FastPathAction(tool="toggle_dnd"),
                    ],
                    reply="Entered focus mode on workspace 5.",
                ),
                FastPathMacro(
                    phrases=["nuke window"],
                    actions=[FastPathAction(tool="close_window")],
                ),
            ],
        ),
    )

    # 1. Built-in fast-path hits with 0 LLM calls (and returns German reply for German command)
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=ExplodingLLM())
    res1 = await agent.run_text("Switch to workspace 2")
    assert res1.ok and res1.reply == "Switched to workspace 2."
    assert ran == [("switch_workspace", {"target": "2"})]

    ran.clear()
    res_de = await agent.run_text("Wechsle auf Workspace 3!")
    assert res_de.ok and res_de.reply == "Zu Workspace 3 gewechselt."
    assert ran == [("switch_workspace", {"target": "3"})]

    # 2. Custom multi-step macro executes deterministically with 0 LLM calls
    ran.clear()
    res2 = await agent.run_text("Focus Mode!")
    assert res2.ok and res2.reply == "Entered focus mode on workspace 5."
    assert ran == [("switch_workspace", {"target": "5"}), ("toggle_dnd", {})]

    # 3. Custom macro containing a DESTRUCTIVE tool STILL respects confirmation gate
    #    AND aborts immediately without executing subsequent steps on rejection!
    cfg_two_step = OmadiveConfig(
        safety=SafetyConfig(confirm_destructive=True, audit_log=True, audit_log_path=audit_path),
        fast_path=FastPathConfig(
            enabled=True,
            macros=[
                FastPathMacro(
                    phrases=["nuke and switch"],
                    actions=[
                        FastPathAction(tool="close_window"),
                        FastPathAction(tool="switch_workspace", arguments={"target": "9"}),
                    ],
                ),
            ],
        ),
    )
    ran.clear()
    confirm_seen: list[str] = []

    async def reject_confirm(req: Any) -> bool:
        confirm_seen.append(req.tool)
        return False

    agent2 = DesktopAgent(config=cfg_two_step, registry=reg, llm_provider=ExplodingLLM(), on_confirm=reject_confirm)
    res3 = await agent2.run_text("nuke and switch")
    assert not res3.ok
    assert confirm_seen == ["close_window"]
    assert ran == []  # Step 2 (switch_workspace) must NOT have executed after step 1 rejection!

    # 4. Dry-run and --show preview do NOT claim execution or pollute SessionMemory
    ran.clear()
    mem_before = len(agent.memory.recent())
    res_dry = await agent.run_text("Switch to workspace 4", dry_run=True)
    assert res_dry.ok
    assert "[dry-run]" in res_dry.reply
    assert ran == []
    assert len(agent.memory.recent()) == mem_before

    # 5. Audit log records provider="fast-path"
    entries = read_audit_history(audit_path, limit=10)
    assert len(entries) == 5
    assert all(e["provider"] == "fast-path" for e in entries)


@pytest.mark.asyncio
async def test_fast_path_macro_pointer_pinning_max_steps_and_unknown_tool_warning(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import omadive.agent as agent_mod

    reg = ToolRegistry()
    overlays: list[dict[str, Any]] = []
    clicks: list[dict[str, Any]] = []

    async def fake_overlay(**kwargs: Any) -> dict[str, Any]:
        overlays.append(kwargs)
        return {"shown": True}

    async def fake_click(**kwargs: Any) -> dict[str, Any]:
        clicks.append(kwargs)
        return {"clicked": True, "preview": bool(kwargs.get("preview_only"))}

    async def fake_ws(target: str) -> dict[str, Any]:
        return {"workspace": target}

    async def fake_resolve(x: float, y: float, coord_space: str) -> tuple[float, float, int, int]:
        return (512.0, 256.0, 1920, 1080)

    monkeypatch.setattr(agent_mod, "resolve_target_coordinates", fake_resolve)

    reg.register(name="show_target_overlay", description="ov", parameters={"type": "object", "properties": {}}, handler=fake_overlay)
    reg.register(name="click_at", description="click", parameters={"type": "object", "properties": {}}, handler=fake_click)
    reg.register(name="switch_workspace", description="ws", parameters={"type": "object", "properties": {}}, handler=fake_ws)

    cfg = OmadiveConfig(
        safety=SafetyConfig(
            confirm_pointer=True,
            max_steps=1,
            audit_log=False,
        ),
        fast_path=FastPathConfig(
            enabled=True,
            macros=[
                FastPathMacro(
                    phrases=["click submit"],
                    actions=[FastPathAction(tool="click_at", arguments={"x": 500, "y": 500, "coord_space": "active_window"})],
                ),
                FastPathMacro(
                    phrases=["too many steps"],
                    actions=[
                        FastPathAction(tool="switch_workspace", arguments={"target": "1"}),
                        FastPathAction(tool="switch_workspace", arguments={"target": "2"}),
                    ],
                ),
                FastPathMacro(
                    phrases=["bad macro"],
                    actions=[FastPathAction(tool="nonexistent_tool")],
                ),
            ],
        ),
    )

    pinned_reqs: list[Any] = []

    async def approve(req: Any) -> bool:
        pinned_reqs.append(req)
        return True

    with caplog.at_level(logging.WARNING, logger="omadive.agent"):
        agent = DesktopAgent(config=cfg, registry=reg, llm_provider=ExplodingLLM(), on_confirm=approve)

    assert any("nonexistent_tool" in rec.message for rec in caplog.records)

    # Pointer macro pins coords to absolute + shows overlay before confirmation (shared safety gate)
    res_click = await agent.run_text("click submit")
    assert res_click.ok
    assert len(overlays) == 1
    assert len(pinned_reqs) == 1
    assert pinned_reqs[0].arguments["coord_space"] == "absolute"
    assert pinned_reqs[0].arguments["x"] == 512.0
    assert clicks[0]["coord_space"] == "absolute"

    # --show preview mode sets preview_only=True, skips confirmation, and reports preview truthfully
    clicks.clear()
    pinned_reqs.clear()
    mem_before = len(agent.memory.recent())
    res_prev = await agent.run_text("click submit", preview_only=True)
    assert res_prev.ok
    assert "[preview]" in res_prev.reply
    assert pinned_reqs == []
    assert clicks[0]["preview_only"] is True
    assert len(agent.memory.recent()) == mem_before

    # max_steps circuit breaker stops macro execution cleanly
    res_steps = await agent.run_text("too many steps")
    assert not res_steps.ok
    assert "max_steps" in (res_steps.error or "")


# ---------------------------------------------------------------------------
# Offline Tool Schema & Safety Evaluation Suite (#13)
# ---------------------------------------------------------------------------

def test_all_registered_tools_have_valid_cross_provider_schemas() -> None:
    registry = create_default_registry()
    specs = registry.list_specs()
    assert len(specs) >= 45

    for spec in specs:
        assert spec.name and spec.description.strip()
        assert spec.parameters.get("type") == "object"
        assert "properties" in spec.parameters
        assert spec.category in {"hyprland", "input", "system", "omarchy", "vision", "pointer", "coding"}

    # Every provider schema converter must accept the full tool registry cleanly
    gem_tools = tool_specs_to_gemini_tools(specs)
    oai_tools = tool_specs_to_openai_tools(specs)
    anth_tools = tool_specs_to_anthropic_tools(specs)
    assert len(gem_tools[0].function_declarations) == len(specs)
    assert len(oai_tools) == len(specs)
    assert len(anth_tools) == len(specs)


def test_plugin_manifests_are_valid_and_consistent() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    pyproject = tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8"))
    expected_version = pyproject["project"]["version"]
    assert __version__ == expected_version

    root_manifest = json.loads((repo_root / "manifest.json").read_text(encoding="utf-8"))
    nested_manifest = json.loads((repo_root / "plugin" / "omadive" / "manifest.json").read_text(encoding="utf-8"))
    assert root_manifest["id"] == nested_manifest["id"] == "webmatze.omadive"
    assert root_manifest["version"] == nested_manifest["version"] == expected_version
    assert (repo_root / root_manifest["entryPoints"]["barWidget"]).is_file()
    assert (repo_root / "plugin" / "omadive" / nested_manifest["entryPoints"]["barWidget"]).is_file()


def test_setup_command_creates_private_env_preserves_plugin_and_handles_service_and_whisper(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import omadive.cli as cli_mod

    cfg_root = tmp_path / "cfg"
    data_root = tmp_path / "data"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_root))
    monkeypatch.setenv("OMADIVE_PROVIDER", "gemini")  # Intentionally missing GEMINI_API_KEY
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setenv("OMADIVE_SOCKET", str(tmp_path / "omadive.sock"))

    # Pre-existing plugin install (e.g. via `omarchy plugin add`) must be preserved
    existing_plugin = cfg_root / "omarchy" / "plugins" / "webmatze.omadive"
    existing_plugin.mkdir(parents=True)
    marker = existing_plugin / "keep.txt"
    marker.write_text("installed-via-omarchy", encoding="utf-8")

    # Mock curl failing mid-download and leaving a truncated .part file
    orig_which = cli_mod.shutil.which

    def fake_which(name: str) -> str | None:
        if name == "curl":
            return "/usr/bin/curl"
        if name == "systemctl":
            return None
        if name == "omadive":
            return "/usr/bin/omadive"
        return orig_which(name)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd and cmd[0] == "/usr/bin/curl":
            out_idx = cmd.index("-o") + 1
            Path(cmd[out_idx]).write_bytes(b"partial-corrupt")
            return subprocess.CompletedProcess(cmd, 28, stdout="", stderr="")
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cli_mod.shutil, "which", fake_which)
    monkeypatch.setattr(cli_mod.subprocess, "run", fake_run)

    rc = cli_main(["setup", "--install-service", "--download-whisper", "base"])
    assert rc == 0  # Setup succeeds even when API key isn't configured yet
    out = capsys.readouterr().out
    assert "Omadive Setup for Omarchy" in out
    assert "keeping existing install" in out
    assert "bindings.lua" in out
    assert "o.bind_hold" in out
    assert "ptt-start" in out

    # Existing plugin was not deleted
    assert marker.read_text(encoding="utf-8") == "installed-via-omarchy"

    # Private .env created with 0600
    env_file = cfg_root / "omadive" / ".env"
    assert env_file.is_file()
    assert (env_file.stat().st_mode & 0o777) == 0o600

    # Generated systemd service uses resolved /usr/bin/omadive
    unit = cfg_root / "systemd" / "user" / "omadive.service"
    assert unit.is_file()
    assert "ExecStart=/usr/bin/omadive daemon" in unit.read_text(encoding="utf-8")

    # Failed whisper download left neither final model nor stray .part file
    models_dir = data_root / "omadive" / "models"
    assert not (models_dir / "ggml-base.bin").exists()
    assert not (models_dir / "ggml-base.bin.part").exists()


def test_cli_import_does_not_eagerly_require_optional_gemini_or_mcp_deps() -> None:
    import sys

    code = (
        "import sys, omadive.cli; "
        "assert 'google.genai' not in sys.modules, 'google.genai eagerly imported'; "
        "assert 'mcp' not in sys.modules, 'mcp eagerly imported'"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
