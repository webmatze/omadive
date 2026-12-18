"""Tests for local <30ms FastPathRouter, custom voice macros, `omadive setup`, and deterministic offline evaluation suite."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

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

    # 1. Built-in fast-path hits with 0 LLM calls
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=ExplodingLLM())
    res1 = await agent.run_text("Switch to workspace 2")
    assert res1.ok
    assert ran == [("switch_workspace", {"target": "2"})]

    # 2. Custom multi-step macro executes deterministically with 0 LLM calls
    ran.clear()
    res2 = await agent.run_text("Focus Mode!")
    assert res2.ok and res2.reply == "Entered focus mode on workspace 5."
    assert ran == [("switch_workspace", {"target": "5"}), ("toggle_dnd", {})]

    # 3. Custom macro containing a DESTRUCTIVE tool STILL respects confirmation gate
    ran.clear()
    confirm_seen: list[str] = []

    async def reject_confirm(req: Any) -> bool:
        confirm_seen.append(req.tool)
        return False

    agent.on_confirm = reject_confirm
    res3 = await agent.run_text("nuke window")
    assert not res3.ok
    assert confirm_seen == ["close_window"]
    assert ran == []

    # 4. Audit log records provider="fast-path"
    entries = read_audit_history(audit_path, limit=10)
    assert len(entries) == 3
    assert all(e["provider"] == "fast-path" for e in entries)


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
        assert spec.category in {"hyprland", "input", "system", "omarchy", "vision", "pointer"}

    # Every provider schema converter must accept the full 45-tool registry cleanly
    gem_tools = tool_specs_to_gemini_tools(specs)
    oai_tools = tool_specs_to_openai_tools(specs)
    anth_tools = tool_specs_to_anthropic_tools(specs)
    assert len(gem_tools[0].function_declarations) == len(specs)
    assert len(oai_tools) == len(specs)
    assert len(anth_tools) == len(specs)


def test_plugin_manifests_are_valid_and_consistent() -> None:
    root_manifest = json.loads(Path("manifest.json").read_text(encoding="utf-8"))
    nested_manifest = json.loads(Path("plugin/omadive/manifest.json").read_text(encoding="utf-8"))
    assert root_manifest["id"] == nested_manifest["id"] == "webmatze.omadive"
    assert Path(root_manifest["entryPoints"]["barWidget"]).is_file()
    assert (Path("plugin/omadive") / nested_manifest["entryPoints"]["barWidget"]).is_file()


def test_setup_command_creates_private_env_and_prints_binds(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("OMADIVE_PROVIDER", "ollama")
    monkeypatch.setenv("OMADIVE_SOCKET", str(tmp_path / "omadive.sock"))

    cli_main(["setup", "--skip-plugin"])
    out = capsys.readouterr().out
    assert "Omadive Setup for Omarchy" in out
    assert "hyprland.lua" in out
    assert "ptt-start" in out

    env_file = tmp_path / "cfg" / "omadive" / ".env"
    assert env_file.is_file()
    assert (env_file.stat().st_mode & 0o777) == 0o600
