"""Tests for Wave 3A (#9): guarded coding-agent handoff tool, Hyprland project CWD detection, and safety gates."""

from __future__ import annotations

import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audit import read_audit_history
from omadive.config import FastPathConfig, OmadiveConfig, SafetyConfig
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.tools import coding as coding_mod, create_default_registry
from omadive.tools.coding import (
    build_coding_command,
    detect_active_project_dir,
    detect_pid_project_dir,
    handoff_coding_task,
    resolve_coding_agent,
    set_default_coding_agent,
)


# ---------------------------------------------------------------------------
# 1. Hyprland /proc Project Directory Detection
# ---------------------------------------------------------------------------

def _make_fake_proc(proc_root: Path, pid: int, *, cwd: Path, children: list[int] | None = None) -> None:
    pdir = proc_root / str(pid)
    tdir = pdir / "task" / str(pid)
    tdir.mkdir(parents=True)
    os.symlink(str(cwd), pdir / "cwd")
    (tdir / "children").write_text(" ".join(str(c) for c in (children or [])), encoding="utf-8")


@pytest.mark.asyncio
async def test_detect_active_project_dir_walks_terminal_children_and_finds_git_root(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_root = tmp_path / "my-repo"
    sub_dir = repo_root / "src" / "pkg"
    sub_dir.mkdir(parents=True)
    (repo_root / ".git").mkdir()

    proc_root = tmp_path / "proc"
    # Terminal emulator (PID 100, cwd=tmp_path) -> shell (PID 101, cwd=sub_dir)
    _make_fake_proc(proc_root, 100, cwd=tmp_path, children=[101])
    _make_fake_proc(proc_root, 101, cwd=sub_dir)

    assert detect_pid_project_dir(100, proc_root=proc_root) == repo_root.resolve()

    # Case A: Active window is the terminal itself
    async def fake_hyprctl_active(*args: str) -> Any:
        if args == ("activewindow",):
            return {"address": "0x1", "class": "com.mitchellh.ghostty", "pid": 100, "workspace": {"id": 2}}
        return []

    monkeypatch.setattr(coding_mod, "hyprctl_json", fake_hyprctl_active)
    detected, src = await detect_active_project_dir(proc_root=proc_root)
    assert detected == repo_root.resolve()
    assert src == "active_window:com.mitchellh.ghostty"

    # Case B: Active window is Firefox (cwd=$HOME), terminal is open on the SAME workspace
    _make_fake_proc(proc_root, 200, cwd=Path.home())

    async def fake_hyprctl_browser(*args: str) -> Any:
        if args == ("activewindow",):
            return {"address": "0x2", "class": "firefox", "pid": 200, "workspace": {"id": 2}}
        if args == ("clients",):
            return [
                {"address": "0x2", "class": "firefox", "pid": 200, "workspace": {"id": 2}},
                {"address": "0x1", "class": "ghostty", "pid": 100, "workspace": {"id": 2}},
            ]
        return []

    monkeypatch.setattr(coding_mod, "hyprctl_json", fake_hyprctl_browser)
    detected2, src2 = await detect_active_project_dir(proc_root=proc_root)
    assert detected2 == repo_root.resolve()
    assert src2 == "terminal_window:ghostty"


# ---------------------------------------------------------------------------
# 2. Coding Agent Resolution & Command Construction (Safety & Flag Guard)
# ---------------------------------------------------------------------------

def test_resolve_coding_agent_and_command_building(monkeypatch: pytest.MonkeyPatch) -> None:
    set_default_coding_agent("auto")
    monkeypatch.delenv("OMADIVE_CODING_AGENT", raising=False)
    bins = {
        "omarchy": "/usr/bin/omarchy",
        "claude": "/usr/bin/claude",
        "codex": "/usr/bin/codex",
        "opencode": "/usr/bin/opencode",
        "gemini": "/usr/bin/gemini",
        "agy": "/usr/bin/agy",
        "xdg-terminal-exec": "/usr/bin/xdg-terminal-exec",
    }
    monkeypatch.setattr(coding_mod.shutil, "which", lambda name: bins.get(name))

    assert resolve_coding_agent("auto") == ("omarchy", "/usr/bin/omarchy")
    assert resolve_coding_agent("Claude Code") == ("claude", "/usr/bin/claude")
    assert resolve_coding_agent("codex") == ("codex", "/usr/bin/codex")

    # Reject unknown / shell executables
    with pytest.raises(ValueError, match="Unsupported coding agent"):
        resolve_coding_agent("bash")

    # Interactive mode commands
    assert build_coding_command("omarchy", "/usr/bin/omarchy", "Fix tests", mode="interactive") == [
        "/usr/bin/omarchy",
        "agent",
        "prompt",
        "Fix tests",
    ]
    assert build_coding_command("claude", "/usr/bin/claude", "Fix `foo()` ; rm -rf /", mode="interactive") == [
        "/usr/bin/xdg-terminal-exec",
        "/usr/bin/claude",
        "Fix `foo()` ; rm -rf /",
    ]

    # Leading-dash flag injection guard prevents prompts from being parsed as CLI flags!
    guarded = build_coding_command("claude", "/usr/bin/claude", "--dangerously-skip-permissions", mode="print")
    assert guarded == ["/usr/bin/claude", "-p", "Task: --dangerously-skip-permissions"]

    # Print mode commands
    assert build_coding_command("codex", "/usr/bin/codex", "Summarize diff", mode="print") == [
        "/usr/bin/codex",
        "exec",
        "Summarize diff",
    ]
    assert build_coding_command("opencode", "/usr/bin/opencode", "Run tests", mode="print") == [
        "/usr/bin/opencode",
        "run",
        "Run tests",
    ]
    with pytest.raises(ValueError, match="interactive"):
        build_coding_command("agy", "/usr/bin/agy", "Hi", mode="print")


# ---------------------------------------------------------------------------
# 3. Handoff Execution (Interactive + Print + OSD) & Confirmation Gate
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_handoff_coding_task_interactive_and_print_modes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()

    bins = {
        "omarchy": "/usr/bin/omarchy",
        "claude": "/usr/bin/claude",
        "xdg-terminal-exec": "/usr/bin/xdg-terminal-exec",
    }
    monkeypatch.setattr(coding_mod.shutil, "which", lambda name: bins.get(name))

    osd_msgs: list[str] = []

    async def fake_osd(msg: str) -> None:
        osd_msgs.append(msg)

    monkeypatch.setattr(coding_mod, "_emit_osd", fake_osd)

    popen_calls: list[tuple[list[str], str | None]] = []

    def fake_popen(cmd: list[str], **kwargs: Any) -> Any:
        popen_calls.append((cmd, kwargs.get("cwd")))
        return SimpleNamespace(pid=4242)

    monkeypatch.setattr(coding_mod.subprocess, "Popen", fake_popen)

    res_int = await handoff_coding_task("Refactor parser.py", agent="omarchy", directory=str(repo), mode="interactive")
    assert res_int["status"] == "launched"
    assert res_int["agent"] == "omarchy"
    assert res_int["pid"] == 4242
    assert res_int["directory"] == str(repo.resolve())
    assert popen_calls == [(["/usr/bin/omarchy", "agent", "prompt", "Refactor parser.py"], str(repo.resolve()))]
    assert any("omarchy" in m for m in osd_msgs)

    async def fake_run_subproc(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        assert cmd == ["/usr/bin/claude", "-p", "Explain main.py"]
        assert kwargs.get("cwd") == str(repo.resolve())
        return (0, "main.py initializes the CLI.", "")

    monkeypatch.setattr(coding_mod, "run_subprocess", fake_run_subproc)
    res_print = await handoff_coding_task("Explain main.py", agent="claude", directory=str(repo), mode="print")
    assert res_print["mode"] == "print"
    assert res_print["exit_code"] == 0
    assert "main.py" in res_print["output"]

    with pytest.raises(ValueError, match="does not exist"):
        await handoff_coding_task("Fix bug", directory=str(tmp_path / "missing"))


@pytest.mark.asyncio
async def test_handoff_coding_task_requires_local_confirmation_in_standard_mode(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "demo"
    repo.mkdir()
    audit_path = tmp_path / "state" / "history.jsonl"

    class OneShotToolLLM(LLMProvider):
        name = "stub"

        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
            self.calls += 1
            if self.calls == 1:
                return ProviderTurn(
                    tool_calls=[
                        ToolCall(
                            id="tc_handoff",
                            name="handoff_coding_task",
                            arguments={"task": "Add unit tests", "agent": "claude", "directory": str(repo)},
                        )
                    ]
                )
            return ProviderTurn(text="Confirmation handled.")

    reg = create_default_registry()
    spec = reg.get("handoff_coding_task")
    assert spec is not None
    assert spec.risk.value == "destructive"  # Enforces confirmation in standard mode + MCP blocking!

    cfg = OmadiveConfig(
        safety=SafetyConfig(
            mode="standard",
            confirm_destructive=True,
            audit_log=True,
            audit_log_path=audit_path,
        ),
        fast_path=FastPathConfig(enabled=False),
    )

    confirmed_tools: list[str] = []

    async def reject_all(req: Any) -> bool:
        confirmed_tools.append(req.tool)
        return False

    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=OneShotToolLLM(), on_confirm=reject_all)
    res = await agent.run_text("Ask Claude to add unit tests")
    assert res.ok
    assert confirmed_tools == ["handoff_coding_task"]
    assert res.actions[0]["ok"] is False
    assert "rejected" in (res.actions[0]["error"] or "").lower()

    entries = read_audit_history(audit_path, limit=5)
    assert len(entries) == 1
    assert entries[0]["actions"][0]["tool"] == "handoff_coding_task"
