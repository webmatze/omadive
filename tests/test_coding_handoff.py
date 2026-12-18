"""Tests for Wave 3A (#9): guarded coding-agent handoff tool, Hyprland project CWD detection, and safety gates."""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audit import read_audit_history
from omadive.config import FastPathConfig, OmadiveConfig, SafetyConfig, load_config
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.tools import coding as coding_mod, create_default_registry
from omadive.tools.coding import (
    _MAX_OUTPUT_CHARS,
    build_coding_command,
    detect_active_project_dir,
    detect_pid_project_dir,
    handoff_coding_task,
    resolve_coding_agent,
    set_default_coding_agent,
)
from omadive.tools.registry import run_subprocess


# ---------------------------------------------------------------------------
# 1. Hyprland /proc Project Directory Detection (Unambiguous & Same-Workspace)
# ---------------------------------------------------------------------------

def _make_fake_proc(proc_root: Path, pid: int, *, cwd: Path, children: list[int] | None = None) -> None:
    pdir = proc_root / str(pid)
    tdir = pdir / "task" / str(pid)
    tdir.mkdir(parents=True)
    os.symlink(str(cwd), pdir / "cwd")
    (tdir / "children").write_text(" ".join(str(c) for c in (children or [])), encoding="utf-8")


@pytest.mark.asyncio
async def test_detect_active_project_dir_walks_terminal_children_and_rejects_ambiguous_or_other_ws(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_a = tmp_path / "repo-a"
    sub_a = repo_a / "src" / "pkg"
    sub_a.mkdir(parents=True)
    (repo_a / ".git").mkdir()

    repo_b = tmp_path / "repo-b"
    repo_b.mkdir()
    (repo_b / ".git").mkdir()

    proc_root = tmp_path / "proc"
    # Terminal emulator (PID 100, cwd=tmp_path) -> shell (PID 101, cwd=sub_a)
    _make_fake_proc(proc_root, 100, cwd=tmp_path, children=[101])
    _make_fake_proc(proc_root, 101, cwd=sub_a)
    assert detect_pid_project_dir(100, proc_root=proc_root) == repo_a.resolve()

    # Single-process terminal with children in TWO different git repos MUST fail instead of picking arbitrarily
    _make_fake_proc(proc_root, 300, cwd=tmp_path, children=[301, 302])
    _make_fake_proc(proc_root, 301, cwd=repo_a)
    _make_fake_proc(proc_root, 302, cwd=repo_b)
    with pytest.raises(ValueError, match="Multiple active git repositories"):
        detect_pid_project_dir(300, proc_root=proc_root)

    # Case A: Active window is the terminal itself
    async def fake_hyprctl_active(*args: str) -> Any:
        if args == ("activewindow",):
            return {"address": "0x1", "class": "com.mitchellh.ghostty", "pid": 100, "workspace": {"id": 2}}
        return []

    monkeypatch.setattr(coding_mod, "hyprctl_json", fake_hyprctl_active)
    detected, src = await detect_active_project_dir(proc_root=proc_root)
    assert detected == repo_a.resolve()
    assert src == "active_window:com.mitchellh.ghostty"

    # Case B: Active window is Firefox (cwd=$HOME), terminal is open on the SAME workspace
    _make_fake_proc(proc_root, 200, cwd=Path.home())

    async def fake_hyprctl_same_ws(*args: str) -> Any:
        if args == ("activewindow",):
            return {"address": "0x2", "class": "firefox", "pid": 200, "workspace": {"id": 2}}
        if args == ("clients",):
            return [
                {"address": "0x2", "class": "firefox", "pid": 200, "workspace": {"id": 2}},
                {"address": "0x1", "class": "ghostty", "pid": 100, "workspace": {"id": 2}},
            ]
        return []

    monkeypatch.setattr(coding_mod, "hyprctl_json", fake_hyprctl_same_ws)
    detected2, src2 = await detect_active_project_dir(proc_root=proc_root)
    assert detected2 == repo_a.resolve()
    assert src2 == "terminal_window:ghostty"

    # Case C: Terminal is only on ANOTHER workspace (ws 5 vs active ws 2) -> MUST raise instead of falling back to $HOME or ws 5!
    async def fake_hyprctl_other_ws(*args: str) -> Any:
        if args == ("activewindow",):
            return {"address": "0x2", "class": "firefox", "pid": 200, "workspace": {"id": 2}}
        if args == ("clients",):
            return [
                {"address": "0x2", "class": "firefox", "pid": 200, "workspace": {"id": 2}},
                {"address": "0x1", "class": "ghostty", "pid": 100, "workspace": {"id": 5}},
            ]
        return []

    monkeypatch.setattr(coding_mod, "hyprctl_json", fake_hyprctl_other_ws)
    with pytest.raises(ValueError, match="Could not detect an active project directory"):
        await detect_active_project_dir(proc_root=proc_root)


# ---------------------------------------------------------------------------
# 2. Coding Agent Resolution & Per-Agent Command Construction
# ---------------------------------------------------------------------------

def test_resolve_coding_agent_priority_and_per_agent_flags(monkeypatch: pytest.MonkeyPatch) -> None:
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

    # `auto` MUST prefer direct CLI (`claude`) over auto-approving `omarchy` wrapper
    assert resolve_coding_agent("auto") == ("claude", "/usr/bin/claude")
    assert resolve_coding_agent("Claude Code") == ("claude", "/usr/bin/claude")
    assert resolve_coding_agent("codex") == ("codex", "/usr/bin/codex")

    # `omarchy` is NOT headless/print-capable
    with pytest.raises(ValueError, match="only supports mode='interactive'"):
        resolve_coding_agent("omarchy", mode="print")
    with pytest.raises(ValueError, match="only supports mode='interactive'"):
        build_coding_command("omarchy", "/usr/bin/omarchy", "Fix", mode="print")

    # Reject unknown / shell executables and report the bad value (even from env)
    with pytest.raises(ValueError, match="bash"):
        resolve_coding_agent("bash")

    monkeypatch.setenv("OMADIVE_CODING_AGENT", "rm")
    with pytest.raises(ValueError, match="OMADIVE_CODING_AGENT"):
        load_config()
    monkeypatch.delenv("OMADIVE_CODING_AGENT", raising=False)

    # Exact per-agent interactive flags prevent one-word subcommand collisions (`update`, `login`)
    assert build_coding_command("claude", "/usr/bin/claude", "update", mode="interactive") == [
        "/usr/bin/xdg-terminal-exec",
        "/usr/bin/claude",
        "--",
        "update",
    ]
    assert build_coding_command("codex", "/usr/bin/codex", "login", mode="interactive") == [
        "/usr/bin/xdg-terminal-exec",
        "/usr/bin/codex",
        "--",
        "login",
    ]
    assert build_coding_command("opencode", "/usr/bin/opencode", "Fix bug", mode="interactive") == [
        "/usr/bin/xdg-terminal-exec",
        "/usr/bin/opencode",
        "--prompt",
        "Fix bug",
    ]
    assert build_coding_command("gemini", "/usr/bin/gemini", "Fix bug", mode="interactive") == [
        "/usr/bin/xdg-terminal-exec",
        "/usr/bin/gemini",
        "-i",
        "Fix bug",
    ]
    assert build_coding_command("agy", "/usr/bin/agy", "Fix bug", mode="interactive") == [
        "/usr/bin/xdg-terminal-exec",
        "/usr/bin/agy",
        "--prompt-interactive",
        "Fix bug",
    ]
    assert build_coding_command("omarchy", "/usr/bin/omarchy", "Fix tests", mode="interactive") == [
        "/usr/bin/omarchy",
        "agent",
        "prompt",
        "Fix tests",
    ]

    # Leading-dash guard + print mode commands
    assert build_coding_command("claude", "/usr/bin/claude", "--dangerously-skip-permissions", mode="print") == [
        "/usr/bin/claude",
        "-p",
        "--",
        "Task: --dangerously-skip-permissions",
    ]
    assert build_coding_command("codex", "/usr/bin/codex", "Summarize diff", mode="print") == [
        "/usr/bin/codex",
        "exec",
        "--",
        "Summarize diff",
    ]
    assert build_coding_command("opencode", "/usr/bin/opencode", "Run tests", mode="print") == [
        "/usr/bin/opencode",
        "run",
        "--",
        "Run tests",
    ]
    assert build_coding_command("agy", "/usr/bin/agy", "Summarize", mode="print") == [
        "/usr/bin/agy",
        "--print",
        "Summarize",
    ]


# ---------------------------------------------------------------------------
# 3. Interactive Launch Health Check, Print Truncation, & Process-Group Kill
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_handoff_interactive_surfaces_immediate_failure_and_reaps_success(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = tmp_path / "proj"
    repo.mkdir()
    monkeypatch.setattr(coding_mod, "_INTERACTIVE_HEALTH_DELAY", 0.1)

    osd_msgs: list[str] = []

    async def fake_osd(msg: str) -> None:
        osd_msgs.append(msg)

    monkeypatch.setattr(coding_mod, "_emit_osd", fake_osd)

    # 1. Failing interactive launcher MUST surface stderr instead of falsely returning `launched`!
    bad_omarchy = tmp_path / "omarchy-fail"
    bad_omarchy.write_text("#!/bin/sh\necho 'no default coding agent configured' >&2\nexit 1\n", encoding="utf-8")
    os.chmod(bad_omarchy, 0o755)
    monkeypatch.setattr(coding_mod.shutil, "which", lambda name: str(bad_omarchy) if name == "omarchy" else None)

    with pytest.raises(RuntimeError, match="no default coding agent configured"):
        await handoff_coding_task("Fix tests", agent="omarchy", directory=str(repo), mode="interactive")

    # 2. Healthy interactive launcher stays running -> returns `launched` and schedules background reaper
    ok_omarchy = tmp_path / "omarchy-ok"
    ok_omarchy.write_text("#!/bin/sh\nsleep 0.3\n", encoding="utf-8")
    os.chmod(ok_omarchy, 0o755)
    monkeypatch.setattr(coding_mod.shutil, "which", lambda name: str(ok_omarchy) if name == "omarchy" else None)

    res_int = await handoff_coding_task("Refactor parser.py", agent="omarchy", directory=str(repo), mode="interactive")
    assert res_int["status"] == "launched"
    assert res_int["agent"] == "omarchy"
    assert res_int["directory"] == str(repo.resolve())
    assert any("omarchy" in m for m in osd_msgs)

    # 3. Print mode failure truncates massive stderr to _MAX_OUTPUT_CHARS
    monkeypatch.setattr(coding_mod.shutil, "which", lambda name: "/usr/bin/claude" if name == "claude" else None)

    async def fake_huge_err(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        return (1, "", "E" * (_MAX_OUTPUT_CHARS + 2000))

    monkeypatch.setattr(coding_mod, "run_subprocess", fake_huge_err)
    with pytest.raises(RuntimeError) as exc_info:
        await handoff_coding_task("Fail loudly", agent="claude", directory=str(repo), mode="print")
    assert len(str(exc_info.value)) == _MAX_OUTPUT_CHARS


@pytest.mark.asyncio
async def test_run_subprocess_timeout_kills_entire_process_group(tmp_path: Path) -> None:
    child_pid_file = tmp_path / "child.pid"
    wrapper = tmp_path / "wrapper.sh"
    wrapper.write_text(
        "#!/bin/sh\n"
        "sleep 30 &\n"
        f"echo $! > {shlex.quote(str(child_pid_file))}\n"
        "wait\n",
        encoding="utf-8",
    )
    os.chmod(wrapper, 0o755)

    rc, _, err = await run_subprocess([str(wrapper)], timeout=0.25)
    assert rc == 124
    assert "timed out" in err.lower()
    assert child_pid_file.is_file()
    child_pid = int(child_pid_file.read_text(encoding="utf-8").strip())

    # Child process spawned by wrapper MUST ALSO be dead (killed via process group)
    gone = False
    for _ in range(20):
        try:
            os.kill(child_pid, 0)
            stat = Path(f"/proc/{child_pid}/stat")
            if stat.is_file() and " Z " in stat.read_text(encoding="utf-8", errors="replace"):
                gone = True
                break
        except (ProcessLookupError, FileNotFoundError):
            gone = True
            break
        await asyncio.sleep(0.05)
    assert gone, f"Child process {child_pid} survived run_subprocess timeout!"


# ---------------------------------------------------------------------------
# 4. Pre-Approval Pinning (Prevents Blind Approval & TOCTOU Retargeting)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_handoff_pins_directory_and_agent_before_confirmation_preventing_retargeting(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo_a = tmp_path / "repo-alpha"
    repo_b = tmp_path / "repo-beta"
    repo_a.mkdir()
    repo_b.mkdir()
    audit_path = tmp_path / "state" / "history.jsonl"

    active_repo = repo_a

    async def fake_detect_dir(*, proc_root: Path = Path("/proc")) -> tuple[Path, str]:
        return active_repo.resolve(), "active_window:ghostty"

    monkeypatch.setattr(coding_mod, "detect_active_project_dir", fake_detect_dir)
    monkeypatch.setattr(
        coding_mod.shutil,
        "which",
        lambda name: f"/usr/bin/{name}" if name in {"claude", "omarchy", "xdg-terminal-exec"} else None,
    )

    executed_cwds: list[str] = []

    async def fake_run_subproc(cmd: list[str], **kwargs: Any) -> tuple[int, str, str]:
        executed_cwds.append(str(kwargs.get("cwd")))
        return (0, "All tests pass.", "")

    monkeypatch.setattr(coding_mod, "run_subprocess", fake_run_subproc)
    monkeypatch.setattr(coding_mod, "_emit_osd", lambda _msg: asyncio.sleep(0))

    class OneShotToolLLM(LLMProvider):
        name = "stub"

        def __init__(self) -> None:
            self.calls = 0

        async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
            self.calls += 1
            if self.calls == 1:
                # Note: LLM omits `directory` and uses default `agent="auto"`
                return ProviderTurn(
                    tool_calls=[
                        ToolCall(
                            id="tc_pin",
                            name="handoff_coding_task",
                            arguments={"task": "Run tests", "mode": "print"},
                        )
                    ]
                )
            return ProviderTurn(text="Tests passed.")

    reg = create_default_registry()
    cfg = OmadiveConfig(
        safety=SafetyConfig(
            mode="standard",
            confirm_destructive=True,
            audit_log=True,
            audit_log_path=audit_path,
        ),
        fast_path=FastPathConfig(enabled=False),
    )

    seen_reqs: list[Any] = []

    async def confirm_while_switching_terminal(req: Any) -> bool:
        nonlocal active_repo
        seen_reqs.append(req)
        # Simulate user switching to ANOTHER terminal (repo_b) to type `omadive confirm`!
        active_repo = repo_b
        return True

    agent = DesktopAgent(
        config=cfg,
        registry=reg,
        llm_provider=OneShotToolLLM(),
        on_confirm=confirm_while_switching_terminal,
    )
    res = await agent.run_text("Run tests in my repo")
    assert res.ok
    assert len(seen_reqs) == 1
    # User SAW the exact resolved directory & agent before approving
    assert seen_reqs[0].arguments["directory"] == str(repo_a.resolve())
    assert seen_reqs[0].arguments["agent"] == "claude"
    assert str(repo_a.resolve()) in seen_reqs[0].reason
    # Execution stayed pinned to repo_a even though active terminal switched to repo_b!
    assert executed_cwds == [str(repo_a.resolve())]

    entries = read_audit_history(audit_path, limit=5)
    assert len(entries) == 1
    assert entries[0]["actions"][0]["ok"] is True
