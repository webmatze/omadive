"""Guarded coding-agent handoff tool for delegating repository tasks to local AI coding CLIs."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
from collections import deque
from pathlib import Path
from typing import Any

from omadive.tools.hyprland import hyprctl_json
from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess

SUPPORTED_CODING_AGENTS: tuple[str, ...] = (
    "omarchy",
    "claude",
    "codex",
    "opencode",
    "gemini",
    "agy",
)

_TERMINAL_CLASSES: frozenset[str] = frozenset(
    {
        "ghostty",
        "com.mitchellh.ghostty",
        "alacritty",
        "kitty",
        "foot",
        "wezterm",
        "org.wezfurlong.wezterm",
        "rio",
        "tilix",
        "konsole",
        "gnome-terminal",
    }
)

_MAX_OUTPUT_CHARS = 4000
_default_coding_agent: str = "auto"


def set_default_coding_agent(agent: str) -> None:
    """Configure the default coding agent preference from `SafetyConfig.coding_agent`."""
    global _default_coding_agent
    _default_coding_agent = (agent or "auto").strip().lower() or "auto"


def _find_git_root(path: Path) -> Path | None:
    """Walk upwards from `path` looking for a `.git` marker, or return None."""
    current = path
    for _ in range(16):
        if (current / ".git").exists():
            return current
        parent = current.parent
        if parent == current:
            break
        current = parent
    return None


def _read_proc_children(pid: int, *, proc_root: Path = Path("/proc")) -> list[int]:
    """Read direct child PIDs of `pid` from `/proc/<pid>/task/*/children`."""
    task_dir = proc_root / str(pid) / "task"
    if not task_dir.is_dir():
        return []
    children: list[int] = []
    try:
        for tid_entry in task_dir.iterdir():
            ch_file = tid_entry / "children"
            try:
                raw = ch_file.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            for tok in raw.split():
                if tok.isdigit():
                    children.append(int(tok))
    except OSError:
        return []
    return children


def _read_proc_cwd(pid: int, *, proc_root: Path = Path("/proc")) -> Path | None:
    """Read the current working directory of `pid` from `/proc/<pid>/cwd`."""
    try:
        target = Path(os.readlink(proc_root / str(pid) / "cwd"))
        return target if target.is_dir() else None
    except OSError:
        return None


def detect_pid_project_dir(pid: int, *, proc_root: Path = Path("/proc")) -> Path | None:
    """Inspect a window PID and its foreground child processes to find the active project directory."""
    if pid <= 0:
        return None

    # BFS up to depth 4, collecting deepest processes first (shells/editors live below terminal emulators)
    visited: set[int] = {pid}
    queue: deque[tuple[int, int]] = deque([(pid, 0)])
    ordered_by_depth: list[tuple[int, int]] = [(0, pid)]

    while queue and len(visited) < 64:
        cur_pid, depth = queue.popleft()
        if depth >= 4:
            continue
        for child in _read_proc_children(cur_pid, proc_root=proc_root):
            if child not in visited:
                visited.add(child)
                queue.append((child, depth + 1))
                ordered_by_depth.append((depth + 1, child))

    # Prefer deepest child with a git repository root; otherwise deepest non-home directory; else deepest valid CWD
    ordered_by_depth.sort(key=lambda pair: pair[0], reverse=True)
    home = Path.home().resolve()
    fallback_non_home: Path | None = None
    fallback_any: Path | None = None

    for _depth, candidate_pid in ordered_by_depth:
        cwd = _read_proc_cwd(candidate_pid, proc_root=proc_root)
        if cwd is None:
            continue
        resolved = cwd.resolve()
        if git_root := _find_git_root(resolved):
            return git_root
        if fallback_non_home is None and resolved != home and resolved != Path("/"):
            fallback_non_home = resolved
        if fallback_any is None:
            fallback_any = resolved

    return fallback_non_home or fallback_any


async def detect_active_project_dir(*, proc_root: Path = Path("/proc")) -> tuple[Path, str]:
    """Detect the active project directory from Hyprland's active window or open terminal on the active workspace."""
    try:
        active_win = await hyprctl_json("activewindow")
    except Exception:
        active_win = None

    active_ws_id: int | None = None
    if isinstance(active_win, dict) and active_win.get("address"):
        ws = active_win.get("workspace") or {}
        if isinstance(ws, dict) and isinstance(ws.get("id"), int):
            active_ws_id = ws["id"]
        win_pid = active_win.get("pid")
        if isinstance(win_pid, int) and win_pid > 0:
            detected = detect_pid_project_dir(win_pid, proc_root=proc_root)
            if detected is not None and (
                _find_git_root(detected) is not None
                or str(active_win.get("class", "")).lower() in _TERMINAL_CLASSES
            ):
                return detected, f"active_window:{active_win.get('class', 'unknown')}"

    # If focused window isn't a terminal/repo (e.g., browser docs), check terminals on the active workspace
    try:
        clients = await hyprctl_json("clients") or []
    except Exception:
        clients = []

    if isinstance(clients, list):
        candidates = [
            c
            for c in clients
            if isinstance(c, dict)
            and str(c.get("class", "")).lower() in _TERMINAL_CLASSES
            and isinstance(c.get("pid"), int)
            and c["pid"] > 0
        ]
        # Prefer terminals on the active workspace first
        if active_ws_id is not None:
            candidates.sort(key=lambda c: 0 if (c.get("workspace") or {}).get("id") == active_ws_id else 1)
        for client in candidates:
            detected = detect_pid_project_dir(int(client["pid"]), proc_root=proc_root)
            if detected is not None:
                return detected, f"terminal_window:{client.get('class', 'terminal')}"

    cwd = Path.cwd().resolve()
    return (_find_git_root(cwd) or cwd), "fallback_cwd"


def resolve_coding_agent(preferred: str | None = None) -> tuple[str, str]:
    """Resolve an allowlisted coding agent name to `(agent_name, binary_path)`."""
    explicit = (preferred or "").strip().lower()
    if explicit and explicit != "auto":
        raw = explicit
    else:
        raw = (os.environ.get("OMADIVE_CODING_AGENT") or _default_coding_agent or "auto").strip().lower()
    aliases = {
        "claude code": "claude",
        "claude-code": "claude",
        "codex cli": "codex",
        "gemini cli": "gemini",
        "gemini-cli": "gemini",
        "omarchy agent": "omarchy",
        "omarchy-agent": "omarchy",
        "antigravity": "agy",
    }
    norm = aliases.get(raw, raw)

    if norm != "auto":
        if norm not in SUPPORTED_CODING_AGENTS:
            raise ValueError(
                f"Unsupported coding agent '{preferred}'. "
                f"Allowed agents: auto, {', '.join(SUPPORTED_CODING_AGENTS)}."
            )
        binary = shutil.which(norm)
        if not binary:
            raise RuntimeError(f"Coding agent '{norm}' was not found on PATH.")
        return norm, binary

    for candidate in SUPPORTED_CODING_AGENTS:
        if binary := shutil.which(candidate):
            return candidate, binary

    raise RuntimeError(
        "No supported coding agent CLI found on PATH "
        f"(checked: {', '.join(SUPPORTED_CODING_AGENTS)})."
    )


def build_coding_command(
    agent_name: str,
    binary: str,
    task: str,
    *,
    mode: str = "interactive",
) -> list[str]:
    """Build an argv list (never shell-interpolated) for the target coding agent."""
    clean_task = task.strip()
    if not clean_task:
        raise ValueError("Task prompt must not be empty.")
    if "\x00" in clean_task:
        raise ValueError("Task prompt must not contain null bytes.")
    # Prevent any coding CLI from parsing a prompt starting with '-' as a CLI flag (e.g. --dangerously-skip-permissions)
    if clean_task.startswith("-"):
        clean_task = f"Task: {clean_task}"

    norm_mode = mode.strip().lower()
    if norm_mode not in {"interactive", "print"}:
        raise ValueError("mode must be 'interactive' or 'print'.")

    if norm_mode == "interactive":
        if agent_name == "omarchy":
            # `omarchy agent prompt <task>` natively opens the user's default coding agent in a terminal
            return [binary, "agent", "prompt", clean_task]
        term = shutil.which("xdg-terminal-exec")
        if not term:
            for fallback_term in ("ghostty", "alacritty", "kitty", "foot", "wezterm"):
                if found := shutil.which(fallback_term):
                    term = found
                    break
        if not term:
            raise RuntimeError(
                "Could not find a terminal launcher ('xdg-terminal-exec', 'ghostty', 'alacritty', 'kitty', 'foot') "
                "for interactive coding handoff. Try mode='print' or install a terminal."
            )
        term_base = Path(term).name.lower()
        if term_base == "xdg-terminal-exec":
            return [term, binary, clean_task]
        if term_base in {"ghostty", "alacritty", "foot"}:
            return [term, "-e", binary, clean_task]
        if term_base == "wezterm":
            return [term, "start", "--", binary, clean_task]
        return [term, binary, clean_task]

    # Non-interactive print/headless mode
    if agent_name == "claude":
        return [binary, "-p", clean_task]
    if agent_name == "codex":
        return [binary, "exec", clean_task]
    if agent_name == "opencode":
        return [binary, "run", clean_task]
    if agent_name == "gemini":
        return [binary, "-p", clean_task]
    if agent_name == "omarchy":
        return [binary, "agent", "prompt", "--inline", clean_task]
    raise ValueError(f"Coding agent '{agent_name}' only supports mode='interactive'.")


async def _emit_osd(message: str) -> None:
    omarchy_bin = shutil.which("omarchy")
    if not omarchy_bin:
        return
    with contextlib.suppress(Exception):
        proc = await asyncio.create_subprocess_exec(
            omarchy_bin,
            "osd",
            "-m",
            message[:120],
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=2.0)


async def handoff_coding_task(
    task: str,
    *,
    agent: str = "auto",
    directory: str | None = None,
    mode: str = "interactive",
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Hand off a coding or repository task to a local AI coding agent (Claude Code, Codex, OpenCode, Gemini CLI, or Omarchy Agent)."""
    if directory is not None and directory.strip():
        if "\x00" in directory:
            raise ValueError("Directory path must not contain null bytes.")
        project_dir = Path(directory.strip()).expanduser().resolve()
        if not project_dir.is_dir():
            raise ValueError(f"Target project directory does not exist: {project_dir}")
        dir_source = "explicit"
    else:
        project_dir, dir_source = await detect_active_project_dir()

    agent_name, binary = resolve_coding_agent(agent)
    cmd = build_coding_command(agent_name, binary, task, mode=mode)
    norm_mode = mode.strip().lower()

    short_task = " ".join(task.strip().split())[:72]
    await _emit_osd(f"Handoff → {agent_name} ({project_dir.name}): {short_task}")

    if norm_mode == "interactive":
        proc = subprocess.Popen(
            cmd,
            cwd=str(project_dir),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )
        return {
            "agent": agent_name,
            "mode": "interactive",
            "directory": str(project_dir),
            "directory_source": dir_source,
            "pid": proc.pid,
            "status": "launched",
        }

    clamped_timeout = max(5.0, min(600.0, float(timeout_seconds)))
    rc, stdout, stderr = await run_subprocess(cmd, cwd=str(project_dir), timeout=clamped_timeout)
    if rc != 0:
        await _emit_osd(f"Coding task failed ({agent_name}, exit {rc})")
        raise RuntimeError(stderr or stdout or f"{agent_name} exited with code {rc}")

    await _emit_osd(f"Coding task finished ({agent_name} in {project_dir.name})")
    return {
        "agent": agent_name,
        "mode": "print",
        "directory": str(project_dir),
        "directory_source": dir_source,
        "exit_code": rc,
        "output": stdout[:_MAX_OUTPUT_CHARS],
        "truncated": len(stdout) > _MAX_OUTPUT_CHARS,
    }


def register_coding_tools(registry: ToolRegistry) -> None:
    """Register guarded developer coding-agent handoff tools."""
    registry.register(
        name="handoff_coding_task",
        description=(
            "Hand off a software engineering, debugging, refactoring, git, or repository task directly to a local AI "
            "coding agent (omarchy agent, Claude Code, Codex, OpenCode, Gemini CLI, or agy) in the active project "
            "directory instead of manipulating an editor with mouse clicks. Requires local confirmation in standard mode."
        ),
        parameters={
            "type": "object",
            "properties": {
                "task": {
                    "type": "string",
                    "description": "Clear natural-language coding or repository instruction to hand off.",
                },
                "agent": {
                    "type": "string",
                    "enum": ["auto", *SUPPORTED_CODING_AGENTS],
                    "description": "Coding agent CLI to use (default 'auto' picks omarchy agent / claude / codex / opencode / gemini / agy).",
                },
                "directory": {
                    "type": "string",
                    "description": "Optional target project directory path. If omitted, automatically detects the active terminal/git project on Hyprland.",
                },
                "mode": {
                    "type": "string",
                    "enum": ["interactive", "print"],
                    "description": "'interactive' (default) opens the coding agent in a terminal window; 'print' runs non-interactively and returns output.",
                },
                "timeout_seconds": {
                    "type": "number",
                    "description": "Timeout in seconds for 'print' mode (default 120, max 600).",
                },
            },
            "required": ["task"],
        },
        handler=handoff_coding_task,
        risk=ToolRisk.DESTRUCTIVE,
        category="coding",
    )
