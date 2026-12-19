"""Guarded coding-agent handoff tool for delegating repository tasks to local AI coding CLIs."""

from __future__ import annotations

import asyncio
import contextlib
import os
import shutil
import subprocess
import threading
from collections import deque
from pathlib import Path
from typing import Any

from omadive.tools.hyprland import hyprctl_json
from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess

# Direct CLIs come first in `auto` order so default handoffs preserve each CLI's normal
# interactive permission prompts. `omarchy` (`omarchy agent prompt`) is explicitly opt-in
# or last-resort fallback because Omarchy's launcher enables auto-approve flags.
SUPPORTED_CODING_AGENTS: tuple[str, ...] = (
    "claude",
    "codex",
    "opencode",
    "gemini",
    "agy",
    "omarchy",
)

PRINT_CAPABLE_AGENTS: tuple[str, ...] = (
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
_INTERACTIVE_HEALTH_DELAY = 0.25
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
    """Inspect a window PID and its foreground child processes to find the active project directory.

    Raises ``ValueError`` if a single-process terminal (shared PID across multiple windows/tabs)
    contains children in multiple distinct git repositories, so Omadive never picks an arbitrary repo.
    """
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

    ordered_by_depth.sort(key=lambda pair: pair[0], reverse=True)
    home = Path.home().resolve()
    git_roots: list[Path] = []
    non_home_dirs: list[Path] = []

    for _depth, candidate_pid in ordered_by_depth:
        cwd = _read_proc_cwd(candidate_pid, proc_root=proc_root)
        if cwd is None:
            continue
        resolved = cwd.resolve()
        if git_root := _find_git_root(resolved):
            if git_root not in git_roots:
                git_roots.append(git_root)
        elif resolved != home and resolved != Path("/"):
            if resolved not in non_home_dirs:
                non_home_dirs.append(resolved)

    if len(git_roots) > 1:
        names = ", ".join(str(p) for p in git_roots[:4])
        raise ValueError(
            f"Multiple active git repositories detected in this terminal process ({names}). "
            "Specify 'directory' explicitly."
        )
    if len(git_roots) == 1:
        return git_roots[0]
    if len(non_home_dirs) == 1:
        return non_home_dirs[0]
    if len(non_home_dirs) > 1:
        names = ", ".join(str(p) for p in non_home_dirs[:4])
        raise ValueError(
            f"Multiple active directories detected in this terminal process ({names}). "
            "Specify 'directory' explicitly."
        )
    return None


async def detect_active_project_dir(*, proc_root: Path = Path("/proc")) -> tuple[Path, str]:
    """Detect the active project directory from Hyprland's active window or a terminal on the SAME workspace.

    Never falls back to unrelated workspaces or `$HOME` — raises ``ValueError`` if no unambiguous
    project directory can be identified so the user or caller must pass ``directory`` explicitly.
    """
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

    # Only inspect terminals on the SAME active workspace (never jump to unrelated workspaces)
    if active_ws_id is not None:
        try:
            clients = await hyprctl_json("clients") or []
        except Exception:
            clients = []

        if isinstance(clients, list):
            same_ws_terminals = [
                c
                for c in clients
                if isinstance(c, dict)
                and str(c.get("class", "")).lower() in _TERMINAL_CLASSES
                and (c.get("workspace") or {}).get("id") == active_ws_id
                and isinstance(c.get("pid"), int)
                and c["pid"] > 0
            ]
            found: list[tuple[Path, str]] = []
            seen_paths: set[Path] = set()
            for client in same_ws_terminals:
                detected = detect_pid_project_dir(int(client["pid"]), proc_root=proc_root)
                if detected is not None and detected not in seen_paths:
                    seen_paths.add(detected)
                    found.append((detected, f"terminal_window:{client.get('class', 'terminal')}"))
            if len(found) == 1:
                return found[0]
            if len(found) > 1:
                names = ", ".join(str(p) for p, _ in found[:4])
                raise ValueError(
                    f"Multiple project terminals are open on workspace {active_ws_id} ({names}). "
                    "Specify 'directory' explicitly."
                )

    raise ValueError(
        "Could not detect an active project directory on the current workspace. "
        "Focus a project terminal or specify 'directory' explicitly."
    )


def resolve_coding_agent(preferred: str | None = None, *, mode: str = "interactive") -> tuple[str, str]:
    """Resolve an allowlisted coding agent name to `(agent_name, binary_path)`."""
    norm_mode = mode.strip().lower()
    if norm_mode not in {"interactive", "print"}:
        raise ValueError("mode must be 'interactive' or 'print'.")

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
                f"Unsupported coding agent '{raw}'. "
                f"Allowed agents: auto, {', '.join(SUPPORTED_CODING_AGENTS)}."
            )
        if norm_mode == "print" and norm not in PRINT_CAPABLE_AGENTS:
            raise ValueError(
                f"Coding agent '{norm}' only supports mode='interactive'. "
                f"Use one of {', '.join(PRINT_CAPABLE_AGENTS)} for mode='print'."
            )
        binary = shutil.which(norm)
        if not binary:
            raise RuntimeError(f"Coding agent '{norm}' was not found on PATH.")
        return norm, binary

    candidates = PRINT_CAPABLE_AGENTS if norm_mode == "print" else SUPPORTED_CODING_AGENTS
    for candidate in candidates:
        if binary := shutil.which(candidate):
            return candidate, binary

    raise RuntimeError(
        f"No supported coding agent CLI found on PATH for mode='{norm_mode}' "
        f"(checked: {', '.join(candidates)})."
    )


async def resolve_handoff_target(
    *,
    agent: str = "auto",
    directory: str | None = None,
    mode: str = "interactive",
    proc_root: Path = Path("/proc"),
) -> tuple[str, str, Path, str]:
    """Resolve `(agent_name, binary, project_dir, dir_source)` BEFORE confirmation so the gate pins the exact target."""
    if directory is not None and directory.strip():
        if "\x00" in directory:
            raise ValueError("Directory path must not contain null bytes.")
        project_dir = Path(directory.strip()).expanduser().resolve()
        if not project_dir.is_dir():
            raise ValueError(f"Target project directory does not exist: {project_dir}")
        dir_source = "explicit"
    else:
        project_dir, dir_source = await detect_active_project_dir(proc_root=proc_root)

    agent_name, binary = resolve_coding_agent(agent, mode=mode)
    return agent_name, binary, project_dir, dir_source


def _agent_interactive_argv(agent_name: str, binary: str, clean_task: str) -> list[str]:
    """Return the per-agent interactive invocation that prevents subcommand or flag misparsing."""
    if agent_name == "claude":
        return [binary, "--", clean_task]
    if agent_name == "codex":
        return [binary, "--", clean_task]
    if agent_name == "opencode":
        return [binary, "--prompt", clean_task]
    if agent_name == "gemini":
        return [binary, "-i", clean_task]
    if agent_name == "agy":
        return [binary, "--prompt-interactive", clean_task]
    if agent_name == "omarchy":
        return [binary, "agent", "prompt", clean_task]
    raise ValueError(f"Unsupported coding agent '{agent_name}'.")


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
    # Guard against leading '-' even for flags that accept arbitrary text values
    if clean_task.startswith("-"):
        clean_task = f"Task: {clean_task}"

    norm_mode = mode.strip().lower()
    if norm_mode not in {"interactive", "print"}:
        raise ValueError("mode must be 'interactive' or 'print'.")

    if norm_mode == "interactive":
        agent_argv = _agent_interactive_argv(agent_name, binary, clean_task)
        if agent_name == "omarchy":
            # `omarchy agent prompt` natively opens a terminal window
            return agent_argv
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
            return [term, *agent_argv]
        if term_base in {"ghostty", "alacritty", "foot"}:
            return [term, "-e", *agent_argv]
        if term_base == "wezterm":
            return [term, "start", "--", *agent_argv]
        return [term, *agent_argv]

    # Non-interactive print/headless mode
    if agent_name == "claude":
        return [binary, "-p", "--", clean_task]
    if agent_name == "codex":
        return [binary, "exec", "--", clean_task]
    if agent_name == "opencode":
        return [binary, "run", "--", clean_task]
    if agent_name == "gemini":
        return [binary, "-p", clean_task]
    if agent_name == "agy":
        return [binary, "--print", clean_task]
    raise ValueError(
        f"Coding agent '{agent_name}' only supports mode='interactive'. "
        f"Use one of {', '.join(PRINT_CAPABLE_AGENTS)} for mode='print'."
    )


async def _emit_osd(message: str) -> None:
    omarchy_bin = shutil.which("omarchy")
    if not omarchy_bin:
        return
    with contextlib.suppress(Exception):
        proc = await asyncio.create_subprocess_exec(
            omarchy_bin,
            "osd",
            "-i",
            "󰚩",
            "-m",
            message[:120],
            stdin=asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        await asyncio.wait_for(proc.wait(), timeout=2.0)


def _reap_popen_in_background(proc: subprocess.Popen[bytes]) -> None:
    """Reap a detached interactive child in a daemon thread (zero zombies in daemon, zero loop warnings in CLI)."""
    def _wait() -> None:
        with contextlib.suppress(Exception):
            proc.wait()

    threading.Thread(target=_wait, name=f"omadive-reap-{proc.pid}", daemon=True).start()


async def handoff_coding_task(
    task: str,
    *,
    agent: str = "auto",
    directory: str | None = None,
    mode: str = "interactive",
    timeout_seconds: float = 120.0,
) -> dict[str, Any]:
    """Hand off a coding or repository task to a local AI coding agent."""
    agent_name, binary, project_dir, dir_source = await resolve_handoff_target(
        agent=agent,
        directory=directory,
        mode=mode,
    )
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
            stderr=subprocess.PIPE,
            start_new_session=True,
        )
        # Brief health check so immediate launch failures (missing agent, bad terminal, config error) surface cleanly
        deadline = asyncio.get_running_loop().time() + _INTERACTIVE_HEALTH_DELAY
        rc = proc.poll()
        while rc is None and asyncio.get_running_loop().time() < deadline:
            await asyncio.sleep(0.025)
            rc = proc.poll()

        if rc is None:
            if proc.stderr is not None:
                with contextlib.suppress(OSError):
                    proc.stderr.close()
            _reap_popen_in_background(proc)
            return {
                "agent": agent_name,
                "mode": "interactive",
                "directory": str(project_dir),
                "directory_source": dir_source,
                "pid": proc.pid,
                "status": "launched",
            }

        stderr_text = ""
        if proc.stderr is not None:
            try:
                stderr_text = proc.stderr.read().decode("utf-8", errors="replace").strip()[:_MAX_OUTPUT_CHARS]
            finally:
                with contextlib.suppress(OSError):
                    proc.stderr.close()
        if rc != 0:
            await _emit_osd(f"Handoff failed ({agent_name}, exit {rc})")
            raise RuntimeError(stderr_text or f"{agent_name} launcher exited immediately with code {rc}")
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
        err_msg = (stderr or stdout or f"{agent_name} exited with code {rc}")[:_MAX_OUTPUT_CHARS]
        raise RuntimeError(err_msg)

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
            "coding agent (Claude Code, Codex, OpenCode, Gemini CLI, agy, or omarchy agent) in the active project "
            "directory instead of manipulating an editor with mouse clicks. Requires local confirmation in standard "
            "mode; target directory and resolved agent are pinned before approval. Note: explicit agent='omarchy' "
            "uses Omarchy's default agent launcher (which enables auto-approve flags) and supports interactive mode only."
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
                    "description": (
                        "Coding agent CLI to use (default 'auto' prefers direct CLIs claude/codex/opencode/gemini/agy "
                        "with normal interactive permissions before falling back to omarchy)."
                    ),
                },
                "directory": {
                    "type": "string",
                    "description": "Optional target project directory path. If omitted, detects the unambiguous active project on the current Hyprland workspace.",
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
