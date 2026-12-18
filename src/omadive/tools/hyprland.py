"""Hyprland window, workspace, monitor, and application control tools via hyprctl (Lua API / 0.55+)."""

from __future__ import annotations

import asyncio
import json
import re
import shlex
import shutil
from typing import Any

from omadive.tools.desktop_apps import lookup_desktop_app
from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess

_SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r]")
_SAFE_EXEC_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._@+-]*$")
_BLOCKED_APP_EXECUTABLES: frozenset[str] = frozenset(
    {
        "sh",
        "bash",
        "zsh",
        "fish",
        "dash",
        "ksh",
        "csh",
        "tcsh",
        "python",
        "python3",
        "perl",
        "ruby",
        "node",
        "bun",
        "php",
        "env",
        "xargs",
        "eval",
        "exec",
        "sudo",
        "doas",
        "pkexec",
        "su",
        "omadive",
        "hyprctl",
        "omarchy",
        "kill",
        "pkill",
        "killall",
        "rm",
        "dd",
        "mkfs",
        "curl",
        "wget",
        "nc",
        "ncat",
        "socat",
        "systemd-run",
        "setsid",
        "nohup",
        "poweroff",
        "reboot",
        "shutdown",
        "halt",
        "systemctl",
    }
)

# Friendly aliases for common voice requests on Omarchy / Linux desktops.
APP_ALIASES: dict[str, list[str]] = {
    "terminal": ["xdg-terminal-exec", "ghostty", "alacritty", "kitty", "foot", "wezterm"],
    "browser": ["omarchy-launch-browser", "chromium", "google-chrome-stable", "firefox", "brave", "zen-browser"],
    "chrome": ["google-chrome-stable", "chromium"],
    "google chrome": ["google-chrome-stable", "chromium"],
    "files": ["nautilus", "thunar", "dolphin", "pcmanfm", "yazi"],
    "file manager": ["nautilus", "thunar", "dolphin", "pcmanfm"],
    "dateimanager": ["nautilus", "thunar", "dolphin", "pcmanfm"],
    "editor": ["nvim", "code", "zed", "cursor", "gedit"],
    "vs code": ["code"],
    "vscode": ["code"],
    "calculator": ["omacalc", "gnome-calculator", "qalculate-gtk", "kcalc"],
    "rechner": ["omacalc", "gnome-calculator", "qalculate-gtk", "kcalc"],
    "taschenrechner": ["omacalc", "gnome-calculator", "qalculate-gtk", "kcalc"],
    "music": ["spotify", "amberol", "rhythmbox"],
    "musik": ["spotify", "amberol", "rhythmbox"],
    "settings": ["omarchy-menu", "gnome-control-center"],
    "einstellungen": ["omarchy-menu", "gnome-control-center"],
}

DIRECTION_MAP: dict[str, str] = {
    "left": "left",
    "links": "left",
    "l": "left",
    "right": "right",
    "rechts": "right",
    "r": "right",
    "up": "up",
    "oben": "up",
    "hoch": "up",
    "u": "up",
    "down": "down",
    "unten": "down",
    "runter": "down",
    "d": "down",
}


def lua_str(value: str) -> str:
    """Escape a Python string as a double-quoted Lua string literal."""
    escaped = (
        value.replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )
    return f'"{escaped}"'


def lua_value(value: Any) -> str:
    """Serialize a primitive Python value into a Lua literal."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    return lua_str(str(value))


def lua_table(fields: dict[str, Any]) -> str:
    """Serialize a dictionary of non-None entries into a Lua table expression."""
    parts = [f"{k} = {lua_value(v)}" for k, v in fields.items() if v is not None]
    return "{ " + ", ".join(parts) + " }"


async def hyprctl_json(*args: str) -> Any:
    """Execute a hyprctl -j query and decode the JSON output."""
    rc, stdout, stderr = await run_subprocess(["hyprctl", "-j", *args])
    if rc != 0:
        raise RuntimeError(stderr or stdout or f"hyprctl -j {' '.join(args)} failed with code {rc}")
    if not stdout:
        return None
    return json.loads(stdout)


async def hyprctl_dispatch_lua(lua_expr: str) -> str:
    """Execute a Hyprland Lua dispatcher via `hyprctl dispatch <hl.dsp...>`."""
    rc, stdout, stderr = await run_subprocess(["hyprctl", "dispatch", lua_expr])
    combined_err = stderr or stdout
    if rc != 0 or stdout.lower().startswith("error:"):
        raise RuntimeError(combined_err or f"hyprctl dispatch {lua_expr} failed with code {rc}")
    return stdout or "ok"


def _compact_window(win: dict[str, Any]) -> dict[str, Any]:
    workspace = win.get("workspace") or {}
    return {
        "address": win.get("address", ""),
        "class": win.get("class", ""),
        "title": win.get("title", ""),
        "workspace_id": workspace.get("id"),
        "workspace_name": workspace.get("name", ""),
        "floating": bool(win.get("floating", False)),
        "fullscreen": int(win.get("fullscreen", 0) or 0),
        "pinned": bool(win.get("pinned", False)),
        "at": win.get("at", []),
        "size": win.get("size", []),
        "monitor": win.get("monitor"),
    }


def _find_matching_window(
    clients: list[dict[str, Any]],
    *,
    address: str | None = None,
    query: str | None = None,
) -> dict[str, Any] | None:
    if address:
        norm = address.strip().lower()
        for client in clients:
            if str(client.get("address", "")).lower() == norm:
                return client
    if query:
        needle = query.strip().lower()
        for client in clients:
            if str(client.get("class", "")).lower() == needle:
                return client
        for client in clients:
            if needle in str(client.get("class", "")).lower():
                return client
        for client in clients:
            if needle in str(client.get("title", "")).lower():
                return client
    return None


def _resolve_app_command(app: str) -> str:
    raw = app.strip()
    if not raw:
        raise ValueError("Application name or command must not be empty.")
    if _SHELL_META_RE.search(raw):
        raise ValueError(
            "Refused to launch application containing shell metacharacters. "
            "Pass a single application name (e.g. 'firefox', 'obsidian', 'terminal')."
        )
    lower = raw.lower()
    if lower in APP_ALIASES:
        for candidate in APP_ALIASES[lower]:
            if shutil.which(candidate):
                return candidate
        return APP_ALIASES[lower][0]
    if desktop_cmd := lookup_desktop_app(raw, blocked_executables=_BLOCKED_APP_EXECUTABLES):
        return desktop_cmd
    try:
        parts = shlex.split(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid application name: {exc}") from exc
    if len(parts) != 1:
        raise ValueError(
            "open_app only accepts a single application name (no shell commands or arguments)."
        )
    executable = parts[0]
    if not _SAFE_EXEC_NAME_RE.match(executable):
        raise ValueError(
            f"Refused to launch unsafe application identifier '{executable}'. "
            "Pass a plain executable name without paths or special characters."
        )
    if executable.lower() in _BLOCKED_APP_EXECUTABLES:
        raise ValueError(f"Refused to launch blocked system/shell executable '{executable}' via open_app.")
    return executable


async def get_desktop_state() -> dict[str, Any]:
    """Return a compact snapshot of active window, windows, workspaces, and monitors."""
    active_raw = await hyprctl_json("activewindow")
    clients_raw = await hyprctl_json("clients") or []
    workspaces_raw = await hyprctl_json("workspaces") or []
    active_ws_raw = await hyprctl_json("activeworkspace")
    monitors_raw = await hyprctl_json("monitors") or []

    return {
        "active_workspace": {
            "id": active_ws_raw.get("id") if isinstance(active_ws_raw, dict) else None,
            "name": active_ws_raw.get("name", "") if isinstance(active_ws_raw, dict) else "",
        },
        "active_window": _compact_window(active_raw) if isinstance(active_raw, dict) and active_raw.get("address") else None,
        "windows": [_compact_window(c) for c in clients_raw],
        "workspaces": [
            {
                "id": ws.get("id"),
                "name": ws.get("name", ""),
                "monitor": ws.get("monitor", ""),
                "windows": ws.get("windows", 0),
            }
            for ws in workspaces_raw
        ],
        "monitors": [
            {
                "id": m.get("id"),
                "name": m.get("name", ""),
                "width": m.get("width"),
                "height": m.get("height"),
                "active_workspace_id": (m.get("activeWorkspace") or {}).get("id"),
                "focused": bool(m.get("focused", False)),
            }
            for m in monitors_raw
        ],
    }


async def list_windows(workspace: int | None = None, query: str | None = None) -> dict[str, Any]:
    clients_raw = await hyprctl_json("clients") or []
    windows = [_compact_window(c) for c in clients_raw]
    if workspace is not None:
        windows = [w for w in windows if w["workspace_id"] == workspace]
    if query:
        needle = query.strip().lower()
        windows = [
            w for w in windows
            if needle in w["class"].lower() or needle in w["title"].lower()
        ]
    return {"count": len(windows), "windows": windows}


async def list_workspaces() -> dict[str, Any]:
    workspaces_raw = await hyprctl_json("workspaces") or []
    active_ws = await hyprctl_json("activeworkspace") or {}
    return {
        "active_workspace_id": active_ws.get("id"),
        "workspaces": [
            {
                "id": ws.get("id"),
                "name": ws.get("name", ""),
                "monitor": ws.get("monitor", ""),
                "windows": ws.get("windows", 0),
            }
            for ws in sorted(workspaces_raw, key=lambda w: w.get("id", 0))
        ],
    }


async def list_monitors() -> dict[str, Any]:
    monitors_raw = await hyprctl_json("monitors") or []
    return {
        "monitors": [
            {
                "id": m.get("id"),
                "name": m.get("name", ""),
                "width": m.get("width"),
                "height": m.get("height"),
                "scale": m.get("scale"),
                "focused": bool(m.get("focused", False)),
                "active_workspace_id": (m.get("activeWorkspace") or {}).get("id"),
            }
            for m in monitors_raw
        ]
    }


async def open_app(app: str, workspace: int | None = None, follow: bool = True) -> dict[str, Any]:
    command = _resolve_app_command(app)
    if workspace is None:
        expr = f"hl.dsp.exec_cmd({lua_str(command)})"
        output = await hyprctl_dispatch_lua(expr)
        return {"launched": command, "workspace": None, "hyprctl": output}

    target_ws = str(workspace)

    if follow:
        # Switch to the target workspace before launching so wrapper scripts
        # (like omarchy-launch-browser) and single-instance apps (Chromium/Firefox)
        # always open their new window directly on the target workspace.
        await hyprctl_dispatch_lua(f"hl.dsp.focus({lua_table({'workspace': target_ws})})")
        expr = f"hl.dsp.exec_cmd({lua_str(command)}, {lua_table({'workspace': target_ws})})"
        output = await hyprctl_dispatch_lua(expr)
        return {"launched": command, "workspace": workspace, "follow": True, "hyprctl": output}

    # Silent launch on another workspace: track existing windows so single-instance
    # apps that ignore PID-scoped exec rules are still moved cleanly to target_ws.
    before_clients = await hyprctl_json("clients") or []
    before_addrs = {str(c.get("address", "")) for c in before_clients}

    expr = f"hl.dsp.exec_cmd({lua_str(command)}, {lua_table({'workspace': f'{target_ws} silent'})})"
    output = await hyprctl_dispatch_lua(expr)

    relocated_addr: str | None = None
    for _ in range(15):
        await asyncio.sleep(0.15)
        after_clients = await hyprctl_json("clients") or []
        new_windows = [c for c in after_clients if str(c.get("address", "")) not in before_addrs]
        if new_windows:
            newest = new_windows[-1]
            ws_id = (newest.get("workspace") or {}).get("id")
            if ws_id != workspace and newest.get("address"):
                addr = str(newest["address"])
                move_expr = (
                    f"hl.dsp.window.move("
                    f"{lua_table({'workspace': target_ws, 'follow': False, 'window': f'address:{addr}'})})"
                )
                await hyprctl_dispatch_lua(move_expr)
                relocated_addr = addr
            break

    return {
        "launched": command,
        "workspace": workspace,
        "follow": False,
        "relocated_window": relocated_addr,
        "hyprctl": output,
    }


async def switch_workspace(target: str | int) -> dict[str, Any]:
    raw = str(target).strip().lower()
    mapping = {
        "next": "e+1",
        "weiter": "e+1",
        "previous": "e-1",
        "prev": "e-1",
        "zurück": "e-1",
        "empty": "empty",
        "leer": "empty",
    }
    ws_arg = mapping.get(raw, str(target).strip())
    expr = f"hl.dsp.focus({lua_table({'workspace': ws_arg})})"
    output = await hyprctl_dispatch_lua(expr)
    return {"workspace": ws_arg, "hyprctl": output}


async def focus_window(
    *,
    address: str | None = None,
    query: str | None = None,
    direction: str | None = None,
) -> dict[str, Any]:
    if direction:
        dir_name = DIRECTION_MAP.get(direction.strip().lower())
        if not dir_name:
            raise ValueError(f"Unsupported direction: {direction}")
        expr = f"hl.dsp.focus({lua_table({'direction': dir_name})})"
        output = await hyprctl_dispatch_lua(expr)
        return {"direction": dir_name, "hyprctl": output}

    if not address and not query:
        raise ValueError("Provide either 'address', 'query', or 'direction'.")

    clients = await hyprctl_json("clients") or []
    match = _find_matching_window(clients, address=address, query=query)
    if not match:
        raise RuntimeError(f"No matching window found for address={address!r}, query={query!r}")

    target_addr = match["address"]
    expr = f"hl.dsp.focus({lua_table({'window': f'address:{target_addr}'})})"
    output = await hyprctl_dispatch_lua(expr)
    return {"focused": _compact_window(match), "hyprctl": output}


async def move_window_to_workspace(
    workspace: str | int,
    *,
    address: str | None = None,
    query: str | None = None,
    follow: bool = True,
) -> dict[str, Any]:
    target_ws = str(workspace).strip()
    if target_ws.lower() in {"empty", "leer"}:
        target_ws = "empty"

    opts: dict[str, Any] = {"workspace": target_ws, "follow": follow}

    if address or query:
        clients = await hyprctl_json("clients") or []
        match = _find_matching_window(clients, address=address, query=query)
        if not match:
            raise RuntimeError(f"No matching window found for address={address!r}, query={query!r}")
        opts["window"] = f"address:{match['address']}"
        expr = f"hl.dsp.window.move({lua_table(opts)})"
        output = await hyprctl_dispatch_lua(expr)
        return {"moved": _compact_window(match), "workspace": target_ws, "follow": follow, "hyprctl": output}

    expr = f"hl.dsp.window.move({lua_table(opts)})"
    output = await hyprctl_dispatch_lua(expr)
    return {"moved": "active_window", "workspace": target_ws, "follow": follow, "hyprctl": output}


async def resize_window(
    *,
    dx: int | None = None,
    dy: int | None = None,
    preset: str | None = None,
    step: int = 120,
    address: str | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    if preset:
        preset_norm = preset.strip().lower()
        presets: dict[str, tuple[int, int]] = {
            "larger": (step, step),
            "bigger": (step, step),
            "größer": (step, step),
            "smaller": (-step, -step),
            "kleiner": (-step, -step),
            "wider": (step, 0),
            "breiter": (step, 0),
            "narrower": (-step, 0),
            "schmaler": (-step, 0),
            "taller": (0, step),
            "höher": (0, step),
            "shorter": (0, -step),
            "flacher": (0, -step),
        }
        if preset_norm not in presets:
            raise ValueError(f"Unknown resize preset: {preset}")
        dx, dy = presets[preset_norm]

    if dx is None and dy is None:
        raise ValueError("Provide either 'preset' or 'dx'/'dy' pixel deltas.")

    delta_x = int(dx or 0)
    delta_y = int(dy or 0)
    opts: dict[str, Any] = {"x": delta_x, "y": delta_y, "relative": True}

    if address or query:
        clients = await hyprctl_json("clients") or []
        match = _find_matching_window(clients, address=address, query=query)
        if not match:
            raise RuntimeError(f"No matching window found for address={address!r}, query={query!r}")
        opts["window"] = f"address:{match['address']}"
        expr = f"hl.dsp.window.resize({lua_table(opts)})"
        output = await hyprctl_dispatch_lua(expr)
        return {"window": _compact_window(match), "dx": delta_x, "dy": delta_y, "hyprctl": output}

    expr = f"hl.dsp.window.resize({lua_table(opts)})"
    output = await hyprctl_dispatch_lua(expr)
    return {"window": "active_window", "dx": delta_x, "dy": delta_y, "hyprctl": output}


async def move_window_direction(direction: str, swap: bool = False) -> dict[str, Any]:
    dir_name = DIRECTION_MAP.get(direction.strip().lower())
    if not dir_name:
        raise ValueError(f"Unsupported direction: {direction}")
    method = "swap" if swap else "move"
    expr = f"hl.dsp.window.{method}({lua_table({'direction': dir_name})})"
    output = await hyprctl_dispatch_lua(expr)
    return {"action": method, "direction": dir_name, "hyprctl": output}


async def toggle_floating(center: bool = True) -> dict[str, Any]:
    output = await hyprctl_dispatch_lua('hl.dsp.window.float({ action = "toggle" })')
    center_out = None
    if center:
        active = await hyprctl_json("activewindow")
        if isinstance(active, dict) and active.get("floating"):
            center_out = await hyprctl_dispatch_lua("hl.dsp.window.center()")
    return {"hyprctl": output, "centered": center_out is not None}


async def toggle_fullscreen(mode: str = "full") -> dict[str, Any]:
    mode_norm = mode.strip().lower()
    lua_mode = "maximize" if mode_norm in {"maximize", "max", "1"} else "fullscreen"
    expr = f"hl.dsp.window.fullscreen({lua_table({'mode': lua_mode, 'action': 'toggle'})})"
    output = await hyprctl_dispatch_lua(expr)
    return {"mode": lua_mode, "hyprctl": output}


async def toggle_split() -> dict[str, Any]:
    output = await hyprctl_dispatch_lua('hl.dsp.layout("togglesplit")')
    return {"hyprctl": output}


async def pin_window() -> dict[str, Any]:
    output = await hyprctl_dispatch_lua("hl.dsp.window.pin()")
    return {"hyprctl": output}


async def close_window(
    *,
    address: str | None = None,
    query: str | None = None,
) -> dict[str, Any]:
    if address or query:
        clients = await hyprctl_json("clients") or []
        match = _find_matching_window(clients, address=address, query=query)
        if not match:
            raise RuntimeError(f"No matching window found for address={address!r}, query={query!r}")
        addr = match["address"]
        expr = f"hl.dsp.window.close({lua_table({'window': f'address:{addr}'})})"
        output = await hyprctl_dispatch_lua(expr)
        return {"closed": _compact_window(match), "hyprctl": output}

    output = await hyprctl_dispatch_lua("hl.dsp.window.close()")
    return {"closed": "active_window", "hyprctl": output}


def register_hyprland_tools(registry: ToolRegistry) -> None:
    """Register all Hyprland desktop/window control tools."""
    registry.register(
        name="get_desktop_state",
        description="Get a full snapshot of the current Hyprland desktop: active window, open windows, workspaces, and monitors.",
        parameters={"type": "object", "properties": {}},
        handler=get_desktop_state,
        risk=ToolRisk.READ,
        category="hyprland",
    )
    registry.register(
        name="list_windows",
        description="List open windows in Hyprland, optionally filtered by workspace ID or a class/title search query.",
        parameters={
            "type": "object",
            "properties": {
                "workspace": {"type": "integer", "description": "Optional workspace ID filter."},
                "query": {"type": "string", "description": "Optional substring filter on window class or title."},
            },
        },
        handler=list_windows,
        risk=ToolRisk.READ,
        category="hyprland",
    )
    registry.register(
        name="list_workspaces",
        description="List all Hyprland workspaces and the currently active workspace ID.",
        parameters={"type": "object", "properties": {}},
        handler=list_workspaces,
        risk=ToolRisk.READ,
        category="hyprland",
    )
    registry.register(
        name="list_monitors",
        description="List connected monitors, resolutions, and their active workspaces.",
        parameters={"type": "object", "properties": {}},
        handler=list_monitors,
        risk=ToolRisk.READ,
        category="hyprland",
    )
    registry.register(
        name="open_app",
        description=(
            "Launch a desktop application on Hyprland by friendly alias or single executable name "
            "(e.g., 'browser', 'terminal', 'files', 'firefox', 'alacritty', 'spotify', 'code'). "
            "Arguments and shell commands are not permitted."
        ),
        parameters={
            "type": "object",
            "properties": {
                "app": {"type": "string", "description": "Friendly app alias or single executable name (no arguments)."},
                "workspace": {"type": "integer", "description": "Optional target workspace ID to launch the app on."},
                "follow": {
                    "type": "boolean",
                    "description": "If true (default) and workspace is set, switch to that workspace when opening; if false, launch silently.",
                },
            },
            "required": ["app"],
        },
        handler=open_app,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="switch_workspace",
        description="Switch to a Hyprland workspace by number (e.g. 1-10), or 'next', 'previous', 'empty'.",
        parameters={
            "type": "object",
            "properties": {
                "target": {
                    "type": "string",
                    "description": "Workspace number (e.g. '2'), 'next', 'previous', or 'empty'.",
                },
            },
            "required": ["target"],
        },
        handler=switch_workspace,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="focus_window",
        description="Focus a specific window by address or class/title query, or move focus in a direction (left, right, up, down).",
        parameters={
            "type": "object",
            "properties": {
                "address": {"type": "string", "description": "Exact Hyprland window address (e.g. '0x55a...')."},
                "query": {"type": "string", "description": "App class or window title substring (e.g. 'firefox', 'terminal')."},
                "direction": {
                    "type": "string",
                    "enum": ["left", "right", "up", "down"],
                    "description": "Move focus relative to the current window.",
                },
            },
        },
        handler=focus_window,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="move_window_to_workspace",
        description="Move the active window (or a window matched by address/query) to another workspace.",
        parameters={
            "type": "object",
            "properties": {
                "workspace": {
                    "type": "string",
                    "description": "Target workspace number (e.g. '3') or 'empty'.",
                },
                "address": {"type": "string", "description": "Optional exact window address."},
                "query": {"type": "string", "description": "Optional window class or title substring."},
                "follow": {
                    "type": "boolean",
                    "description": "If true (default), also switch view to the target workspace; if false, move silently.",
                },
            },
            "required": ["workspace"],
        },
        handler=move_window_to_workspace,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="resize_window",
        description="Resize the active window (or a matched window) using a preset ('larger', 'smaller', 'wider', 'narrower', 'taller', 'shorter') or pixel deltas dx/dy.",
        parameters={
            "type": "object",
            "properties": {
                "preset": {
                    "type": "string",
                    "enum": ["larger", "smaller", "wider", "narrower", "taller", "shorter"],
                    "description": "Intuitive resize preset.",
                },
                "step": {"type": "integer", "description": "Pixel step size for presets (default 120)."},
                "dx": {"type": "integer", "description": "Horizontal pixel change (positive=wider, negative=narrower)."},
                "dy": {"type": "integer", "description": "Vertical pixel change (positive=taller, negative=shorter)."},
                "address": {"type": "string", "description": "Optional window address."},
                "query": {"type": "string", "description": "Optional window class/title substring."},
            },
        },
        handler=resize_window,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="move_window_direction",
        description="Move or swap the active tiled window in a direction (left, right, up, down).",
        parameters={
            "type": "object",
            "properties": {
                "direction": {"type": "string", "enum": ["left", "right", "up", "down"]},
                "swap": {"type": "boolean", "description": "If true, swap with the neighbor window instead of moving."},
            },
            "required": ["direction"],
        },
        handler=move_window_direction,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="toggle_floating",
        description="Toggle floating mode for the active window (optionally centering it when floating).",
        parameters={
            "type": "object",
            "properties": {
                "center": {"type": "boolean", "description": "Center the window after entering floating mode (default true)."},
            },
        },
        handler=toggle_floating,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="toggle_fullscreen",
        description="Toggle fullscreen or maximize mode for the active window.",
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["full", "maximize"],
                    "description": "'full' hides the bar, 'maximize' keeps the bar visible.",
                },
            },
        },
        handler=toggle_fullscreen,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="toggle_split",
        description="Toggle the split orientation (horizontal/vertical) of the active window in Hyprland dwindle layout.",
        parameters={"type": "object", "properties": {}},
        handler=toggle_split,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="pin_window",
        description="Pin or unpin the active floating window so it stays visible across all workspaces.",
        parameters={"type": "object", "properties": {}},
        handler=pin_window,
        risk=ToolRisk.ACTION,
        category="hyprland",
    )
    registry.register(
        name="close_window",
        description="Close the active window, or close a specific window matched by address or class/title query.",
        parameters={
            "type": "object",
            "properties": {
                "address": {"type": "string", "description": "Optional exact window address to close."},
                "query": {"type": "string", "description": "Optional window class or title substring to close."},
            },
        },
        handler=close_window,
        risk=ToolRisk.DESTRUCTIVE,
        category="hyprland",
    )
