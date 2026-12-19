"""Omarchy-native desktop superpowers: themes, toggles, Hyprland extras, brightness, power, reminders, and OSD."""

from __future__ import annotations

import json
from typing import Any

from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess


async def _run_omarchy(
    args: list[str],
    *,
    timeout: float = 10.0,
    capture_output: bool = True,
) -> str:
    kwargs: dict[str, Any] = {"timeout": timeout}
    if not capture_output:
        kwargs["capture_output"] = False
    rc, stdout, stderr = await run_subprocess(["omarchy", *args], **kwargs)
    if rc != 0:
        raise RuntimeError(stderr or stdout or f"omarchy {' '.join(args)} failed (exit {rc})")
    return stdout


async def list_themes() -> dict[str, Any]:
    """List installed Omarchy themes and the currently active theme."""
    raw_list = await _run_omarchy(["theme", "list"])
    themes = [line.strip() for line in raw_list.splitlines() if line.strip()]
    try:
        current = (await _run_omarchy(["theme", "current"])).strip()
    except Exception:
        current = ""
    return {"current": current, "themes": themes, "count": len(themes)}


async def set_theme(name: str) -> dict[str, Any]:
    """Apply an Omarchy theme by exact or fuzzy case-insensitive name."""
    target = name.strip()
    if not target:
        raise ValueError("Provide a theme name.")

    chosen = target
    try:
        raw_list = await _run_omarchy(["theme", "list"])
        themes = [line.strip() for line in raw_list.splitlines() if line.strip()]
        q = target.lower().replace("-", " ").replace("_", " ")
        exact = [t for t in themes if t.lower() == target.lower()]
        norm_exact = [t for t in themes if t.lower().replace("-", " ").replace("_", " ") == q]
        partial = [t for t in themes if q in t.lower().replace("-", " ").replace("_", " ")]
        if exact:
            chosen = exact[0]
        elif norm_exact:
            chosen = norm_exact[0]
        elif partial:
            chosen = partial[0]
    except Exception:
        pass

    output = await _run_omarchy(["theme", "set", chosen], timeout=15.0)
    return {"theme": chosen, "output": output}


async def _read_nightlight_status() -> dict[str, Any] | None:
    try:
        raw = await _run_omarchy(["toggle", "nightlight", "--status"], timeout=5.0)
        parsed = json.loads(raw) if raw.strip() else None
        return parsed if isinstance(parsed, dict) else None
    except Exception:
        return None


async def toggle_nightlight(state: str = "toggle") -> dict[str, Any]:
    """Toggle or set Omarchy nightlight screen temperature (toggle, on, off)."""
    norm = state.strip().lower()
    if norm not in {"toggle", "on", "off"}:
        raise ValueError("state must be one of: toggle, on, off")

    before = await _read_nightlight_status()
    if before is not None and "enabled" in before:
        currently_on = bool(before["enabled"])
        if (norm == "on" and currently_on) or (norm == "off" and not currently_on):
            return {"feature": "nightlight", "enabled": currently_on, "changed": False}

    # Avoid piping stdout/stderr because `omarchy toggle nightlight` may spawn detached `hyprsunset`.
    await _run_omarchy(["toggle", "nightlight"], capture_output=False)
    after = await _read_nightlight_status()
    result: dict[str, Any] = {"feature": "nightlight", "changed": True}
    if after is not None and "enabled" in after:
        result["enabled"] = bool(after["enabled"])
    return result


async def toggle_dnd() -> dict[str, Any]:
    """Toggle Omarchy notification silencing (Do Not Disturb)."""
    await _run_omarchy(["toggle", "notification", "silencing"], capture_output=False)
    return {
        "feature": "notification_silencing",
        "toggled": True,
        "note": "Do Not Disturb was toggled (Omarchy CLI does not report the resulting on/off state).",
    }


async def toggle_stay_awake(mode: str = "toggle") -> dict[str, Any]:
    """Control Omarchy idle behavior: toggle, stay-awake (caffeine), or allow-idle."""
    norm = mode.strip().lower()
    mapping = {
        "toggle": "toggle",
        "on": "stay-awake",
        "stay-awake": "stay-awake",
        "stay_awake": "stay-awake",
        "caffeine": "stay-awake",
        "off": "allow-idle",
        "allow-idle": "allow-idle",
        "allow_idle": "allow-idle",
    }
    arg = mapping.get(norm)
    if not arg:
        raise ValueError("mode must be one of: toggle, stay-awake, allow-idle, on, off")
    output = await _run_omarchy(["toggle", "idle", arg])
    return {"feature": "idle", "mode": arg, "output": output}


async def toggle_fullscreen_desktop(state: str = "toggle") -> dict[str, Any]:
    """Toggle Omarchy zen/fullscreen desktop mode (hides top bar and removes window gaps together)."""
    norm = state.strip().lower()
    if norm not in {"toggle", "on", "off"}:
        raise ValueError("state must be one of: toggle, on, off")
    output = await _run_omarchy(["toggle", "fullscreen", "desktop", norm])
    return {"feature": "fullscreen_desktop", "state": norm, "output": output}


async def toggle_bar(state: str = "toggle") -> dict[str, Any]:
    """Show, hide, or toggle the Omarchy top bar."""
    norm = state.strip().lower()
    # In Omarchy CLI `omarchy toggle bar on` hides the bar and `off` shows it.
    cli_map = {
        "toggle": "toggle",
        "show": "off",
        "hide": "on",
    }
    cli_arg = cli_map.get(norm)
    if not cli_arg:
        raise ValueError("state must be one of: toggle, show, hide")
    output = await _run_omarchy(["toggle", "bar", cli_arg])
    return {"feature": "bar", "state": norm, "cli_arg": cli_arg, "output": output}


async def _read_gaps_out_option() -> int | str | None:
    try:
        rc, stdout, _ = await run_subprocess(["hyprctl", "-j", "getoption", "general:gaps_out"], timeout=3.0)
        if rc != 0 or not stdout.strip():
            return None
        parsed = json.loads(stdout)
        if isinstance(parsed, dict):
            for key in ("css", "custom"):
                if key in parsed and parsed[key] is not None:
                    return str(parsed[key])
            if "int" in parsed and parsed["int"] is not None:
                return int(parsed["int"])
    except Exception:
        return None
    return None


async def toggle_window_gaps() -> dict[str, Any]:
    """Toggle Hyprland window gaps globally between zero gaps and default gaps."""
    output = await _run_omarchy(["hyprland", "window", "gaps", "toggle"])
    result: dict[str, Any] = {
        "feature": "window_gaps",
        "toggled": True,
        "output": output,
    }
    gaps_out = await _read_gaps_out_option()
    if gaps_out is not None:
        result["gaps_out"] = gaps_out
        if isinstance(gaps_out, int):
            result["gaps_enabled"] = gaps_out > 0
        else:
            nums = [int(tok) for tok in str(gaps_out).split() if tok.lstrip("-").isdigit()]
            if nums:
                result["gaps_enabled"] = any(n > 0 for n in nums)
    return result


async def toggle_window_transparency() -> dict[str, Any]:
    """Toggle transparency for the currently focused Hyprland window only."""
    output = await _run_omarchy(["hyprland", "window", "transparency", "toggle"])
    return {"feature": "window_transparency", "scope": "focused_window", "output": output}


async def cycle_workspace_layout(layout: str | None = None) -> dict[str, Any]:
    """Cycle or set the active Hyprland workspace layout (dwindle, floating, scrolling)."""
    args = ["hyprland", "workspace", "layout", "toggle"]
    if layout:
        norm = layout.strip().lower()
        if norm not in {"dwindle", "floating", "scrolling", "back"}:
            raise ValueError("layout must be one of: dwindle, floating, scrolling, back")
        args.append(norm)
    output = await _run_omarchy(args)
    return {"feature": "workspace_layout", "layout": layout or "next", "output": output}


async def set_brightness(
    *,
    percent: int | None = None,
    delta: int | None = None,
    state: str | None = None,
    monitor: str | None = None,
) -> dict[str, Any]:
    """Adjust focused display brightness via Omarchy CLI."""
    args = ["brightness", "display"]
    if monitor:
        args.extend(["--monitor", monitor.strip()])

    if state is not None:
        norm = state.strip().lower()
        if norm not in {"on", "off"}:
            raise ValueError("state must be 'on' or 'off'")
        args.append(norm)
        action_desc = norm
    elif percent is not None:
        clamped = max(1, min(100, int(percent)))
        args.append(f"{clamped}%")
        action_desc = f"{clamped}%"
    elif delta is not None:
        val = int(delta)
        step = f"+{abs(val)}%" if val >= 0 else f"{abs(val)}%-"
        args.append(step)
        action_desc = step
    else:
        raise ValueError("Provide one of 'percent', 'delta', or 'state'.")

    output = await _run_omarchy(args)
    return {"brightness": action_desc, "monitor": monitor or "focused", "output": output}


async def set_power_profile(profile: str) -> dict[str, Any]:
    """Switch Omarchy system power profile (power-saver, balanced, performance)."""
    norm = profile.strip().lower().replace("_", "-")
    aliases = {
        "saver": "power-saver",
        "powersaver": "power-saver",
        "eco": "power-saver",
        "low": "power-saver",
        "normal": "balanced",
        "default": "balanced",
        "high": "performance",
        "max": "performance",
        "turbo": "performance",
    }
    resolved = aliases.get(norm, norm)
    if resolved not in {"power-saver", "balanced", "performance"}:
        raise ValueError("profile must be one of: power-saver, balanced, performance")
    output = await _run_omarchy(["powerprofiles", "set", "autodetect", resolved])
    return {"profile": resolved, "output": output}


async def manage_reminders(
    *,
    action: str = "add",
    minutes: int | None = None,
    message: str = "",
) -> dict[str, Any]:
    """Create, list, or clear lightweight Omarchy desktop reminders."""
    act = action.strip().lower()
    if act == "list":
        raw = await _run_omarchy(["reminder", "show", "--json"])
        try:
            parsed = json.loads(raw) if raw.strip() else []
        except json.JSONDecodeError:
            parsed = raw
        return {"action": "list", "reminders": parsed}
    if act == "clear":
        output = await _run_omarchy(["reminder", "clear"])
        return {"action": "clear", "output": output}
    if act == "add":
        if minutes is None or int(minutes) <= 0:
            raise ValueError("Provide positive 'minutes' when adding a reminder.")
        args = ["reminder", str(int(minutes))]
        if message.strip():
            args.append(message.strip())
        output = await _run_omarchy(args)
        return {"action": "add", "minutes": int(minutes), "message": message.strip(), "output": output}
    raise ValueError("action must be one of: add, list, clear")


_OSD_ICON_ALIASES: dict[str, str] = {
    "dialog-warning": "󰀦",
    "dialog-error": "󰅙",
    "dialog-information": "󰋼",
    "warning": "󰀦",
    "error": "󰅙",
    "info": "󰋼",
}


async def show_osd(
    message: str,
    *,
    icon: str | None = None,
    duration_ms: int | None = None,
) -> dict[str, Any]:
    """Display a themed Omarchy Quickshell on-screen display banner."""
    args = ["osd", "-m", message.strip()]
    resolved_icon = _OSD_ICON_ALIASES.get((icon or "").strip().lower(), (icon or "").strip())
    if resolved_icon:
        args.extend(["-i", resolved_icon])
    else:
        # Provide a compact microphone glyph so `omarchy osd` doesn't fall back to its default muted-speaker icon
        args.extend(["-i", "󰍬"])
    if duration_ms is not None:
        args.extend(["-d", str(max(300, min(15000, int(duration_ms))))])
    output = await _run_omarchy(args)
    return {"message": message.strip(), "icon": resolved_icon or "󰍬", "output": output}


def register_omarchy_tools(registry: ToolRegistry) -> None:
    """Register Omarchy-native desktop tools (themes, toggles, brightness, power, reminders, OSD)."""
    registry.register(
        name="list_themes",
        description="List all installed Omarchy themes and show the currently active theme.",
        parameters={"type": "object", "properties": {}},
        handler=list_themes,
        risk=ToolRisk.READ,
        category="omarchy",
    )
    registry.register(
        name="set_theme",
        description="Switch the Omarchy desktop theme (e.g. 'Catppuccin', 'Gruvbox', 'Nord', 'Rose Pine', 'Kanagawa', 'Matte Black').",
        parameters={
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Theme name (exact or partial, case-insensitive)."},
            },
            "required": ["name"],
        },
        handler=set_theme,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_nightlight",
        description="Turn Omarchy nightlight (warm screen color temperature) on, off, or toggle it.",
        parameters={
            "type": "object",
            "properties": {
                "state": {
                    "type": "string",
                    "enum": ["toggle", "on", "off"],
                    "description": "Desired state ('on', 'off', or 'toggle').",
                },
            },
        },
        handler=toggle_nightlight,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_dnd",
        description="Toggle Omarchy Do Not Disturb (notification silencing). Note: pure toggle; current state is not queryable.",
        parameters={"type": "object", "properties": {}},
        handler=toggle_dnd,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_stay_awake",
        description="Keep the system awake (prevent idle/lock) or re-enable normal idle behavior.",
        parameters={
            "type": "object",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": ["toggle", "stay-awake", "allow-idle"],
                    "description": "Default 'toggle'. Use 'stay-awake' for caffeine mode, 'allow-idle' for normal idle.",
                },
            },
        },
        handler=toggle_stay_awake,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_fullscreen_desktop",
        description="Toggle Omarchy zen/fullscreen desktop mode (hides the top bar and removes window gaps together).",
        parameters={
            "type": "object",
            "properties": {
                "state": {"type": "string", "enum": ["toggle", "on", "off"]},
            },
        },
        handler=toggle_fullscreen_desktop,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_bar",
        description="Show, hide, or toggle visibility of the Omarchy top status bar.",
        parameters={
            "type": "object",
            "properties": {
                "state": {"type": "string", "enum": ["toggle", "show", "hide"]},
            },
        },
        handler=toggle_bar,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_window_gaps",
        description="Toggle Hyprland window gaps globally between zero gaps and default gaps.",
        parameters={"type": "object", "properties": {}},
        handler=toggle_window_gaps,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="toggle_window_transparency",
        description="Toggle transparency for the currently focused window only (does not affect other windows).",
        parameters={"type": "object", "properties": {}},
        handler=toggle_window_transparency,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="cycle_workspace_layout",
        description="Cycle or set the active Hyprland workspace layout (dwindle, floating, scrolling).",
        parameters={
            "type": "object",
            "properties": {
                "layout": {
                    "type": "string",
                    "enum": ["dwindle", "floating", "scrolling", "back"],
                    "description": "Omit to cycle to the next layout, or pick a specific layout.",
                },
            },
        },
        handler=cycle_workspace_layout,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="set_brightness",
        description="Adjust display brightness on the focused monitor (absolute percent 1-100, relative delta like +10/-10, or on/off).",
        parameters={
            "type": "object",
            "properties": {
                "percent": {"type": "integer", "description": "Absolute brightness percentage (1-100)."},
                "delta": {"type": "integer", "description": "Relative brightness change in percent (e.g. 15 or -20)."},
                "state": {"type": "string", "enum": ["on", "off"]},
                "monitor": {"type": "string", "description": "Optional monitor name (defaults to focused display)."},
            },
        },
        handler=set_brightness,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="set_power_profile",
        description="Set the Omarchy system power profile (power-saver, balanced, or performance).",
        parameters={
            "type": "object",
            "properties": {
                "profile": {
                    "type": "string",
                    "enum": ["power-saver", "balanced", "performance"],
                },
            },
            "required": ["profile"],
        },
        handler=set_power_profile,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="manage_reminders",
        description="Set, list, or clear Omarchy desktop notification reminders (e.g. 'Remind me in 15 minutes to check the build').",
        parameters={
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["add", "list", "clear"]},
                "minutes": {"type": "integer", "description": "Minutes until reminder triggers (required for action='add')."},
                "message": {"type": "string", "description": "Optional reminder text."},
            },
        },
        handler=manage_reminders,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
    registry.register(
        name="show_osd",
        description="Show a brief themed Omarchy Quickshell on-screen display banner.",
        parameters={
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Short message to display."},
                "icon": {"type": "string", "description": "Optional Omarchy OSD icon name."},
                "duration_ms": {"type": "integer", "description": "Optional display duration in milliseconds."},
            },
            "required": ["message"],
        },
        handler=show_osd,
        risk=ToolRisk.ACTION,
        category="omarchy",
    )
