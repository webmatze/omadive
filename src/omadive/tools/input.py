"""Wayland keyboard input and clipboard tools (wtype, wl-copy, wl-paste)."""

from __future__ import annotations

from typing import Any

from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess

MODIFIER_ALIASES: dict[str, str] = {
    "ctrl": "ctrl",
    "control": "ctrl",
    "strg": "ctrl",
    "shift": "shift",
    "alt": "alt",
    "meta": "logo",
    "super": "logo",
    "win": "logo",
    "logo": "logo",
}

SPECIAL_KEY_ALIASES: dict[str, str] = {
    "enter": "Return",
    "return": "Return",
    "esc": "Escape",
    "escape": "Escape",
    "tab": "Tab",
    "space": "space",
    "backspace": "BackSpace",
    "delete": "Delete",
    "del": "Delete",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "home": "Home",
    "end": "End",
    "pageup": "Prior",
    "pagedown": "Next",
}


async def type_text(text: str, press_enter: bool = False, delay_ms: int = 0) -> dict[str, Any]:
    """Type UTF-8 text into the currently focused Wayland window via wtype over stdin.

    Text is passed exclusively through stdin (`wtype -`) rather than CLI arguments so dictated
    or sensitive content is never exposed via process command-line arguments (`/proc/<pid>/cmdline`).
    """
    if text:
        cmd = ["wtype"]
        if delay_ms > 0:
            cmd.extend(["-d", str(delay_ms)])
        cmd.append("-")
        rc, _, stderr = await run_subprocess(cmd, input_bytes=text.encode("utf-8"))
        if rc != 0:
            raise RuntimeError(stderr or f"wtype failed with code {rc}")

    if press_enter:
        rc2, _, stderr2 = await run_subprocess(["wtype", "-k", "Return"])
        if rc2 != 0:
            raise RuntimeError(stderr2 or f"wtype Return failed with code {rc2}")

    return {"typed_chars": len(text), "press_enter": press_enter}


async def press_keys(shortcut: str) -> dict[str, Any]:
    """Send a keyboard shortcut or key press (e.g. 'ctrl+c', 'ctrl+shift+t', 'Return') via wtype."""
    tokens = [t.strip() for t in shortcut.split("+") if t.strip()]
    if not tokens:
        raise ValueError("Shortcut must not be empty.")

    modifiers: list[str] = []
    keys: list[str] = []

    for token in tokens:
        low = token.lower()
        if low in MODIFIER_ALIASES and len(tokens) > 1:
            modifiers.append(MODIFIER_ALIASES[low])
        else:
            keys.append(SPECIAL_KEY_ALIASES.get(low, token))

    if not keys:
        raise ValueError(f"Shortcut '{shortcut}' contains only modifiers and no key.")

    cmd = ["wtype"]
    for mod in modifiers:
        cmd.extend(["-M", mod])
    for key in keys:
        cmd.extend(["-k", key])
    for mod in reversed(modifiers):
        cmd.extend(["-m", mod])

    rc, _, stderr = await run_subprocess(cmd)
    if rc != 0:
        raise RuntimeError(stderr or f"wtype shortcut failed with code {rc}")

    return {"shortcut": shortcut, "modifiers": modifiers, "keys": keys}


async def set_clipboard(text: str) -> dict[str, Any]:
    """Copy text to the Wayland clipboard via wl-copy."""
    rc, _, stderr = await run_subprocess(["wl-copy"], input_bytes=text.encode("utf-8"))
    if rc != 0:
        raise RuntimeError(stderr or f"wl-copy failed with code {rc}")
    return {"copied_chars": len(text)}


async def get_clipboard() -> dict[str, Any]:
    """Read current text contents of the Wayland clipboard via wl-paste."""
    rc, stdout, stderr = await run_subprocess(["wl-paste", "--no-newline"])
    if rc != 0:
        raise RuntimeError(stderr or f"wl-paste failed with code {rc}")
    return {"text": stdout}


def register_input_tools(registry: ToolRegistry) -> None:
    """Register Wayland keyboard and clipboard tools."""
    registry.register(
        name="type_text",
        description="Type text into the currently focused window (e.g. for dictation, search boxes, chat messages).",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to type."},
                "press_enter": {"type": "boolean", "description": "Whether to press Enter after typing (default false)."},
                "delay_ms": {"type": "integer", "description": "Optional delay in milliseconds between keystrokes."},
            },
            "required": ["text"],
        },
        handler=type_text,
        risk=ToolRisk.ACTION,
        category="input",
    )
    registry.register(
        name="press_keys",
        description="Press a keyboard shortcut or special key (e.g. 'ctrl+c', 'ctrl+v', 'ctrl+t', 'ctrl+w', 'Return', 'Escape', 'alt+Tab').",
        parameters={
            "type": "object",
            "properties": {
                "shortcut": {"type": "string", "description": "Key combination joined with '+' (e.g. 'ctrl+shift+t')."},
            },
            "required": ["shortcut"],
        },
        handler=press_keys,
        risk=ToolRisk.ACTION,
        category="input",
    )
    registry.register(
        name="set_clipboard",
        description="Copy text into the Wayland system clipboard.",
        parameters={
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Text to place on the clipboard."},
            },
            "required": ["text"],
        },
        handler=set_clipboard,
        risk=ToolRisk.ACTION,
        category="input",
    )
    registry.register(
        name="get_clipboard",
        description="Read the current text contents of the Wayland system clipboard.",
        parameters={"type": "object", "properties": {}},
        handler=get_clipboard,
        risk=ToolRisk.READ,
        category="input",
    )
