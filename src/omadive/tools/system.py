"""Omarchy desktop system tools: volume, media control, notifications, and URLs."""

from __future__ import annotations

from typing import Any

from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess


async def set_volume(
    *,
    percent: int | None = None,
    delta: int | None = None,
    mute: str | None = None,
) -> dict[str, Any]:
    """Adjust PipeWire default audio sink volume or mute state via wpctl."""
    actions: list[str] = []

    if mute is not None:
        m = mute.strip().lower()
        mute_arg = {"on": "1", "true": "1", "mute": "1", "off": "0", "false": "0", "unmute": "0", "toggle": "toggle"}.get(m)
        if not mute_arg:
            raise ValueError(f"Unsupported mute value: {mute}")
        rc, _, stderr = await run_subprocess(["wpctl", "set-mute", "@DEFAULT_AUDIO_SINK@", mute_arg])
        if rc != 0:
            raise RuntimeError(stderr or f"wpctl set-mute failed with code {rc}")
        actions.append(f"mute={mute_arg}")

    if percent is not None:
        clamped = max(0, min(150, int(percent)))
        rc, _, stderr = await run_subprocess(["wpctl", "set-volume", "@DEFAULT_AUDIO_SINK@", f"{clamped}%"])
        if rc != 0:
            raise RuntimeError(stderr or f"wpctl set-volume failed with code {rc}")
        actions.append(f"volume={clamped}%")
    elif delta is not None:
        amount = abs(int(delta))
        suffix = "+" if int(delta) >= 0 else "-"
        rc, _, stderr = await run_subprocess(["wpctl", "set-volume", "-l", "1.5", "@DEFAULT_AUDIO_SINK@", f"{amount}%{suffix}"])
        if rc != 0:
            raise RuntimeError(stderr or f"wpctl set-volume failed with code {rc}")
        actions.append(f"delta={int(delta):+}%")

    if not actions:
        raise ValueError("Provide at least one of 'percent', 'delta', or 'mute'.")

    _, current, _ = await run_subprocess(["wpctl", "get-volume", "@DEFAULT_AUDIO_SINK@"])
    return {"actions": actions, "current": current}


async def media_control(action: str) -> dict[str, Any]:
    """Control media playback (play, pause, play-pause, next, previous, stop) via playerctl."""
    valid = {"play", "pause", "play-pause", "next", "previous", "stop"}
    act = action.strip().lower()
    if act not in valid:
        raise ValueError(f"Unsupported media action '{action}'. Must be one of {sorted(valid)}.")
    rc, stdout, stderr = await run_subprocess(["playerctl", act])
    if rc != 0:
        raise RuntimeError(stderr or f"playerctl {act} failed with code {rc}")
    return {"action": act, "output": stdout}


async def send_notification(title: str, body: str = "", urgency: str = "normal") -> dict[str, Any]:
    """Send a desktop notification via notify-send."""
    urg = urgency.strip().lower()
    if urg not in {"low", "normal", "critical"}:
        urg = "normal"
    cmd = ["notify-send", "-u", urg, title]
    if body:
        cmd.append(body)
    rc, _, stderr = await run_subprocess(cmd)
    if rc != 0:
        raise RuntimeError(stderr or f"notify-send failed with code {rc}")
    return {"title": title, "body": body, "urgency": urg}


async def open_url(url: str) -> dict[str, Any]:
    """Open an http(s) URL in the default browser via xdg-open."""
    clean = url.strip()
    if not (clean.startswith("http://") or clean.startswith("https://")):
        raise ValueError("URL must start with http:// or https://")
    rc, _, stderr = await run_subprocess(["xdg-open", clean])
    if rc != 0:
        raise RuntimeError(stderr or f"xdg-open failed with code {rc}")
    return {"opened_url": clean}


def register_system_tools(registry: ToolRegistry) -> None:
    """Register Omarchy desktop audio, media, notification, and URL tools."""
    registry.register(
        name="set_volume",
        description="Change system audio volume (absolute percentage 0-150, relative delta like +10/-10) or mute/unmute/toggle.",
        parameters={
            "type": "object",
            "properties": {
                "percent": {"type": "integer", "description": "Absolute volume percentage (0-150)."},
                "delta": {"type": "integer", "description": "Relative volume change in percent (e.g. 10 or -15)."},
                "mute": {
                    "type": "string",
                    "enum": ["on", "off", "toggle"],
                    "description": "Mute, unmute, or toggle audio output.",
                },
            },
        },
        handler=set_volume,
        risk=ToolRisk.ACTION,
        category="system",
    )
    registry.register(
        name="media_control",
        description="Control media players (play, pause, play-pause, next, previous, stop).",
        parameters={
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["play", "pause", "play-pause", "next", "previous", "stop"],
                },
            },
            "required": ["action"],
        },
        handler=media_control,
        risk=ToolRisk.ACTION,
        category="system",
    )
    registry.register(
        name="send_notification",
        description="Show a desktop notification on Omarchy.",
        parameters={
            "type": "object",
            "properties": {
                "title": {"type": "string"},
                "body": {"type": "string"},
                "urgency": {"type": "string", "enum": ["low", "normal", "critical"]},
            },
            "required": ["title"],
        },
        handler=send_notification,
        risk=ToolRisk.ACTION,
        category="system",
    )
    registry.register(
        name="open_url",
        description="Open a web URL (http:// or https://) in the default browser.",
        parameters={
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "Full URL starting with http:// or https://."},
            },
            "required": ["url"],
        },
        handler=open_url,
        risk=ToolRisk.ACTION,
        category="system",
    )
