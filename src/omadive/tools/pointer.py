"""Native Wayland pointer control tools with 0-1000 coordinate mapping, Quickshell target overlay, and physical takeover guard."""

from __future__ import annotations

import asyncio
import math
import shutil
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any

from omadive.tools.hyprland import hyprctl_json
from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess
from omadive.tools.vision import desktop_logical_bounds, monitor_logical_bounds, resolve_capture_region
from omadive.wayland_pointer import WaylandVirtualPointer

# Distance (logical px) indicating the user physically moved the mouse during an automated pointer action
TAKEOVER_THRESHOLD_PX = 35.0


class PhysicalTakeoverError(RuntimeError):
    """Raised when the user physically moves their mouse during an automated pointer sequence."""


@dataclass(slots=True)
class OverlayTarget:
    """Visual hint rendered by the click-through Quickshell Layer-Shell overlay."""

    x: int
    y: int
    width: int = 0
    height: int = 0
    label: str = ""
    kind: str = "click"  # "click" | "drag" | "preview" | "box"
    duration_ms: int = 1800
    monitor: str = ""
    local_x: int | None = None
    local_y: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "x": self.x,
            "y": self.y,
            "local_x": self.x if self.local_x is None else self.local_x,
            "local_y": self.y if self.local_y is None else self.local_y,
            "monitor": self.monitor,
            "width": self.width,
            "height": self.height,
            "label": self.label,
            "kind": self.kind,
            "duration_ms": self.duration_ms,
        }


OverlayCallback = Callable[[OverlayTarget], Awaitable[None]]

# Runtime hooks configured by daemon/CLI (overlay visualization & visual-only `--show` mode)
_overlay_callback: OverlayCallback | None = None
_preview_only_mode: bool = False


def set_overlay_callback(cb: OverlayCallback | None) -> None:
    """Register an async callback to display click-through target overlays (wired by OmadiveDaemon)."""
    global _overlay_callback
    _overlay_callback = cb


def set_preview_only_mode(enabled: bool) -> None:
    """When enabled (`omadive --show`), pointer tools highlight targets visually without clicking/moving."""
    global _preview_only_mode
    _preview_only_mode = bool(enabled)


def is_preview_only_mode() -> bool:
    return _preview_only_mode


async def _emit_overlay(target: OverlayTarget) -> None:
    if _overlay_callback is not None:
        await _overlay_callback(target)


async def get_cursor_position() -> dict[str, Any]:
    """Return the current Hyprland logical cursor coordinates (x, y)."""
    raw = await hyprctl_json("cursorpos")
    if not isinstance(raw, dict) or "x" not in raw or "y" not in raw:
        raise RuntimeError(f"Could not read Hyprland cursor position: {raw}")
    return {"x": int(raw["x"]), "y": int(raw["y"])}


def resolve_monitor_local_point(
    lx: int,
    ly: int,
    monitors: list[dict[str, Any]],
) -> tuple[str, int, int]:
    """Return (monitor_name, local_x, local_y) for a global logical Hyprland coordinate."""
    for m in monitors:
        mx, my, lw, lh = monitor_logical_bounds(m)
        if mx <= lx < mx + lw and my <= ly < my + lh:
            return str(m.get("name", "")), lx - mx, ly - my
    if monitors:
        focused = next((m for m in monitors if m.get("focused")), monitors[0])
        mx, my, _lw, _lh = monitor_logical_bounds(focused)
        return str(focused.get("name", "")), lx - mx, ly - my
    return "", lx, ly


async def resolve_target_coordinates(
    x: float,
    y: float,
    coord_space: str = "active_window",
) -> tuple[int, int, tuple[int, int, int, int], dict[str, Any]]:
    """Map normalized (0..1000) or absolute coordinates to Hyprland logical (lx, ly) + desktop bounds.

    Returns ``(logical_x, logical_y, (min_x, min_y, total_w, total_h), region_info)``.
    """
    monitors = await hyprctl_json("monitors") or []
    bounds = desktop_logical_bounds(monitors)
    space = coord_space.strip().lower()

    if space in {"absolute", "logical", "screen", "pixel"}:
        lx, ly = int(round(x)), int(round(y))
        mon_name, local_x, local_y = resolve_monitor_local_point(lx, ly, monitors)
        return lx, ly, bounds, {
            "coord_space": "absolute",
            "logical": {"x": lx, "y": ly},
            "monitor": mon_name,
            "monitor_local": {"x": local_x, "y": local_y},
        }

    scope_map = {
        "window": "active_window",
        "active_window": "active_window",
        "monitor": "monitor",
        "desktop": "full",
        "full": "full",
    }
    scope = scope_map.get(space)
    if not scope:
        raise ValueError("coord_space must be one of: active_window, monitor, full, absolute")

    region = await resolve_capture_region(scope)
    lx, ly = region.norm_to_logical(x, y)
    mon_name, local_x, local_y = resolve_monitor_local_point(lx, ly, monitors)
    return lx, ly, bounds, {
        "coord_space": scope,
        "region": region.to_dict(),
        "logical": {"x": lx, "y": ly},
        "monitor": mon_name,
        "monitor_local": {"x": local_x, "y": local_y},
    }


def _to_virtual_pointer_coords(lx: int, ly: int, bounds: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    """Translate logical desktop (lx, ly) into 0-based (vx, vy, x_extent, y_extent) for zwlr_virtual_pointer_v1."""
    min_x, min_y, total_w, total_h = bounds
    vx = max(0, min(total_w, lx - min_x))
    vy = max(0, min(total_h, ly - min_y))
    return vx, vy, total_w, total_h


async def _fallback_ydotool_move(lx: int, ly: int) -> None:
    ydotool = shutil.which("ydotool")
    if not ydotool:
        raise RuntimeError("Wayland virtual pointer unavailable and `ydotool` is not installed.")
    rc, _, stderr = await run_subprocess([ydotool, "mousemove", "--absolute", "-x", str(lx), "-y", str(ly)])
    if rc != 0:
        raise RuntimeError(stderr or f"ydotool mousemove failed ({rc})")


async def _fallback_ydotool_click(lx: int, ly: int, button: str, count: int) -> None:
    ydotool = shutil.which("ydotool")
    if not ydotool:
        raise RuntimeError(
            "Wayland virtual pointer unavailable and `ydotool` is not installed as a fallback."
        )
    btn_map = {"left": "0xC0", "right": "0xC1", "middle": "0xC2"}
    code = btn_map.get(button.lower(), "0xC0")
    await _fallback_ydotool_move(lx, ly)
    for _ in range(count):
        rc, _, stderr = await run_subprocess([ydotool, "click", code])
        if rc != 0:
            raise RuntimeError(stderr or f"ydotool click failed ({rc})")


async def _fallback_ydotool_scroll(vertical: int, horizontal: int) -> None:
    ydotool = shutil.which("ydotool")
    if not ydotool:
        raise RuntimeError("Wayland virtual pointer unavailable and `ydotool` is not installed.")
    # ydotool mousemove -w uses negative for down, positive for up
    rc, _, stderr = await run_subprocess([ydotool, "mousemove", "-w", "-x", str(horizontal), "-y", str(-vertical)])
    if rc != 0:
        raise RuntimeError(stderr or f"ydotool wheel scroll failed ({rc})")


async def _check_physical_takeover(expected_x: int, expected_y: int) -> None:
    """Abort if the user physically moved the mouse away from the expected trajectory."""
    try:
        cur = await get_cursor_position()
    except Exception:
        return
    dist = math.hypot(cur["x"] - expected_x, cur["y"] - expected_y)
    if dist > TAKEOVER_THRESHOLD_PX:
        raise PhysicalTakeoverError(
            f"Pointer action aborted: physical mouse takeover detected (moved {int(dist)}px)."
        )


def _create_virtual_pointer() -> WaylandVirtualPointer:
    return WaylandVirtualPointer()


async def move_mouse(
    x: float,
    y: float,
    coord_space: str = "active_window",
    label: str = "",
    preview_only: bool = False,
) -> dict[str, Any]:
    """Move the Wayland mouse cursor to target coordinates."""
    lx, ly, bounds, info = await resolve_target_coordinates(x, y, coord_space)
    is_preview = bool(preview_only) or _preview_only_mode
    local_pt = info.get("monitor_local") or {"x": lx, "y": ly}
    await _emit_overlay(
        OverlayTarget(
            x=lx,
            y=ly,
            local_x=local_pt["x"],
            local_y=local_pt["y"],
            monitor=str(info.get("monitor", "")),
            label=label or ("Preview: move" if is_preview else "Move"),
            kind="preview" if is_preview else "click",
        )
    )
    if is_preview:
        return {"preview_only": True, "action": "move_mouse", **info}

    vx, vy, x_ext, y_ext = _to_virtual_pointer_coords(lx, ly, bounds)

    def _do_move() -> None:
        with _create_virtual_pointer() as vp:
            vp.move_absolute(vx, vy, x_ext, y_ext)

    try:
        await asyncio.to_thread(_do_move)
        backend = "zwlr_virtual_pointer_v1"
    except (RuntimeError, OSError):
        if shutil.which("ydotool"):
            await _fallback_ydotool_move(lx, ly)
            backend = "ydotool"
        else:
            raise
    return {"moved": True, "backend": backend, **info}


async def click_at(
    x: float,
    y: float,
    *,
    button: str = "left",
    clicks: int = 1,
    coord_space: str = "active_window",
    label: str = "",
    preview_only: bool = False,
) -> dict[str, Any]:
    """Move the cursor and click (left/right/middle, single or double) on Wayland."""
    btn = button.strip().lower()
    if btn not in {"left", "right", "middle"}:
        raise ValueError("button must be one of: left, right, middle")
    count = max(1, min(3, int(clicks)))

    lx, ly, bounds, info = await resolve_target_coordinates(x, y, coord_space)
    is_preview = bool(preview_only) or _preview_only_mode
    local_pt = info.get("monitor_local") or {"x": lx, "y": ly}
    await _emit_overlay(
        OverlayTarget(
            x=lx,
            y=ly,
            local_x=local_pt["x"],
            local_y=local_pt["y"],
            monitor=str(info.get("monitor", "")),
            label=label or (f"Preview: {btn} click" if is_preview else f"{btn.title()} click"),
            kind="preview" if is_preview else "click",
        )
    )
    if is_preview:
        return {"preview_only": True, "action": "click_at", "button": btn, "clicks": count, **info}

    vx, vy, x_ext, y_ext = _to_virtual_pointer_coords(lx, ly, bounds)
    any_button_sent = False

    def _do_click() -> None:
        import time

        nonlocal any_button_sent
        pressed = False
        with _create_virtual_pointer() as vp:
            try:
                vp.move_absolute(vx, vy, x_ext, y_ext)
                # Let Wayland clients (especially Chromium/Electron) settle hover & hit-test before pressing
                time.sleep(0.05)
                for idx in range(count):
                    any_button_sent = True
                    vp.button_press(btn)
                    pressed = True
                    time.sleep(0.04)
                    vp.button_release(btn)
                    pressed = False
                    if idx + 1 < count:
                        time.sleep(0.06)
            finally:
                if pressed:
                    try:
                        vp.button_release(btn)
                    except Exception:
                        pass

    try:
        await asyncio.to_thread(_do_click)
        backend = "zwlr_virtual_pointer_v1"
    except (RuntimeError, OSError):
        if not any_button_sent and shutil.which("ydotool"):
            await _fallback_ydotool_click(lx, ly, btn, count)
            backend = "ydotool"
        else:
            raise

    return {"clicked": True, "button": btn, "clicks": count, "backend": backend, **info}


async def drag_mouse(
    start_x: float,
    start_y: float,
    end_x: float,
    end_y: float,
    *,
    button: str = "left",
    coord_space: str = "active_window",
    steps: int = 10,
    label: str = "",
    preview_only: bool = False,
) -> dict[str, Any]:
    """Smoothly drag the pointer from (start_x, start_y) to (end_x, end_y) with physical takeover detection."""
    btn = button.strip().lower()
    if btn not in {"left", "right", "middle"}:
        raise ValueError("button must be one of: left, right, middle")
    num_steps = max(2, min(40, int(steps)))

    sx, sy, bounds, start_info = await resolve_target_coordinates(start_x, start_y, coord_space)
    ex, ey, _, end_info = await resolve_target_coordinates(end_x, end_y, coord_space)
    is_preview = bool(preview_only) or _preview_only_mode

    box_x = min(sx, ex)
    box_y = min(sy, ey)
    box_w = max(24, abs(ex - sx))
    box_h = max(24, abs(ey - sy))
    s_local = start_info.get("monitor_local") or {"x": sx, "y": sy}
    e_local = end_info.get("monitor_local") or {"x": ex, "y": ey}
    await _emit_overlay(
        OverlayTarget(
            x=box_x,
            y=box_y,
            local_x=min(s_local["x"], e_local["x"]),
            local_y=min(s_local["y"], e_local["y"]),
            monitor=str(start_info.get("monitor", "")),
            width=box_w,
            height=box_h,
            label=label or ("Preview: drag" if is_preview else "Drag"),
            kind="preview" if is_preview else "drag",
        )
    )
    if is_preview:
        return {
            "preview_only": True,
            "action": "drag_mouse",
            "start": start_info["logical"],
            "end": end_info["logical"],
        }

    vp = _create_virtual_pointer()
    pressed = False
    try:
        await asyncio.to_thread(vp.connect)
        svx, svy, x_ext, y_ext = _to_virtual_pointer_coords(sx, sy, bounds)
        await asyncio.to_thread(vp.move_absolute, svx, svy, x_ext, y_ext)
        await asyncio.to_thread(vp.button_press, btn)
        pressed = True

        last_x, last_y = sx, sy
        for i in range(1, num_steps + 1):
            t = i / num_steps
            nx = round(sx + (ex - sx) * t)
            ny = round(sy + (ey - sy) * t)
            if i > 1:
                await _check_physical_takeover(last_x, last_y)
            vx, vy, _, _ = _to_virtual_pointer_coords(nx, ny, bounds)
            await asyncio.to_thread(vp.move_absolute, vx, vy, x_ext, y_ext)
            last_x, last_y = nx, ny
            await asyncio.sleep(0.018)

        await asyncio.to_thread(vp.button_release, btn)
        pressed = False
    finally:
        if pressed:
            try:
                await asyncio.to_thread(vp.button_release, btn)
            except Exception:
                pass
        await asyncio.to_thread(vp.close)

    return {
        "dragged": True,
        "button": btn,
        "start": start_info["logical"],
        "end": end_info["logical"],
        "steps": num_steps,
    }


async def scroll_at(
    *,
    vertical: int = 0,
    horizontal: int = 0,
    x: float | None = None,
    y: float | None = None,
    coord_space: str = "active_window",
    preview_only: bool = False,
) -> dict[str, Any]:
    """Scroll vertically/horizontally (positive vertical = down, negative = up) at optional coordinates."""
    v = max(-30, min(30, int(vertical)))
    h = max(-30, min(30, int(horizontal)))
    if v == 0 and h == 0:
        raise ValueError("Provide a non-zero 'vertical' or 'horizontal' scroll amount.")

    target_coords: tuple[int, int, tuple[int, int, int, int]] | None = None
    info: dict[str, Any] = {}
    if x is not None and y is not None:
        lx, ly, bounds, info = await resolve_target_coordinates(x, y, coord_space)
        target_coords = (lx, ly, bounds)
        local_pt = info.get("monitor_local") or {"x": lx, "y": ly}
        await _emit_overlay(
            OverlayTarget(
                x=lx,
                y=ly,
                local_x=local_pt["x"],
                local_y=local_pt["y"],
                monitor=str(info.get("monitor", "")),
                label=f"Scroll ({v:+d}, {h:+d})",
                kind="preview" if (preview_only or _preview_only_mode) else "click",
            )
        )

    if bool(preview_only) or _preview_only_mode:
        return {"preview_only": True, "action": "scroll_at", "vertical": v, "horizontal": h, **info}

    def _do_scroll() -> None:
        import time

        with _create_virtual_pointer() as vp:
            if target_coords is not None:
                lx, ly, bounds = target_coords
                vx, vy, x_ext, y_ext = _to_virtual_pointer_coords(lx, ly, bounds)
                vp.move_absolute(vx, vy, x_ext, y_ext)
                time.sleep(0.03)
            vp.scroll(vertical=v, horizontal=h)

    try:
        await asyncio.to_thread(_do_scroll)
        backend = "zwlr_virtual_pointer_v1"
    except (RuntimeError, OSError):
        if shutil.which("ydotool"):
            if target_coords is not None:
                await _fallback_ydotool_move(target_coords[0], target_coords[1])
            await _fallback_ydotool_scroll(v, h)
            backend = "ydotool"
        else:
            raise
    return {"scrolled": True, "vertical": v, "horizontal": h, "backend": backend, **info}


async def show_target_overlay(
    x: float,
    y: float,
    *,
    width: float = 0,
    height: float = 0,
    label: str = "",
    coord_space: str = "active_window",
    duration_ms: int = 2500,
) -> dict[str, Any]:
    """Highlight a point or bounding box on the screen using the click-through Quickshell overlay without clicking."""
    lx, ly, _bounds, info = await resolve_target_coordinates(x, y, coord_space)
    lw = 0
    lh = 0
    if width > 0 and height > 0:
        region = info.get("region")
        if region and coord_space.strip().lower() not in {"absolute", "logical", "screen", "pixel"}:
            lw = round((float(width) / 1000.0) * region["width"])
            lh = round((float(height) / 1000.0) * region["height"])
        else:
            lw = int(round(width))
            lh = int(round(height))

    local_pt = info.get("monitor_local") or {"x": lx, "y": ly}
    target = OverlayTarget(
        x=lx,
        y=ly,
        local_x=local_pt["x"],
        local_y=local_pt["y"],
        monitor=str(info.get("monitor", "")),
        width=lw,
        height=lh,
        label=label or "Target",
        kind="box" if (lw > 0 and lh > 0) else "preview",
        duration_ms=max(400, min(60000, int(duration_ms))),
    )
    await _emit_overlay(target)
    return {"overlay": target.to_dict(), **info}


def register_pointer_tools(registry: ToolRegistry) -> None:
    """Register native Wayland mouse/pointer actuation and visual target overlay tools."""
    registry.register(
        name="get_cursor_position",
        description="Get the current logical (x, y) cursor position on Hyprland.",
        parameters={"type": "object", "properties": {}},
        handler=get_cursor_position,
        risk=ToolRisk.READ,
        category="pointer",
    )
    registry.register(
        name="move_mouse",
        description=(
            "Move the Wayland mouse cursor to target coordinates. Defaults to normalized 0-1000 coordinates "
            "relative to 'active_window' (matching capture_screen / get_ui_elements)."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "Target X (0-1000 normalized, or logical px when coord_space='absolute')."},
                "y": {"type": "number", "description": "Target Y (0-1000 normalized, or logical px when coord_space='absolute')."},
                "coord_space": {
                    "type": "string",
                    "enum": ["active_window", "monitor", "full", "absolute"],
                    "description": "Coordinate reference space (default 'active_window').",
                },
                "label": {"type": "string", "description": "Optional short label for the click-through overlay."},
                "preview_only": {"type": "boolean", "description": "If true, show overlay without moving the cursor."},
            },
            "required": ["x", "y"],
        },
        handler=move_mouse,
        risk=ToolRisk.ACTION,
        category="pointer",
    )
    registry.register(
        name="click_at",
        description=(
            "Click the Wayland mouse pointer (left, right, or middle; single or double click) at target coordinates. "
            "Supports normalized 0-1000 coordinates matching capture_screen / get_ui_elements."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "number", "description": "Target X (0-1000 normalized, or logical px when coord_space='absolute')."},
                "y": {"type": "number", "description": "Target Y (0-1000 normalized, or logical px when coord_space='absolute')."},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "clicks": {"type": "integer", "description": "Number of clicks (1 = single, 2 = double)."},
                "coord_space": {
                    "type": "string",
                    "enum": ["active_window", "monitor", "full", "absolute"],
                },
                "label": {"type": "string", "description": "Short description of what is being clicked (shown in overlay)."},
                "preview_only": {"type": "boolean", "description": "If true, highlight target visually without clicking."},
            },
            "required": ["x", "y"],
        },
        handler=click_at,
        risk=ToolRisk.ACTION,
        category="pointer",
    )
    registry.register(
        name="drag_mouse",
        description=(
            "Smoothly drag from (start_x, start_y) to (end_x, end_y) on Wayland. Automatically aborts and releases "
            "the mouse button if physical mouse movement (user takeover) is detected."
        ),
        parameters={
            "type": "object",
            "properties": {
                "start_x": {"type": "number"},
                "start_y": {"type": "number"},
                "end_x": {"type": "number"},
                "end_y": {"type": "number"},
                "button": {"type": "string", "enum": ["left", "right", "middle"]},
                "coord_space": {"type": "string", "enum": ["active_window", "monitor", "full", "absolute"]},
                "steps": {"type": "integer", "description": "Interpolation steps (default 10)."},
                "label": {"type": "string"},
                "preview_only": {"type": "boolean"},
            },
            "required": ["start_x", "start_y", "end_x", "end_y"],
        },
        handler=drag_mouse,
        risk=ToolRisk.ACTION,
        category="pointer",
    )
    registry.register(
        name="scroll_at",
        description=(
            "Scroll the Wayland mouse wheel vertically (positive = down, negative = up) or horizontally, "
            "optionally moving to (x, y) first."
        ),
        parameters={
            "type": "object",
            "properties": {
                "vertical": {"type": "integer", "description": "Vertical scroll ticks (positive = down, negative = up)."},
                "horizontal": {"type": "integer", "description": "Horizontal scroll ticks (positive = right, negative = left)."},
                "x": {"type": "number", "description": "Optional target X coordinate."},
                "y": {"type": "number", "description": "Optional target Y coordinate."},
                "coord_space": {"type": "string", "enum": ["active_window", "monitor", "full", "absolute"]},
                "preview_only": {"type": "boolean"},
            },
        },
        handler=scroll_at,
        risk=ToolRisk.ACTION,
        category="pointer",
    )
    registry.register(
        name="show_target_overlay",
        description=(
            "Visually point to or highlight an element on screen using the click-through Quickshell overlay "
            "without moving or clicking the mouse."
        ),
        parameters={
            "type": "object",
            "properties": {
                "x": {"type": "number"},
                "y": {"type": "number"},
                "width": {"type": "number", "description": "Optional bounding-box width."},
                "height": {"type": "number", "description": "Optional bounding-box height."},
                "label": {"type": "string", "description": "Short overlay label."},
                "coord_space": {"type": "string", "enum": ["active_window", "monitor", "full", "absolute"]},
                "duration_ms": {"type": "integer", "description": "Overlay display duration in milliseconds (default 2500)."},
            },
            "required": ["x", "y"],
        },
        handler=show_target_overlay,
        risk=ToolRisk.ACTION,
        category="pointer",
    )
