"""Semantic screen perception: Linux AT-SPI accessibility tree + window-scoped `grim` screenshots with 0-1000 coordinate mapping."""

from __future__ import annotations

import asyncio
import json
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from omadive.tools.hyprland import hyprctl_json
from omadive.tools.registry import ToolRegistry, ToolRisk, run_subprocess


@dataclass(slots=True)
class CaptureRegion:
    """Logical Hyprland geometry of a captured window, monitor, or full desktop."""

    scope: str
    x: int
    y: int
    width: int
    height: int
    monitor: str = ""
    window_address: str = ""
    window_class: str = ""
    window_title: str = ""
    window_pid: int | None = None

    def to_grim_geometry(self) -> str:
        return f"{self.x},{self.y} {self.width}x{self.height}"

    def norm_to_logical(self, nx: float, ny: float) -> tuple[int, int]:
        """Convert normalized 0..1000 coordinates inside this region to Hyprland logical layout (x, y)."""
        cx = max(0.0, min(1000.0, float(nx)))
        cy = max(0.0, min(1000.0, float(ny)))
        lx = self.x + round((cx / 1000.0) * max(1, self.width - 1))
        ly = self.y + round((cy / 1000.0) * max(1, self.height - 1))
        return int(lx), int(ly)

    def logical_to_norm(self, lx: float, ly: float) -> tuple[int, int]:
        """Convert Hyprland logical layout (x, y) to normalized 0..1000 coordinates within this region."""
        nx = ((float(lx) - self.x) / max(1.0, float(self.width))) * 1000.0
        ny = ((float(ly) - self.y) / max(1.0, float(self.height))) * 1000.0
        return int(max(0, min(1000, round(nx)))), int(max(0, min(1000, round(ny))))

    def to_dict(self) -> dict[str, Any]:
        return {
            "scope": self.scope,
            "x": self.x,
            "y": self.y,
            "width": self.width,
            "height": self.height,
            "monitor": self.monitor,
            "window_address": self.window_address,
            "window_class": self.window_class,
            "window_title": self.window_title,
        }


def monitor_logical_bounds(monitor: dict[str, Any]) -> tuple[int, int, int, int]:
    """Return logical (x, y, width, height) for a Hyprland monitor accounting for scale & rotation."""
    mx = int(monitor.get("x", 0) or 0)
    my = int(monitor.get("y", 0) or 0)
    raw_w = int(monitor.get("width", 1920) or 1920)
    raw_h = int(monitor.get("height", 1080) or 1080)
    scale = float(monitor.get("scale", 1.0) or 1.0)
    transform = int(monitor.get("transform", 0) or 0)
    if transform in {1, 3, 5, 7}:
        raw_w, raw_h = raw_h, raw_w
    lw = max(1, round(raw_w / scale))
    lh = max(1, round(raw_h / scale))
    return mx, my, lw, lh


def desktop_logical_bounds(monitors: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Compute the combined logical bounding box (min_x, min_y, total_w, total_h) across all monitors."""
    if not monitors:
        return 0, 0, 1920, 1080
    xs: list[int] = []
    ys: list[int] = []
    x2s: list[int] = []
    y2s: list[int] = []
    for m in monitors:
        mx, my, lw, lh = monitor_logical_bounds(m)
        xs.append(mx)
        ys.append(my)
        x2s.append(mx + lw)
        y2s.append(my + lh)
    min_x, min_y = min(xs), min(ys)
    return min_x, min_y, max(1, max(x2s) - min_x), max(1, max(y2s) - min_y)


async def resolve_capture_region(scope: str = "active_window") -> CaptureRegion:
    """Resolve Hyprland logical geometry for 'active_window', 'monitor', or 'full'."""
    norm_scope = scope.strip().lower()
    if norm_scope not in {"active_window", "monitor", "full"}:
        raise ValueError("scope must be one of: active_window, monitor, full")

    monitors = await hyprctl_json("monitors") or []
    focused_mon = next((m for m in monitors if m.get("focused")), monitors[0] if monitors else {})

    if norm_scope == "active_window":
        active = await hyprctl_json("activewindow") or {}
        at = active.get("at") or []
        size = active.get("size") or []
        if len(at) == 2 and len(size) == 2 and int(size[0]) > 0 and int(size[1]) > 0:
            raw_pid = active.get("pid")
            return CaptureRegion(
                scope="active_window",
                x=int(at[0]),
                y=int(at[1]),
                width=int(size[0]),
                height=int(size[1]),
                monitor=str(focused_mon.get("name", "")),
                window_address=str(active.get("address", "")),
                window_class=str(active.get("class", "")),
                window_title=str(active.get("title", "")),
                window_pid=int(raw_pid) if raw_pid is not None else None,
            )
        # No active window (empty workspace): fall back cleanly to focused monitor
        norm_scope = "monitor"

    if norm_scope == "monitor":
        mx, my, lw, lh = monitor_logical_bounds(focused_mon)
        return CaptureRegion(
            scope="monitor",
            x=mx,
            y=my,
            width=lw,
            height=lh,
            monitor=str(focused_mon.get("name", "")),
        )

    bx, by, bw, bh = desktop_logical_bounds(monitors)
    return CaptureRegion(
        scope="full",
        x=bx,
        y=by,
        width=bw,
        height=bh,
        monitor="all",
    )


async def _run_grim_bytes(
    geometry: str | None,
    *,
    region_width: int = 1920,
    max_width: int = 1280,
) -> tuple[bytes, str]:
    """Capture Wayland screenshot directly as scaled JPEG via `grim -t jpeg -q 82 -s <factor>`."""
    grim_bin = shutil.which("grim")
    if not grim_bin:
        raise RuntimeError("`grim` is not installed. Install grim for Wayland screen capture.")

    target_max = max(320, int(max_width))
    scale = min(1.0, target_max / max(1, int(region_width)))
    scale_str = f"{max(0.1, scale):.3f}".rstrip("0").rstrip(".")

    with tempfile.TemporaryDirectory(prefix="omadive-vision-") as tmpdir:
        jpg_path = Path(tmpdir) / "capture.jpg"
        cmd = [grim_bin, "-t", "jpeg", "-q", "82", "-s", scale_str]
        if geometry:
            cmd.extend(["-g", geometry])
        cmd.append(str(jpg_path))

        rc, _, stderr = await run_subprocess(cmd, timeout=8.0)
        if rc == 0 and jpg_path.is_file():
            return jpg_path.read_bytes(), "image/jpeg"

        # Fallback to PNG if a build of grim lacks JPEG support
        png_path = Path(tmpdir) / "capture.png"
        png_cmd = [grim_bin, "-s", scale_str]
        if geometry:
            png_cmd.extend(["-g", geometry])
        png_cmd.append(str(png_path))
        p_rc, _, p_stderr = await run_subprocess(png_cmd, timeout=8.0)
        if p_rc != 0 or not png_path.is_file():
            raise RuntimeError(p_stderr or stderr or f"grim screenshot failed (exit {p_rc})")
        return png_path.read_bytes(), "image/png"


async def capture_screen(
    scope: str = "active_window",
    max_width: int = 1280,
) -> dict[str, Any]:
    """Capture a privacy-scoped Wayland screenshot (active window by default) for visual grounding."""
    region = await resolve_capture_region(scope)
    geometry = None if region.scope == "full" else region.to_grim_geometry()
    image_bytes, mime_type = await _run_grim_bytes(
        geometry,
        region_width=region.width,
        max_width=max_width,
    )
    return {
        "region": region.to_dict(),
        "coordinate_system": "normalized_0_1000",
        "mime_type": mime_type,
        "bytes": len(image_bytes),
        "hint": (
            f"Use coord_space='{region.scope}' with normalized x,y in 0..1000 when calling "
            "click_at, move_mouse, drag_mouse, or scroll_at on elements visible in this screenshot."
        ),
        "_image_bytes": image_bytes,
        "_image_mime_type": mime_type,
    }


def _atspi_helper_path() -> Path:
    return Path(__file__).resolve().parent / "_atspi_dump.py"


async def get_ui_elements(
    *,
    query: str = "",
    app: str = "",
    interactive_only: bool = True,
    max_elements: int = 60,
) -> dict[str, Any]:
    """Query Linux AT-SPI 2.0 accessibility elements with logical & normalized 0..1000 coordinates."""
    region = await resolve_capture_region("active_window")
    target_app = app.strip() or region.window_class
    python_bin = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else (shutil.which("python3") or "python3")

    payload_arg = json.dumps(
        {
            "app_query": target_app,
            "window_title": region.window_title,
            "window_pid": region.window_pid,
            "text_query": query.strip(),
            "interactive_only": bool(interactive_only),
            "max_elements": max(1, min(150, int(max_elements))),
        },
        ensure_ascii=False,
    )
    rc, stdout, stderr = await run_subprocess(
        [python_bin, str(_atspi_helper_path()), payload_arg],
        timeout=6.0,
    )
    if rc != 0:
        return {
            "available": False,
            "region": region.to_dict(),
            "elements": [],
            "error": stderr or stdout or f"AT-SPI helper exited with code {rc}",
            "fallback": "Call capture_screen(scope='active_window') to inspect this app visually.",
        }

    try:
        parsed = json.loads(stdout) if stdout.strip() else {}
    except json.JSONDecodeError as exc:
        return {
            "available": False,
            "region": region.to_dict(),
            "elements": [],
            "error": f"Invalid JSON from AT-SPI helper: {exc}",
        }

    coord_type = str(parsed.get("coord_type", "window")).lower()
    # Enrich each element with normalized 0..1000 coordinates relative to the active window
    enriched: list[dict[str, Any]] = []
    for elem in parsed.get("elements") or []:
        center = elem.get("center") or {}
        cx = center.get("x")
        cy = center.get("y")
        item = dict(elem)
        if cx is not None and cy is not None:
            if coord_type == "window":
                nx = int(max(0, min(1000, round((float(cx) / max(1.0, float(region.width))) * 1000.0))))
                ny = int(max(0, min(1000, round((float(cy) / max(1.0, float(region.height))) * 1000.0))))
                item["logical_center"] = {"x": region.x + int(cx), "y": region.y + int(cy)}
            else:
                nx, ny = region.logical_to_norm(cx, cy)
                item["logical_center"] = {"x": int(cx), "y": int(cy)}
            item["norm_center"] = {"x": nx, "y": ny}
        enriched.append(item)

    result: dict[str, Any] = {
        "available": bool(parsed.get("available", False)),
        "region": region.to_dict(),
        "count": len(enriched),
        "elements": enriched,
    }
    if parsed.get("error"):
        result["error"] = parsed["error"]
    if not enriched:
        result["fallback"] = (
            "No AT-SPI interactive elements reported for this window. "
            "Call capture_screen(scope='active_window') to inspect it visually."
        )
    return result


def register_vision_tools(registry: ToolRegistry) -> None:
    """Register semantic screen perception and privacy-scoped Wayland screenshot tools."""
    registry.register(
        name="get_ui_elements",
        description=(
            "Inspect clickable/interactive UI elements of the active application via the Linux AT-SPI "
            "accessibility tree (fast, zero-screenshot semantic perception). Returns element names, roles, "
            "logical screen centers, and normalized 0-1000 coordinates. Prefer this before capture_screen."
        ),
        parameters={
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Optional text/role substring filter (e.g. 'Submit', 'Search', 'button')."},
                "app": {"type": "string", "description": "Optional application name filter (defaults to active window)."},
                "interactive_only": {"type": "boolean", "description": "If true (default), only return interactive/focusable controls."},
                "max_elements": {"type": "integer", "description": "Maximum number of UI elements to return (default 60)."},
            },
        },
        handler=get_ui_elements,
        risk=ToolRisk.READ,
        category="vision",
    )
    registry.register(
        name="capture_screen",
        description=(
            "Capture an on-demand Wayland screenshot via grim for visual grounding. Defaults to 'active_window' "
            "for privacy so neighboring windows are not exposed. Use 'monitor' or 'full' only if needed. "
            "Returns the image plus region geometry for normalized 0-1000 pointer coordinates."
        ),
        parameters={
            "type": "object",
            "properties": {
                "scope": {
                    "type": "string",
                    "enum": ["active_window", "monitor", "full"],
                    "description": "Capture scope: 'active_window' (default, privacy-first), 'monitor', or 'full'.",
                },
                "max_width": {
                    "type": "integer",
                    "description": "Max image width in pixels for fast VLM processing (default 1280).",
                },
            },
        },
        handler=capture_screen,
        risk=ToolRisk.READ,
        category="vision",
    )
