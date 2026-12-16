"""Standalone helper invoked via `/usr/bin/python3` to query Linux AT-SPI 2.0 accessibility elements.

Runs under system Python where `gi.repository.Atspi` is preinstalled on Omarchy/Arch,
emitting compact JSON on stdout so Omadive's uv virtualenv needs zero PyGObject build deps.
"""

from __future__ import annotations

import json
import sys
from typing import Any

INTERACTIVE_ROLES = {
    "push button",
    "toggle button",
    "radio button",
    "check box",
    "menu item",
    "check menu item",
    "radio menu item",
    "combo box",
    "link",
    "entry",
    "password text",
    "text",
    "document web",
    "page tab",
    "spin button",
    "slider",
    "list item",
    "tree item",
    "table cell",
    "icon",
    "tool bar",
    "menu",
}


def _collect(
    *,
    app_query: str = "",
    text_query: str = "",
    interactive_only: bool = True,
    max_elements: int = 80,
    max_depth: int = 12,
) -> dict[str, Any]:
    try:
        import gi

        gi.require_version("Atspi", "2.0")
        from gi.repository import Atspi
    except Exception as exc:
        return {"available": False, "error": f"AT-SPI bindings unavailable: {exc}", "elements": []}

    desktop = Atspi.get_desktop(0)
    if desktop is None:
        return {"available": False, "error": "AT-SPI desktop root unavailable", "elements": []}

    app_needle = app_query.strip().lower()
    text_needle = text_query.strip().lower()
    elements: list[dict[str, Any]] = []
    apps_seen: list[str] = []

    def _safe_states(node: Any) -> set[str]:
        try:
            ss = node.get_state_set()
            if ss is None:
                return set()
            return {Atspi.state_get_name(s) for s in ss.get_states()}
        except Exception:
            return set()

    def _safe_extents(node: Any) -> tuple[int, int, int, int] | None:
        try:
            comp = node.get_component_iface()
            if comp is None:
                return None
            rect = comp.get_extents(Atspi.CoordType.SCREEN)
            if rect.width <= 0 or rect.height <= 0:
                return None
            return int(rect.x), int(rect.y), int(rect.width), int(rect.height)
        except Exception:
            return None

    def _walk(node: Any, app_name: str, depth: int) -> None:
        if node is None or depth > max_depth or len(elements) >= max_elements:
            return
        try:
            role = (node.get_role_name() or "").lower()
            name = (node.get_name() or "").strip()
        except Exception:
            return

        states = _safe_states(node)
        if "showing" in states or "visible" in states or depth <= 2:
            ext = _safe_extents(node)
            is_interactive = (
                role in INTERACTIVE_ROLES
                or "focusable" in states
                or "clickable" in states
                or "editable" in states
            )
            include = (not interactive_only or is_interactive) and (ext is not None)
            if include and (name or role in {"entry", "text", "password text", "slider", "combo box"}):
                if not text_needle or text_needle in name.lower() or text_needle in role:
                    x, y, w, h = ext
                    elements.append(
                        {
                            "id": len(elements) + 1,
                            "app": app_name,
                            "role": role,
                            "name": name[:120],
                            "focused": "focused" in states,
                            "bounds": {"x": x, "y": y, "width": w, "height": h},
                            "center": {"x": x + w // 2, "y": y + h // 2},
                        }
                    )

        try:
            child_count = min(node.get_child_count(), 120)
        except Exception:
            return
        for idx in range(child_count):
            if len(elements) >= max_elements:
                break
            try:
                child = node.get_child_at_index(idx)
            except Exception:
                continue
            _walk(child, app_name, depth + 1)

    try:
        app_count = desktop.get_child_count()
    except Exception as exc:
        return {"available": False, "error": str(exc), "elements": []}

    candidate_apps: list[tuple[str, Any]] = []
    for i in range(app_count):
        try:
            app = desktop.get_child_at_index(i)
            if app is None:
                continue
            name = (app.get_name() or "").strip()
            if name:
                apps_seen.append(name)
            if not app_needle or app_needle in name.lower():
                candidate_apps.append((name, app))
        except Exception:
            continue

    # If the filter didn't match an app name directly, fall back to all apps so active windows still appear
    if app_needle and not candidate_apps:
        for i in range(app_count):
            try:
                app = desktop.get_child_at_index(i)
                if app is not None:
                    candidate_apps.append(((app.get_name() or "").strip(), app))
            except Exception:
                continue

    for app_name, app in candidate_apps:
        if len(elements) >= max_elements:
            break
        _walk(app, app_name, 0)

    return {
        "available": True,
        "apps": apps_seen[:30],
        "count": len(elements),
        "elements": elements,
    }


def main() -> int:
    raw_args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    res = _collect(
        app_query=str(raw_args.get("app_query", "")),
        text_query=str(raw_args.get("text_query", "")),
        interactive_only=bool(raw_args.get("interactive_only", True)),
        max_elements=max(1, min(200, int(raw_args.get("max_elements", 80)))),
        max_depth=max(1, min(20, int(raw_args.get("max_depth", 12)))),
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
