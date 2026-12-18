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


def extract_state_names(state_set: Any) -> set[str]:
    """Extract lowercase AT-SPI state names from a StateSet using GI enum value_nick."""
    if state_set is None:
        return set()
    names: set[str] = set()
    try:
        raw_states = state_set.get_states()
    except Exception:
        return set()
    for s in raw_states or ():
        nick = getattr(s, "value_nick", None)
        if isinstance(nick, str) and nick:
            names.add(nick.lower())
        elif isinstance(s, str) and s:
            names.add(s.lower())
    return names


def _safe_pid(node: Any) -> int | None:
    try:
        pid = node.get_process_id()
        return int(pid) if pid and int(pid) > 0 else None
    except Exception:
        return None


def _collect(
    *,
    app_query: str = "",
    window_title: str = "",
    window_pid: int | None = None,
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
    title_needle = window_title.strip().lower()
    text_needle = text_query.strip().lower()
    elements: list[dict[str, Any]] = []
    apps_seen: list[str] = []

    def _safe_states(node: Any) -> set[str]:
        try:
            return extract_state_names(node.get_state_set())
        except Exception:
            return set()

    def _safe_window_extents(node: Any) -> tuple[int, int, int, int] | None:
        try:
            comp = node.get_component_iface()
            if comp is None:
                return None
            # Native Wayland clients report accurate window-relative coordinates via CoordType.WINDOW
            rect = comp.get_extents(Atspi.CoordType.WINDOW)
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
            ext = _safe_window_extents(node)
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

    matched_apps: list[tuple[str, Any]] = []
    title_matched_windows: list[tuple[str, Any]] = []

    for i in range(app_count):
        try:
            app = desktop.get_child_at_index(i)
            if app is None:
                continue
            name = (app.get_name() or "").strip()
            if name:
                apps_seen.append(name)
            pid = _safe_pid(app)
            if window_pid is not None and pid == window_pid:
                matched_apps.append((name, app))
                continue
            if app_needle and name and (app_needle in name.lower() or name.lower() in app_needle):
                matched_apps.append((name, app))
                continue
            # Check top-level frames by active state or matching title (e.g. class org.gnome.Nautilus vs title)
            if title_needle:
                try:
                    n_wins = min(app.get_child_count(), 20)
                except Exception:
                    n_wins = 0
                for wi in range(n_wins):
                    try:
                        win = app.get_child_at_index(wi)
                        w_title = (win.get_name() or "").strip().lower()
                        w_states = _safe_states(win)
                        if (w_title and (title_needle in w_title or w_title in title_needle)) or "active" in w_states:
                            title_matched_windows.append((name, win))
                    except Exception:
                        continue
        except Exception:
            continue

    # Scope walking strictly to the active window of matched apps (never walk unrelated apps)
    roots_to_walk: list[tuple[str, Any]] = []
    for app_name, app in matched_apps:
        selected_win = None
        try:
            n_wins = min(app.get_child_count(), 20)
        except Exception:
            n_wins = 0
        for wi in range(n_wins):
            try:
                win = app.get_child_at_index(wi)
                w_states = _safe_states(win)
                w_title = (win.get_name() or "").strip().lower()
                if "active" in w_states:
                    selected_win = win
                    break
                if title_needle and w_title and (title_needle in w_title or w_title in title_needle):
                    selected_win = win
            except Exception:
                continue
        roots_to_walk.append((app_name, selected_win if selected_win is not None else app))

    if not roots_to_walk and title_matched_windows:
        roots_to_walk = title_matched_windows[:1]

    for app_name, root_node in roots_to_walk:
        if len(elements) >= max_elements:
            break
        _walk(root_node, app_name, 0)

    return {
        "available": True,
        "coord_type": "window",
        "apps": apps_seen[:30],
        "matched": bool(roots_to_walk),
        "count": len(elements),
        "elements": elements,
    }


def main() -> int:
    raw_args = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    raw_pid = raw_args.get("window_pid")
    res = _collect(
        app_query=str(raw_args.get("app_query", "")),
        window_title=str(raw_args.get("window_title", "")),
        window_pid=int(raw_pid) if raw_pid is not None else None,
        text_query=str(raw_args.get("text_query", "")),
        interactive_only=bool(raw_args.get("interactive_only", True)),
        max_elements=max(1, min(200, int(raw_args.get("max_elements", 80)))),
        max_depth=max(1, min(20, int(raw_args.get("max_depth", 12)))),
    )
    print(json.dumps(res, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
