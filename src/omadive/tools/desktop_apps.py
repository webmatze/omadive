"""XDG .desktop application index for safe, allowlisted friendly-name app launching."""

from __future__ import annotations

import os
import re
import shlex
import shutil
import time
from dataclasses import dataclass
from pathlib import Path

_SHELL_META_RE = re.compile(r"[;&|`$<>()\n\r]")
_FIELD_CODE_RE = re.compile(r"^%[a-zA-Z]$")
_SAFE_EXE_NAME_RE = re.compile(r"^[A-Za-z0-9._@+-]+$")
_UNSAFE_CTRL_RE = re.compile(r"[\x00-\x1f\x7f]")

# Cache TTL in seconds so newly installed apps are discovered without restarting the daemon.
_CACHE_TTL_SECONDS = 60.0
_cached_index: tuple[float, tuple[Path, ...], dict[str, str]] | None = None


@dataclass(frozen=True, slots=True)
class DesktopAppEntry:
    """Parsed metadata from a FreeDesktop .desktop application entry."""

    desktop_id: str
    names: tuple[str, ...]
    generic_names: tuple[str, ...]
    command: str
    startup_wm_class: str = ""


def default_desktop_dirs() -> tuple[Path, ...]:
    """Return standard XDG application directories in priority order (user overrides system)."""
    dirs: list[Path] = []
    xdg_data_home = os.environ.get("XDG_DATA_HOME")
    user_apps = (Path(xdg_data_home) if xdg_data_home else Path.home() / ".local" / "share") / "applications"
    dirs.append(user_apps)

    xdg_data_dirs = os.environ.get("XDG_DATA_DIRS", "/usr/local/share:/usr/share")
    for raw in xdg_data_dirs.split(":"):
        raw = raw.strip()
        if raw:
            dirs.append(Path(raw) / "applications")

    # Deduplicate while preserving order
    seen: set[Path] = set()
    unique: list[Path] = []
    for d in dirs:
        if d not in seen:
            seen.add(d)
            unique.append(d)
    return tuple(unique)


def invalidate_desktop_app_cache() -> None:
    """Clear the cached XDG .desktop index (primarily for tests)."""
    global _cached_index
    _cached_index = None


def _sanitize_desktop_exec(
    raw_exec: str,
    *,
    blocked_executables: frozenset[str],
    terminal: bool = False,
) -> str | None:
    """Extract a safe, shell-quoted launch command from a .desktop Exec= value."""
    raw = raw_exec.strip()
    if not raw or _SHELL_META_RE.search(raw) or _UNSAFE_CTRL_RE.search(raw):
        return None
    try:
        tokens = shlex.split(raw)
    except ValueError:
        return None
    if not tokens:
        return None

    # Strip leading `env KEY=VAL ...` wrapper common in .desktop files (e.g., Flatpak/Electron apps)
    idx = 0
    if Path(tokens[0]).name.lower() == "env":
        idx = 1
        while idx < len(tokens) and "=" in tokens[idx] and not tokens[idx].startswith("-"):
            idx += 1
        if idx >= len(tokens):
            return None

    exe = tokens[idx]
    exe_base = Path(exe).name.lower()
    if not exe_base or exe_base in blocked_executables:
        return None

    # Validate executable: existing absolute path OR safe plain binary name
    resolved_exe = exe
    if "/" in exe:
        if Path(exe).is_file():
            resolved_exe = exe
        elif _SAFE_EXE_NAME_RE.match(exe_base) and shutil.which(exe_base):
            resolved_exe = exe_base
        else:
            return None
    elif not _SAFE_EXE_NAME_RE.match(exe):
        return None

    # Strip only FreeDesktop field codes (%u, %U, %f, %F, %i, %c, %k, @@); never silently drop other args
    # (dropping a middle argument corrupts paired flags like `--class "My App"` or Flatpak app IDs).
    safe_args: list[str] = []
    for tok in tokens[idx + 1 :]:
        if _FIELD_CODE_RE.match(tok) or tok in {"@@", "@@u", "@@U"}:
            continue
        if _SHELL_META_RE.search(tok) or _UNSAFE_CTRL_RE.search(tok):
            return None
        # Block shell/system binaries invoked via wrappers (e.g. `nice bash`, `flatpak --command=bash`)
        if not tok.startswith("-"):
            if Path(tok).name.lower() in blocked_executables:
                return None
        elif tok.startswith("--command="):
            cmd_val = tok.split("=", 1)[1]
            if Path(cmd_val).name.lower() in blocked_executables:
                return None
        safe_args.append(tok)

    cmd_parts = [resolved_exe, *safe_args]
    if terminal:
        term_bin = shutil.which("xdg-terminal-exec") or "xdg-terminal-exec"
        cmd_parts = [Path(term_bin).name, *cmd_parts]
    return shlex.join(cmd_parts)


def parse_desktop_file(
    path: Path,
    *,
    blocked_executables: frozenset[str],
) -> DesktopAppEntry | None:
    """Parse a single FreeDesktop .desktop file into a DesktopAppEntry, or None if not launchable."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None

    in_entry = False
    entry_type = ""
    no_display = False
    hidden = False
    terminal = False
    exec_val = ""
    try_exec = ""
    startup_wm_class = ""
    names: list[str] = []
    generic_names: list[str] = []

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if in_entry:
                break
            in_entry = line == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if not val:
            continue

        if key == "Type":
            entry_type = val
        elif key == "NoDisplay":
            no_display = val.lower() == "true"
        elif key == "Hidden":
            hidden = val.lower() == "true"
        elif key == "Terminal":
            terminal = val.lower() == "true"
        elif key == "Exec":
            exec_val = val
        elif key == "TryExec":
            try_exec = val
        elif key == "StartupWMClass":
            startup_wm_class = val
        elif key == "Name" or key.startswith("Name["):
            names.append(val)
        elif key == "GenericName" or key.startswith("GenericName["):
            generic_names.append(val)

    if entry_type != "Application" or no_display or hidden or not exec_val:
        return None
    if try_exec and not (Path(try_exec).is_file() or shutil.which(try_exec)):
        return None

    command = _sanitize_desktop_exec(
        exec_val,
        blocked_executables=blocked_executables,
        terminal=terminal,
    )
    if not command:
        return None

    return DesktopAppEntry(
        desktop_id=path.stem,
        names=tuple(dict.fromkeys(names)),
        generic_names=tuple(dict.fromkeys(generic_names)),
        command=command,
        startup_wm_class=startup_wm_class,
    )


def build_desktop_app_index(
    *,
    blocked_executables: frozenset[str],
    search_dirs: tuple[Path, ...] | None = None,
) -> dict[str, str]:
    """Scan XDG .desktop directories and return a lowercase lookup map -> safe launch command."""
    global _cached_index
    dirs = search_dirs if search_dirs is not None else default_desktop_dirs()
    now = time.monotonic()

    if search_dirs is None and _cached_index is not None:
        cached_ts, cached_dirs, cached_map = _cached_index
        if cached_dirs == dirs and (now - cached_ts) < _CACHE_TTL_SECONDS:
            return cached_map

    # Track entries by desktop_id so user-level ~/.local/share/applications overrides /usr/share/applications
    seen_ids: set[str] = set()
    primary_map: dict[str, str] = {}
    secondary_map: dict[str, str] = {}
    tertiary_map: dict[str, str] = {}

    for app_dir in dirs:
        if not app_dir.is_dir():
            continue
        try:
            files = sorted(app_dir.glob("*.desktop"))
        except OSError:
            continue
        for desktop_file in files:
            if desktop_file.stem in seen_ids:
                continue
            seen_ids.add(desktop_file.stem)
            entry = parse_desktop_file(desktop_file, blocked_executables=blocked_executables)
            if entry is None:
                continue
            # Priority: desktop_id / primary Name > localized Name / WMClass > GenericName
            primary_map.setdefault(entry.desktop_id.lower(), entry.command)
            for idx, name in enumerate(entry.names):
                key = re.sub(r"\s+", " ", name.strip().lower())
                if not key:
                    continue
                if idx == 0:
                    primary_map.setdefault(key, entry.command)
                else:
                    secondary_map.setdefault(key, entry.command)
            if entry.startup_wm_class:
                secondary_map.setdefault(entry.startup_wm_class.strip().lower(), entry.command)
            for gname in entry.generic_names:
                gkey = re.sub(r"\s+", " ", gname.strip().lower())
                if gkey:
                    tertiary_map.setdefault(gkey, entry.command)

    merged = {**tertiary_map, **secondary_map, **primary_map}
    if search_dirs is None:
        _cached_index = (now, dirs, merged)
    return merged


def lookup_desktop_app(
    query: str,
    *,
    blocked_executables: frozenset[str],
    search_dirs: tuple[Path, ...] | None = None,
) -> str | None:
    """Resolve a friendly desktop app name (including multi-word names) against installed .desktop entries."""
    norm = re.sub(r"\s+", " ", query.strip().lower())
    if not norm:
        return None
    index = build_desktop_app_index(blocked_executables=blocked_executables, search_dirs=search_dirs)
    if norm in index:
        return index[norm]
    # Also try hyphen/space normalization (e.g. "obs-studio" <-> "obs studio")
    alt = norm.replace("-", " ")
    if alt in index:
        return index[alt]
    alt_dash = norm.replace(" ", "-")
    if alt_dash in index:
        return index[alt_dash]
    return None
