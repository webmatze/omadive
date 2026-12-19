#!/usr/bin/env python3
"""Automated hands-free real-time director for the 60-second Omadive showcase demo.

Creates a temporary 1920x1080@60 headless Hyprland output (`OMADIVE-DEMO`), routes pre-generated
English TTS WAV clips through a temporary PipeWire virtual microphone into Omadive's real
Push-to-Talk pipeline, orchestrates all 5 beats in docs/DEMO_SCRIPT.md in real time, and logs
millisecond-accurate event & audio timestamps for automated FFmpeg post-production.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
SRC_DIR = REPO_ROOT / "src"
for p in (str(SCRIPT_DIR), str(SRC_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from omadive.wayland_pointer import WaylandVirtualPointer
from script_spec import (
    BEAT5_MCP_PROMPT,
    DEMO_FPS,
    DEMO_HEIGHT,
    DEMO_MONITOR_NAME,
    DEMO_URL,
    DEMO_WIDTH,
    START_THEME,
    TARGET_THEME,
)
from wayland_recorder import WaylandOutputRecorder

DEFAULT_OUT_DIR = REPO_ROOT / "demo_output"
VIRTUAL_SINK_NAME = "omadive_demo_mic"


def _run(
    cmd: list[str],
    *,
    check: bool = True,
    timeout: float = 20.0,
    env: dict[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=check, env=env)


def _hypr_json(*args: str) -> Any:
    res = _run(["hyprctl", "-j", *args])
    return json.loads(res.stdout) if res.stdout.strip() else None


def _hypr_eval(lua_code: str) -> str:
    res = _run(["hyprctl", "eval", lua_code], check=False)
    return (res.stdout or res.stderr).strip()


def _hypr_dispatch(lua_expr: str) -> str:
    res = _run(["hyprctl", "dispatch", lua_expr], check=False)
    return (res.stdout or res.stderr).strip()


def _get_nightlight_enabled() -> bool:
    res = _run(["omarchy-toggle-nightlight", "--status"], check=False)
    try:
        return bool(json.loads(res.stdout).get("enabled", False))
    except Exception:
        return False


def _set_nightlight(enabled: bool) -> None:
    if _get_nightlight_enabled() != enabled:
        _run(["omarchy-toggle-nightlight"], check=False)
        time.sleep(0.4)


def _get_current_theme() -> str:
    res = _run(["omarchy-theme-current"], check=False)
    return res.stdout.strip()


def _set_theme(name: str) -> None:
    cur = _get_current_theme()
    if cur.lower() != name.lower():
        _run(["omarchy-theme-set", name], check=False, timeout=25.0)
        time.sleep(1.2)


def _desktop_logical_bounds() -> tuple[int, int, int, int]:
    monitors = _hypr_json("monitors") or []
    xs, ys, x2s, y2s = [], [], [], []
    for m in monitors:
        mx = int(m.get("x", 0) or 0)
        my = int(m.get("y", 0) or 0)
        scale = float(m.get("scale", 1.0) or 1.0)
        lw = max(1, round(int(m.get("width", 1920)) / scale))
        lh = max(1, round(int(m.get("height", 1080)) / scale))
        xs.append(mx)
        ys.append(my)
        x2s.append(mx + lw)
        y2s.append(my + lh)
    if not xs:
        return 0, 0, DEMO_WIDTH, DEMO_HEIGHT
    min_x, min_y = min(xs), min(ys)
    return min_x, min_y, max(1, max(x2s) - min_x), max(1, max(y2s) - min_y)


def _get_demo_monitor() -> dict[str, Any]:
    monitors = _hypr_json("monitors") or []
    for m in monitors:
        if m.get("name") == DEMO_MONITOR_NAME:
            return m
    raise RuntimeError(f"Demo monitor '{DEMO_MONITOR_NAME}' not found in hyprctl monitors.")


def _configure_demo_monitor_and_workspaces(*, scale: float = 1.25) -> None:
    """Apply resolution, scale, and persistent workspace rules for 1, 2, 9 on OMADIVE-DEMO."""
    _hypr_eval(
        f'hl.monitor({{ output = "{DEMO_MONITOR_NAME}", mode = "{DEMO_WIDTH}x{DEMO_HEIGHT}@60", '
        f'position = "auto-right", scale = {scale} }})'
    )
    _hypr_eval(
        f'hl.workspace_rule({{ workspace = "1", monitor = "{DEMO_MONITOR_NAME}", default = true, persistent = true }}); '
        f'hl.workspace_rule({{ workspace = "2", monitor = "{DEMO_MONITOR_NAME}", persistent = true }}); '
        f'hl.workspace_rule({{ workspace = "9", monitor = "{DEMO_MONITOR_NAME}" }})'
    )
    time.sleep(0.35)
    _hypr_dispatch(f'hl.dsp.focus({{ monitor = "{DEMO_MONITOR_NAME}" }})')
    _hypr_dispatch('hl.dsp.focus({ workspace = "2" })')
    _hypr_dispatch('hl.dsp.focus({ workspace = "1" })')
    time.sleep(0.25)


def _cursor_logical_pos() -> tuple[int, int]:
    pos = _hypr_json("cursorpos") or {}
    return int(pos.get("x", 0)), int(pos.get("y", 0))


def _glide_and_click_physical(
    phys_x: int,
    phys_y: int,
    *,
    button: str | None = "left",
    duration_s: float = 0.45,
) -> tuple[int, int]:
    """Smoothly glide the real Wayland cursor onto a PHYSICAL pixel `(phys_x, phys_y)` of OMADIVE-DEMO.

    Automatically divides by the live monitor `scale` so clicks stay dead-center even if theme
    reloads alter display scaling. Returns the final Hyprland logical `(cursor_x, cursor_y)`.
    """
    mon = _get_demo_monitor()
    mx = int(mon.get("x", 0))
    my = int(mon.get("y", 0))
    scale = float(mon.get("scale", 1.0) or 1.0)
    tx = mx + round(phys_x / scale)
    ty = my + round(phys_y / scale)

    bx, by, bw, bh = _desktop_logical_bounds()
    sx, sy = _cursor_logical_pos()
    steps = max(8, int(duration_s * 50))

    with WaylandVirtualPointer() as vp:
        for i in range(1, steps + 1):
            t = i / float(steps)
            ease = t * t * (3.0 - 2.0 * t)
            cx = round(sx + (tx - sx) * ease)
            cy = round(sy + (ty - sy) * ease)
            vp.move_absolute(cx - bx, cy - by, bw, bh)
            time.sleep(duration_s / steps)
        if button is not None:
            time.sleep(0.06)
            vp.button_press(button)
            time.sleep(0.07)
            vp.button_release(button)

    return _cursor_logical_pos()


class DaemonWatcher:
    """Streams `omadive status --watch` JSON snapshots in a background thread for deterministic sync."""

    def __init__(self, omadive_bin: str) -> None:
        self._omadive_bin = omadive_bin
        self._proc: subprocess.Popen[str] | None = None
        self._thread: threading.Thread | None = None
        self._cond = threading.Condition()
        self.snapshot: dict[str, Any] = {}
        self.seq: int = 0
        self._stop = False

    def start(self) -> None:
        self._stop = False
        self._proc = subprocess.Popen(
            [self._omadive_bin, "status", "--watch"],
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._thread = threading.Thread(target=self._loop, name="omadive-status-watch", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            if self._stop:
                break
            line = line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                continue
            payload = data.get("status", data) if isinstance(data, dict) else {}
            if not isinstance(payload, dict):
                continue
            with self._cond:
                self.snapshot = payload
                self.seq += 1
                self._cond.notify_all()

    def wait_for(
        self,
        predicate: Any,
        *,
        timeout: float = 25.0,
        min_seq: int = 0,
    ) -> dict[str, Any] | None:
        deadline = time.monotonic() + timeout
        with self._cond:
            while True:
                if self.seq >= min_seq and self.snapshot and predicate(self.snapshot):
                    return dict(self.snapshot)
                rem = deadline - time.monotonic()
                if rem <= 0:
                    return None
                self._cond.wait(timeout=rem)

    def stop(self) -> None:
        self._stop = True
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        self._proc = None


def _calibrate_bar_icon_physical(omadive_bin: str) -> tuple[int, int]:
    """Find the exact PHYSICAL pixel center `(phys_x, phys_y)` of Omadive's top-bar icon on OMADIVE-DEMO."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="omadive-cal-") as tmp:
        before_png = Path(tmp) / "before.png"
        after_png = Path(tmp) / "after.png"

        _run(["grim", "-o", DEMO_MONITOR_NAME, str(before_png)])
        _run([omadive_bin, "ptt-start"], check=False)
        time.sleep(0.35)
        _run(["grim", "-o", DEMO_MONITOR_NAME, str(after_png)])
        _run([omadive_bin, "ptt-stop"], check=False)
        time.sleep(0.35)

        img_a = Image.open(before_png).convert("RGB")
        img_b = Image.open(after_png).convert("RGB")
        w, h = img_a.size
        bar_h = min(56, h)

        pix_a = img_a.load()
        pix_b = img_b.load()
        pts: list[tuple[int, int]] = []
        for y in range(bar_h):
            for x in range(int(w * 0.50), int(w * 0.78)):
                ra, ga, ba = pix_a[x, y]
                rb, gb, bb = pix_b[x, y]
                diff = abs(rb - ra) + abs(gb - ga) + abs(bb - ba)
                if diff > 45 and gb > rb + 15 and gb > 130:
                    pts.append((x, y))

        if len(pts) >= 6:
            # Keep only the rightmost contiguous cluster (Omadive icon), ignoring any mic-in-use indicator to the left
            max_x = max(x for x, _ in pts)
            cluster = [(x, y) for x, y in pts if max_x - x <= 32]
            return round(sum(x for x, _ in cluster) / len(cluster)), round(sum(y for _, y in cluster) / len(cluster))

    return 1310, 28


def _locate_osd_confirm_buttons_physical() -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Locate physical `(cancel_xy, approve_xy)` button centers inside the bottom interactive confirmation OSD.

    Finds the exact top & bottom straight horizontal `#fab387` border rows of `osdCard`, which is
    100% immune to bright orange sunset wallpapers.
    """
    from PIL import Image

    mon = _get_demo_monitor()
    scale = float(mon.get("scale", 1.0) or 1.0)
    with tempfile.TemporaryDirectory(prefix="omadive-osd-btn-") as tmp:
        shot = Path(tmp) / "osd.png"
        _run(["grim", "-o", DEMO_MONITOR_NAME, str(shot)], check=False)
        if not shot.is_file():
            return None
        img = Image.open(shot).convert("RGB")
        w, h = img.size
        px = img.load()

        def _is_border_orange(rgb: tuple[int, int, int]) -> bool:
            r, g, b = rgb
            return r > 215 and 155 < g < 200 and 110 < b < 160

        bot_y, bot_xs = 0, []
        for y in range(int(h * 0.88), int(h * 0.97)):
            xs = [x for x in range(220, w - 220) if _is_border_orange(px[x, y])]
            if len(xs) > len(bot_xs):
                bot_y, bot_xs = y, xs

        top_y, top_xs = 0, []
        for y in range(int(h * 0.78), int(h * 0.89)):
            xs = [x for x in range(220, w - 220) if _is_border_orange(px[x, y])]
            if len(xs) > len(top_xs):
                top_y, top_xs = y, xs

        if len(bot_xs) < 120 or len(top_xs) < 120:
            return None

        # Straight horizontal border stops ~23 logical px inside each rounded capsule end
        card_x1 = max(bot_xs) + round(23.0 * scale)
        cy = (top_y + bot_y) // 2
        approve_x = int(card_x1 - round(49.0 * scale))
        cancel_x = int(card_x1 - round(130.0 * scale))
        return (cancel_x, cy), (approve_x, cy)


def _locate_active_bar_icon_physical(fallback: tuple[int, int]) -> tuple[int, int]:
    """Locate the armed accent-blue Omadive microphone icon in the live top bar (100% immune to sunset wallpapers)."""
    from PIL import Image

    with tempfile.TemporaryDirectory(prefix="omadive-bar-") as tmp:
        shot = Path(tmp) / "bar.png"
        _run(["grim", "-o", DEMO_MONITOR_NAME, str(shot)], check=False)
        if not shot.is_file():
            return fallback
        img = Image.open(shot).convert("RGB")
        w, h = img.size
        px = img.load()
        x_lo = int(w * 0.56)
        x_hi = int(w * 0.74)
        y_lo = 10
        y_hi = min(42, h - 1)
        pts = [
            (x, y)
            for y in range(y_lo, y_hi)
            for x in range(x_lo, x_hi)
            if px[x, y][2] > px[x, y][0] + 25 and px[x, y][2] > 165
        ]
        if len(pts) >= 12:
            max_x = max(x for x, _ in pts)
            cluster = [(x, y) for x, y in pts if max_x - x <= 26]
            return (
                round(sum(x for x, _ in cluster) / len(cluster)),
                round(sum(y for _, y in cluster) / len(cluster)),
            )
    return fallback


def _list_window_addresses() -> set[str]:
    clients = _hypr_json("clients") or []
    return {str(c.get("address", "")) for c in clients if c.get("address")}


def _find_window(predicate: Any) -> dict[str, Any] | None:
    clients = _hypr_json("clients") or []
    for c in clients:
        if predicate(c):
            return c
    return None


def _wait_for_window(predicate: Any, *, timeout: float = 12.0) -> dict[str, Any] | None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        found = _find_window(predicate)
        if found is not None:
            return found
        time.sleep(0.2)
    return None


def _focus_window(address: str) -> None:
    _hypr_dispatch(f'hl.dsp.focus({{ window = "address:{address}" }})')
    time.sleep(0.2)


def _close_window(address: str) -> None:
    _hypr_dispatch(f'hl.dsp.window.close({{ window = "address:{address}" }})')


def _window_pids(addresses: set[str]) -> set[int]:
    clients = _hypr_json("clients") or []
    return {
        int(c["pid"])
        for c in clients
        if str(c.get("address", "")) in addresses and int(c.get("pid") or 0) > 0
    }


def _pid_comm(pid: int) -> str:
    try:
        return Path(f"/proc/{pid}/comm").read_text().strip()
    except OSError:
        return ""


def _alive(pids: set[int]) -> set[int]:
    return {p for p in pids if _pid_comm(p)}


def _wait_gone(pids: set[int], timeout: float) -> set[int]:
    deadline = time.monotonic() + timeout
    left = _alive(pids)
    while left and time.monotonic() < deadline:
        time.sleep(0.1)
        left = _alive(left)
    return left


def _wait_for_terminals_exit(pids: set[int], *, timeout: float = 4.0) -> set[int]:
    """Block until closed demo windows' processes are gone; returns the stragglers.

    foot (<= 1.28.0) segfaults in handle_global_remove() if an output is removed while a
    terminal whose window is already closed still waits for its client to exit. So the
    headless output must not be removed before these processes are really gone.
    """
    left = _wait_gone(pids, timeout)
    feet = {p for p in left if _pid_comm(p) == "foot"}
    if not feet:
        return left
    # Client ignored SIGHUP/SIGTERM: kill foot's children so foot finishes its shutdown.
    for pid in feet:
        try:
            children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
        except OSError:
            continue
        for child in children:
            try:
                os.kill(int(child), signal.SIGKILL)
            except (OSError, ValueError):
                pass
    left = _wait_gone(left, 2.0)
    # Last resort: SIGKILL leaves no core, unlike the segfault it prevents.
    for pid in {p for p in left if _pid_comm(p) == "foot"}:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    return _wait_gone(left, 1.0)


def _ensure_agy_mcp_registered() -> bool:
    res = _run(["agy", "mcp", "list"], check=False)
    if "omadive" in (res.stdout or ""):
        return False
    omadive_bin = shutil.which("omadive") or str(REPO_ROOT / ".venv" / "bin" / "omadive")
    _run(["agy", "mcp", "add", "omadive", "--", omadive_bin, "mcp"], check=True)
    return True


def _daemon_is_running() -> bool:
    res = _run(["pgrep", "-f", "omadive.*daemon"], check=False)
    return res.returncode == 0


def _stop_all_daemons() -> None:
    _run(["pkill", "-TERM", "-f", "omadive.*daemon"], check=False)
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline:
        if not _daemon_is_running():
            break
        time.sleep(0.1)


def _resolve_fast_whisper_model() -> str:
    """Prefer ggml-base.bin (~370ms CPU latency) over large-v3-turbo (~10s CPU latency) for snappy demo pacing."""
    models_dir = Path.home() / ".local" / "share" / "omadive" / "models"
    for name in ("ggml-base.en.bin", "ggml-base.bin", "ggml-small.en.bin", "ggml-small.bin"):
        cand = models_dir / name
        if cand.is_file():
            return str(cand)
    return ""


def _wtype_human(text: str, *, delay_ms: int = 14) -> None:
    _run(["wtype", "-d", str(delay_ms), "--", text], timeout=25.0)


def _wtype_return() -> None:
    _run(["wtype", "-k", "Return"], timeout=5.0)


def _wtype_ctrl_l() -> None:
    _run(["wtype", "-M", "ctrl", "-k", "l", "-m", "ctrl"], timeout=5.0)


class DemoDirector:
    def __init__(
        self,
        *,
        out_dir: Path,
        tts_dir: Path,
        dry_check: bool = False,
        keep_agy_mcp: bool = True,
        demo_scale: float = 1.666667,
    ) -> None:
        self.out_dir = out_dir
        self.tts_dir = tts_dir
        self.dry_check = dry_check
        self.keep_agy_mcp = keep_agy_mcp
        self.demo_scale = demo_scale

        self.omadive_bin = shutil.which("omadive") or str(REPO_ROOT / ".venv" / "bin" / "omadive")
        self.manifest = json.loads((tts_dir / "manifest.json").read_text(encoding="utf-8"))

        self._orig_theme: str = ""
        self._orig_nightlight: bool = False
        self._orig_workspace: int = 3
        self._orig_daemon_running: bool = False
        self._added_agy_mcp: bool = False
        self._null_sink_module_id: str | None = None
        self._demo_daemon_proc: subprocess.Popen[Any] | None = None
        self._watcher: DaemonWatcher | None = None
        self._recorder: WaylandOutputRecorder | None = None
        self._initial_windows: set[str] = set()
        self._spawned_procs: list[subprocess.Popen[Any]] = []
        self._agy_mcp_win: dict[str, Any] | None = None
        self._repo_win: dict[str, Any] | None = None

        self._rec_t0: float = 0.0
        self.events: dict[str, float] = {}
        self.audio_cues: list[dict[str, Any]] = []
        self.bar_icon_phys: tuple[int, int] = (1249, 21)
        self.bar_icon_nl_on_phys: tuple[int, int] = (1310, 26)

    def _elapsed(self) -> float:
        return round(max(0.0, time.monotonic() - self._rec_t0), 3) if self._rec_t0 > 0 else 0.0

    def _log(self, msg: str) -> None:
        t = self._elapsed()
        print(f"[+{t:05.2f}s] {msg}", file=sys.stderr, flush=True)

    def _mark(self, key: str) -> float:
        t = self._elapsed()
        self.events[key] = t
        self._log(f"MARK {key}")
        return t

    def _speak_ptt_command(
        self,
        cue_id: str,
        *,
        expect_state: str = "armed",
        wait_timeout: float = 25.0,
    ) -> dict[str, Any]:
        assert self._watcher is not None
        clip = self.manifest["clips"][cue_id]
        wav_16k = clip["wav_16k"]
        wav_48k = clip["wav_48k"]
        dur_s = float(clip["duration_s"])

        self._mark(f"{cue_id}_start")
        seq_before = self._watcher.seq

        _run([self.omadive_bin, "ptt-start"], check=True)
        time.sleep(0.16)

        audio_t = self._elapsed()
        self.audio_cues.append(
            {
                "cue_id": cue_id,
                "text": clip["text"],
                "short_label": clip["short_label"],
                "wav_48k": wav_48k,
                "start_s": audio_t,
                "duration_s": dur_s,
            }
        )
        self._log(f"PTT speak ({cue_id}): \"{clip['text']}\"")
        _run(["paplay", f"--device={VIRTUAL_SINK_NAME}", wav_16k], timeout=max(10.0, dur_s + 5.0))
        time.sleep(0.12)

        _run([self.omadive_bin, "ptt-stop"], check=True)
        self._mark(f"{cue_id}_ptt_stop")

        if expect_state == "confirming":
            snap = self._watcher.wait_for(
                lambda s: s.get("state") in {"confirming", "error"} or (
                    s.get("state") == "armed" and s.get("last_error")
                ),
                timeout=wait_timeout,
                min_seq=seq_before + 1,
            )
            if snap and snap.get("state") == "confirming":
                self._mark(f"{cue_id}_confirming")
            else:
                self._log(f"WARNING: expected 'confirming' for {cue_id}, got {snap}")
        else:
            time.sleep(0.10)
            snap = self._watcher.wait_for(
                lambda s: s.get("state") == "armed",
                timeout=wait_timeout,
                min_seq=seq_before + 2,
            )
            self._mark(f"{cue_id}_done")
            if snap:
                self._log(f"Daemon reply ({cue_id}): {snap.get('last_reply') or snap.get('detail')}")
            else:
                self._log(f"WARNING: timed out waiting for armed state on {cue_id}")
        return snap or {}

    def _setup(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self._initial_windows = _list_window_addresses()
        self._orig_theme = _get_current_theme()
        self._orig_nightlight = _get_nightlight_enabled()
        active_ws = _hypr_json("activeworkspace") or {}
        self._orig_workspace = int(active_ws.get("id", 3) or 3)
        self._orig_daemon_running = _daemon_is_running()
        self._log(
            f"Saved host state: theme={self._orig_theme}, nightlight={self._orig_nightlight}, "
            f"ws={self._orig_workspace}, daemon_running={self._orig_daemon_running}"
        )

        self._added_agy_mcp = _ensure_agy_mcp_registered()

        # 1. Load PipeWire virtual mic null sink
        mod_res = _run(
            [
                "pactl",
                "load-module",
                "module-null-sink",
                f"sink_name={VIRTUAL_SINK_NAME}",
                "sink_properties=device.description=OmadiveDemoMic",
            ]
        )
        self._null_sink_module_id = mod_res.stdout.strip()
        self._log(f"Loaded PipeWire null sink '{VIRTUAL_SINK_NAME}' (module {self._null_sink_module_id})")

        # 2. Start demo Omadive daemon with fast ggml-base.bin STT + virtual mic
        _stop_all_daemons()
        daemon_env = os.environ.copy()
        daemon_env.update(
            {
                "OMADIVE_AUDIO_BACKEND": "parec",
                "OMADIVE_PW_TARGET": f"{VIRTUAL_SINK_NAME}.monitor",
                "OMADIVE_MODE": "ptt",
                "OMADIVE_STT_PROVIDER": "whisper-cli",
                "OMADIVE_PROVIDER": "gemini",
                "OMADIVE_LANGUAGE": "en",
                "OMADIVE_WHISPER_LANGUAGE": "en",
                "OMADIVE_OSD_FEEDBACK": "true",
                "OMADIVE_CONFIRM_DESTRUCTIVE": "true",
                "OMADIVE_SPEAK_REPLIES": "false",
                "OMADIVE_CODING_AGENT": "agy",
            }
        )
        if fast_model := _resolve_fast_whisper_model():
            daemon_env["OMADIVE_WHISPER_MODEL"] = fast_model
            self._log(f"Using fast local Whisper model: {fast_model}")

        daemon_log = (self.out_dir / "demo_daemon.log").open("w", encoding="utf-8")
        self._demo_daemon_proc = subprocess.Popen(
            [self.omadive_bin, "daemon"],
            env=daemon_env,
            stdout=daemon_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        deadline = time.monotonic() + 8.0
        while time.monotonic() < deadline:
            res = _run([self.omadive_bin, "status", "--json"], check=False)
            if res.returncode == 0 and '"stopped"' not in res.stdout:
                break
            time.sleep(0.15)
        _run([self.omadive_bin, "start"], check=True)
        self._watcher = DaemonWatcher(self.omadive_bin)
        self._watcher.start()
        self._watcher.wait_for(lambda s: s.get("state") == "armed", timeout=5.0)
        self._log("Demo Omadive daemon armed (Blue icon)")

        # 3. Set clean starting state (START_THEME + Night Light OFF)
        _set_nightlight(False)
        _set_theme(START_THEME)
        time.sleep(0.5)

        # 4. Create temporary 1920x1080@60 headless output & persistently bind Workspaces 1, 2, 9
        _run(["hyprctl", "output", "remove", DEMO_MONITOR_NAME], check=False)
        _run(["hyprctl", "output", "create", "headless", DEMO_MONITOR_NAME], check=True)
        time.sleep(0.35)
        _configure_demo_monitor_and_workspaces(scale=self.demo_scale)
        time.sleep(0.9)

        mon = _get_demo_monitor()
        ws_list = _hypr_json("workspaces") or []
        self._log(
            f"Demo monitor ready: {mon['name']} {mon['width']}x{mon['height']} scale={mon['scale']} "
            f"x={mon['x']} activeWS={mon['activeWorkspace']['id']} "
            f"workspaces={[(w['id'], w['monitor']) for w in ws_list]}"
        )

        # 5. Calibrate starting bar icon (live locator re-locks right before Beat 2/3/4 clicks)
        self.bar_icon_phys = _locate_active_bar_icon_physical(_calibrate_bar_icon_physical(self.omadive_bin))
        self._log(f"Calibrated Omadive bar icon on {DEMO_MONITOR_NAME}: {self.bar_icon_phys}")

        # Park cursor cleanly in center of OMADIVE-DEMO
        _glide_and_click_physical(DEMO_WIDTH // 2, DEMO_HEIGHT // 2, button=None, duration_s=0.15)

        # 6. Stage clean git repo terminal on Workspace 1 (Beat 5 agy MCP terminal spawns during Beat 4 so it never interferes with Beat 4 handoff!)
        _hypr_dispatch(f'hl.dsp.focus({{ monitor = "{DEMO_MONITOR_NAME}" }})')
        _hypr_dispatch('hl.dsp.focus({ workspace = "1" })')
        time.sleep(0.25)
        shell_init = (
            f"cd {REPO_ROOT} && clear && "
            "printf '\\033[1;36m❯\\033[0m git status -sb\\n' && git status -sb && echo && "
            "printf '\\033[1;36m❯\\033[0m git log -n 4 --oneline\\n' && git log -n 4 --oneline && echo && "
            "exec bash"
        )
        p_repo = subprocess.Popen(
            ["foot", "-T", "omadive — git repo", "-D", str(REPO_ROOT), "bash", "-lc", shell_init],
            start_new_session=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._spawned_procs.append(p_repo)
        self._repo_win = _wait_for_window(
            lambda c: "omadive — git repo" in str(c.get("title", "")),
            timeout=8.0,
        )
        time.sleep(1.2)
        _hypr_dispatch('hl.dsp.focus({ workspace = "1" })')
        if self._repo_win:
            _focus_window(self._repo_win["address"])
        time.sleep(0.4)

    def _run_beats(self) -> None:
        raw_video = self.out_dir / "raw_video.mp4"
        self._recorder = WaylandOutputRecorder(
            DEMO_MONITOR_NAME,
            raw_video,
            fps=DEMO_FPS,
            overlay_cursor=True,
            crf=14,
        )
        self._rec_t0 = self._recorder.start()
        self._log(f"Recording started -> {raw_video}")

        # === BEAT 1: Instant Speed, Zero AI Lag (<30 ms local fast path) ===
        self._mark("beat1_start")
        time.sleep(0.6)
        self._speak_ptt_command("b1_ws2")
        time.sleep(0.45)
        self._speak_ptt_command("b1_ws1")
        time.sleep(0.45)
        self._speak_ptt_command("b1_float")
        time.sleep(0.7)

        # === BEAT 2: Compound Omarchy + Hyprland Workflow ===
        self._mark("beat2_start")
        self._speak_ptt_command("b2_compound", wait_timeout=30.0)

        # Ensure Chromium window is on Workspace 2 on OMADIVE-DEMO
        chrome_win = _wait_for_window(
            lambda c: "chrom" in str(c.get("class", "")).lower() and c.get("address") not in self._initial_windows,
            timeout=10.0,
        )
        if chrome_win:
            # Make sure it's on WS 2 of OMADIVE-DEMO and focused
            if (chrome_win.get("workspace") or {}).get("id") != 2:
                _hypr_dispatch(
                    f'hl.dsp.window.move({{ workspace = "2", window = "address:{chrome_win["address"]}" }})'
                )
            _hypr_dispatch('hl.dsp.focus({ workspace = "2" })')
            _focus_window(chrome_win["address"])
            time.sleep(0.3)
            _wtype_ctrl_l()
            time.sleep(0.15)
            _wtype_human(DEMO_URL, delay_ms=8)
            _wtype_return()
            time.sleep(0.7)

        # Quick flex: Right-click Omadive top-bar icon to reveal Quick-Settings Popup
        # Dynamically locate the live accent-blue mic glyph (immune to bar icon shifts & sunset wallpaper!)
        popup_icon_phys = _locate_active_bar_icon_physical(self.bar_icon_nl_on_phys)
        self.bar_icon_phys = popup_icon_phys
        self._log(f"Beat 2 popup icon target (physical): {popup_icon_phys}")
        self._mark("beat2_popup_open")
        cur_pos = _glide_and_click_physical(popup_icon_phys[0], popup_icon_phys[1], button="right", duration_s=0.45)
        self._log(f"Beat 2 popup clicked at logical {cur_pos}")
        time.sleep(2.5)
        # Left-click outside the popup card (on BarWidget's click-outside backdrop) to dismiss it cleanly!
        _glide_and_click_physical(DEMO_WIDTH // 4, DEMO_HEIGHT // 2, button="left", duration_s=0.30)
        self._mark("beat2_popup_close")
        time.sleep(0.45)

        # Move pointer back into page area
        _glide_and_click_physical(DEMO_WIDTH // 2, DEMO_HEIGHT // 2, button=None, duration_s=0.25)

        # === BEAT 3: Semantic Vision, Native Wayland Mouse & Safety Gate ===
        self._mark("beat3_start")
        if chrome_win:
            _focus_window(chrome_win["address"])
        time.sleep(0.8)

        self._speak_ptt_command("b3_show_issues", wait_timeout=30.0)
        time.sleep(1.4)

        self._speak_ptt_command("b3_click_issues", wait_timeout=30.0)
        # Wait for GitHub to finish navigating to /issues before scrolling
        time.sleep(1.8)

        self._speak_ptt_command("b3_scroll_down", wait_timeout=25.0)
        time.sleep(1.1)

        self._speak_ptt_command("b3_close", expect_state="confirming", wait_timeout=25.0)
        time.sleep(2.4)  # Let viewers see the live countdown ring tick down (30 -> 28)!

        # Click the 'Cancel' button directly inside the interactive confirmation OSD!
        osd_btns = _locate_osd_confirm_buttons_physical()
        cancel_phys = osd_btns[0] if osd_btns else (1068, 961)
        self._log(f"Beat 3 OSD Cancel button located at physical {cancel_phys}")
        self._mark("b3_reject_click")
        assert self._watcher is not None
        seq_pre_reject = self._watcher.seq
        cur_pos = _glide_and_click_physical(cancel_phys[0], cancel_phys[1], button="left", duration_s=0.55)
        self._log(f"Beat 3 OSD Cancel clicked at logical {cur_pos}")
        settled = self._watcher.wait_for(
            lambda s: s.get("state") == "armed",
            timeout=2.5,
            min_seq=seq_pre_reject + 1,
        )
        if settled is None:
            self._log("Fallback: sending `omadive reject` so Beat 4 never blocks.")
            _run([self.omadive_bin, "reject"], check=False)
            self._watcher.wait_for(lambda s: s.get("state") == "armed", timeout=3.0)
        time.sleep(1.0)

        # === BEAT 4: Coding-Agent Handoff ===
        self._mark("beat4_start")
        _hypr_dispatch('hl.dsp.focus({ workspace = "1" })')
        if self._repo_win:
            _focus_window(self._repo_win["address"])
            # Refresh floating state and unfloat cleanly if floating
            live_repo = _find_window(lambda c: c.get("address") == self._repo_win["address"])
            if live_repo and live_repo.get("floating"):
                _hypr_dispatch('hl.dsp.window.float({ action = "toggle" })')
        time.sleep(0.55)

        self._speak_ptt_command("b4_handoff", expect_state="confirming", wait_timeout=25.0)
        time.sleep(2.4)  # Let viewers read the repo/task & countdown ring!

        # Click the 'Approve' button directly inside the interactive confirmation OSD!
        osd_btns4 = _locate_osd_confirm_buttons_physical()
        approve_phys = osd_btns4[1] if osd_btns4 else (1202, 961)
        self._log(f"Beat 4 OSD Approve button located at physical {approve_phys}")
        self._mark("b4_approve_click")
        seq_pre_approve = self._watcher.seq
        cur_pos = _glide_and_click_physical(approve_phys[0], approve_phys[1], button="left", duration_s=0.55)
        self._log(f"Beat 4 OSD Approve clicked at logical {cur_pos}")
        settled4 = self._watcher.wait_for(
            lambda s: s.get("state") == "armed",
            timeout=3.0,
            min_seq=seq_pre_approve + 1,
        )
        if settled4 is None:
            self._log("Fallback: sending `omadive confirm` to trigger handoff.")
            _run([self.omadive_bin, "confirm"], check=False)
            self._watcher.wait_for(lambda s: s.get("state") == "armed", timeout=5.0)

        # Spawn Beat 5 agy MCP terminal silently on WS 9 while Beat 4's handoff streams on WS 1!
        p_agy = subprocess.Popen(
            [
                "hyprctl",
                "dispatch",
                f'hl.dsp.exec_cmd("foot -T \\"Antigravity — omadive mcp\\" -D {REPO_ROOT} agy --dangerously-skip-permissions", {{ workspace = "9 silent" }})',
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._spawned_procs.append(p_agy)

        # Let Antigravity handoff launch and stream the latest commit summary on screen
        time.sleep(7.0)
        self._agy_mcp_win = _wait_for_window(
            lambda c: "Antigravity — omadive mcp" in str(c.get("title", "")),
            timeout=6.0,
        )

        # === BEAT 5: The Plot Twist — 47-Tool MCP Server ===
        self._mark("beat5_start")
        if self._agy_mcp_win:
            addr = self._agy_mcp_win["address"]
            _hypr_dispatch(f'hl.dsp.window.move({{ workspace = "1", window = "address:{addr}" }})')
            time.sleep(0.25)
            _focus_window(addr)
        time.sleep(0.5)

        self._mark("beat5_typing_start")
        _wtype_human(BEAT5_MCP_PROMPT, delay_ms=14)
        time.sleep(0.25)
        _wtype_return()
        self._mark("beat5_prompt_sent")

        # Wait until Antigravity invokes omadive MCP to switch theme back to Catppuccin
        deadline = time.monotonic() + 28.0
        theme_switched = False
        while time.monotonic() < deadline:
            if _get_current_theme().lower() == START_THEME.lower():
                theme_switched = True
                self._mark("beat5_theme_restored")
                break
            time.sleep(0.35)
        if not theme_switched:
            self._log("WARNING: Beat 5 theme did not switch back before timeout.")

        # Hold for OSD banner ("Omadive MCP ready") + crisp settle before End Card
        time.sleep(4.8)
        self._mark("demo_end")

        frames = self._recorder.stop()
        self._recorder = None
        self._log(f"Recording stopped cleanly ({frames} captured frames, total {self._elapsed():.2f}s)")

        ts_path = self.out_dir / "timestamps.json"
        payload = {
            "raw_video": str(raw_video),
            "width": DEMO_WIDTH,
            "height": DEMO_HEIGHT,
            "fps": DEMO_FPS,
            "duration_s": self._elapsed(),
            "bar_icon": {
                "local_x": self.bar_icon_phys[0],
                "local_y": self.bar_icon_phys[1],
                "monitor_w": DEMO_WIDTH,
                "monitor_h": DEMO_HEIGHT,
            },
            "events": self.events,
            "audio_cues": self.audio_cues,
        }
        ts_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        self._log(f"Wrote timeline manifest -> {ts_path}")

    def _cleanup(self) -> None:
        self._log("Cleaning up demo environment & restoring host desktop...")
        if self._recorder is not None:
            try:
                self._recorder.stop()
            except Exception:
                pass
            self._recorder = None

        if self._watcher is not None:
            self._watcher.stop()
            self._watcher = None

        closed_pids: set[int] = set()
        try:
            demo_windows = _list_window_addresses() - self._initial_windows
            closed_pids = _window_pids(demo_windows)
            for addr in demo_windows:
                _close_window(addr)
        except Exception:
            pass

        for proc in self._spawned_procs:
            if proc.poll() is None:
                try:
                    os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                except OSError:
                    pass

        # Must finish before `hyprctl output remove` below, or foot segfaults.
        try:
            stragglers = _wait_for_terminals_exit(closed_pids)
            if stragglers:
                self._log(f"WARNING: demo window processes still alive before output removal: {sorted(stragglers)}")
        except Exception:
            pass

        if self._demo_daemon_proc is not None and self._demo_daemon_proc.poll() is None:
            try:
                os.killpg(os.getpgid(self._demo_daemon_proc.pid), signal.SIGTERM)
                self._demo_daemon_proc.wait(timeout=3.0)
            except Exception:
                pass
        _stop_all_daemons()

        if self._null_sink_module_id:
            _run(["pactl", "unload-module", self._null_sink_module_id], check=False)
            self._null_sink_module_id = None

        _run(["hyprctl", "output", "remove", DEMO_MONITOR_NAME], check=False)
        _run(["hyprctl", "reload", "config-only"], check=False)
        time.sleep(0.3)

        if self._orig_theme:
            _set_theme(self._orig_theme)
        _set_nightlight(self._orig_nightlight)
        _hypr_dispatch(f'hl.dsp.focus({{ workspace = "{self._orig_workspace}" }})')

        if self._added_agy_mcp and not self.keep_agy_mcp:
            _run(["agy", "mcp", "remove", "omadive"], check=False)

        if self._orig_daemon_running:
            subprocess.Popen(
                [self.omadive_bin, "daemon"],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
            time.sleep(0.8)
            _run([self.omadive_bin, "start"], check=False)
        self._log("Host desktop restored.")

    def run(self) -> int:
        try:
            self._setup()
            if self.dry_check:
                self._log("Dry-check succeeded! Headless output, virtual mic, daemon, and bar calibration all verified.")
                return 0
            self._run_beats()
            return 0
        finally:
            self._cleanup()


def main() -> int:
    parser = argparse.ArgumentParser(description="Record the 60-second Omadive demo hands-free on a headless output.")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--tts-dir", type=Path, default=DEFAULT_OUT_DIR / "tts")
    parser.add_argument("--scale", type=float, default=1.666667, help="Display scale on OMADIVE-DEMO (default: 1.666667 to match monitors.conf).")
    parser.add_argument("--dry-check", action="store_true", help="Verify setup & bar icon calibration without recording.")
    parser.add_argument(
        "--remove-agy-mcp",
        action="store_true",
        help="Remove omadive MCP server from agy on cleanup if we added it.",
    )
    args = parser.parse_args()

    if not (args.tts_dir / "manifest.json").is_file():
        print(f"Missing TTS manifest at {args.tts_dir / 'manifest.json'}. Run generate_tts.py first.", file=sys.stderr)
        return 1

    director = DemoDirector(
        out_dir=args.out_dir,
        tts_dir=args.tts_dir,
        dry_check=args.dry_check,
        keep_agy_mcp=not args.remove_agy_mcp,
        demo_scale=args.scale,
    )
    return director.run()


if __name__ == "__main__":
    raise SystemExit(main())
