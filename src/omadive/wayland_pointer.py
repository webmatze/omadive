"""Zero-dependency pure-Python Wayland `zwlr_virtual_pointer_v1` client for native Hyprland mouse control.

Speaks the Wayland wire protocol directly over `$XDG_RUNTIME_DIR/$WAYLAND_DISPLAY` —
requiring no root privileges, no `/dev/uinput` permissions, and no `ydotool` daemon.
"""

from __future__ import annotations

import os
import socket
import struct
import time
from pathlib import Path
from typing import Any

# Linux input-event-codes.h mouse buttons
BTN_LEFT = 0x110    # 272
BTN_RIGHT = 0x111   # 273
BTN_MIDDLE = 0x112  # 274

BUTTON_CODES: dict[str, int] = {
    "left": BTN_LEFT,
    "right": BTN_RIGHT,
    "middle": BTN_MIDDLE,
}

# Wayland wl_pointer button states & axis constants
WL_POINTER_BUTTON_RELEASED = 0
WL_POINTER_BUTTON_PRESSED = 1
WL_POINTER_AXIS_VERTICAL = 0
WL_POINTER_AXIS_HORIZONTAL = 1
WL_POINTER_AXIS_SOURCE_WHEEL = 0

VIRTUAL_POINTER_MANAGER_IFACE = "zwlr_virtual_pointer_manager_v1"
SCREENCOPY_MANAGER_IFACE = "zwlr_screencopy_manager_v1"


def wl_fixed(value: float) -> int:
    """Encode a float into Wayland signed 24.8 fixed-point (`wl_fixed_t`)."""
    return int(round(float(value) * 256.0))


def wl_pack_string(text: str) -> bytes:
    """Encode a Wayland string (u32 length incl. NUL + NUL-terminated bytes + 4-byte padding)."""
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) % 4
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def wl_pack_msg(object_id: int, opcode: int, payload: bytes = b"") -> bytes:
    """Pack a single Wayland wire message with its 8-byte header."""
    size = 8 + len(payload)
    return struct.pack("<II", object_id, (size << 16) | (opcode & 0xFFFF)) + payload


def resolve_wayland_socket_path() -> Path:
    """Resolve the active Wayland display Unix socket path."""
    display = os.environ.get("WAYLAND_DISPLAY", "").strip()
    if not display:
        raise RuntimeError("WAYLAND_DISPLAY is not set (Wayland session required).")
    disp_path = Path(display)
    if disp_path.is_absolute():
        return disp_path
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not runtime_dir:
        raise RuntimeError("XDG_RUNTIME_DIR is not set (cannot locate Wayland socket).")
    return Path(runtime_dir) / display


class WaylandVirtualPointer:
    """Minimal synchronous client for `zwlr_virtual_pointer_v1` over the Wayland socket."""

    def __init__(self, socket_path: Path | None = None, *, timeout: float = 3.0) -> None:
        self._socket_path = socket_path
        self._timeout = timeout
        self._sock: socket.socket | None = None
        self._buf = b""
        self._next_id = 2  # 1 is wl_display
        self._manager_id: int | None = None
        self._pointer_id: int | None = None
        self._globals: dict[str, tuple[int, int]] = {}
        self._start_time = time.monotonic()

    def _now_ms(self) -> int:
        # Use absolute monotonic milliseconds so separate pointer calls never reset to ~0ms
        return (time.monotonic_ns() // 1_000_000) & 0xFFFFFFFF

    def _alloc_id(self) -> int:
        oid = self._next_id
        self._next_id += 1
        return oid

    def _send(self, data: bytes) -> None:
        if self._sock is None:
            raise RuntimeError("WaylandVirtualPointer is not connected.")
        self._sock.sendall(data)

    def _read_events_until_callback(self, callback_id: int) -> None:
        if self._sock is None:
            raise RuntimeError("WaylandVirtualPointer is not connected.")
        while True:
            while len(self._buf) >= 8:
                oid, sz_op = struct.unpack("<II", self._buf[:8])
                size = sz_op >> 16
                opcode = sz_op & 0xFFFF
                if size < 8:
                    raise RuntimeError(f"Malformed Wayland message size: {size}")
                if len(self._buf) < size:
                    break
                payload = self._buf[8:size]
                self._buf = self._buf[size:]

                # wl_display.error (object 1, opcode 0)
                if oid == 1 and opcode == 0 and len(payload) >= 12:
                    err_oid, err_code, slen = struct.unpack("<III", payload[:12])
                    msg = payload[12 : 12 + max(0, slen - 1)].decode("utf-8", errors="replace")
                    raise RuntimeError(f"Wayland protocol error on obj {err_oid} (code {err_code}): {msg}")

                # wl_registry.global (object 2, opcode 0)
                if oid == 2 and opcode == 0 and len(payload) >= 8:
                    g_name, slen = struct.unpack("<II", payload[:8])
                    padded = (slen + 3) & ~3
                    iface = payload[8 : 8 + max(0, slen - 1)].decode("utf-8", errors="replace")
                    if len(payload) >= 8 + padded + 4:
                        version = struct.unpack("<I", payload[8 + padded : 12 + padded])[0]
                        self._globals[iface] = (g_name, version)

                # wl_callback.done (opcode 0)
                if oid == callback_id and opcode == 0:
                    return

            chunk = self._sock.recv(4096)
            if not chunk:
                raise RuntimeError("Wayland compositor closed the connection.")
            self._buf += chunk

    def roundtrip(self) -> None:
        cb_id = self._alloc_id()
        self._send(wl_pack_msg(1, 0, struct.pack("<I", cb_id)))
        self._read_events_until_callback(cb_id)

    def connect(self) -> None:
        path = self._socket_path or resolve_wayland_socket_path()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self._timeout)
        sock.connect(str(path))
        self._sock = sock

        # Object 2 = wl_registry
        registry_id = self._alloc_id()
        assert registry_id == 2
        self._send(wl_pack_msg(1, 1, struct.pack("<I", registry_id)))
        self.roundtrip()

        if VIRTUAL_POINTER_MANAGER_IFACE not in self._globals:
            self.close()
            raise RuntimeError(
                f"Wayland compositor does not advertise '{VIRTUAL_POINTER_MANAGER_IFACE}'. "
                "Install ydotool or use a wlroots/Hyprland compositor."
            )

        g_name, g_version = self._globals[VIRTUAL_POINTER_MANAGER_IFACE]
        bind_version = min(g_version, 2)
        self._manager_id = self._alloc_id()
        bind_payload = (
            struct.pack("<I", g_name)
            + wl_pack_string(VIRTUAL_POINTER_MANAGER_IFACE)
            + struct.pack("<II", bind_version, self._manager_id)
        )
        self._send(wl_pack_msg(registry_id, 0, bind_payload))

        # create_virtual_pointer(seat=0, id=pointer_id)
        self._pointer_id = self._alloc_id()
        self._send(wl_pack_msg(self._manager_id, 0, struct.pack("<II", 0, self._pointer_id)))
        self.roundtrip()

    def close(self) -> None:
        if self._sock is not None:
            try:
                if self._pointer_id is not None:
                    self._send(wl_pack_msg(self._pointer_id, 8))  # destroy
                if self._manager_id is not None:
                    self._send(wl_pack_msg(self._manager_id, 1))  # destroy
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None
            self._pointer_id = None
            self._manager_id = None

    def __enter__(self) -> WaylandVirtualPointer:
        self.connect()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def _require_pointer(self) -> int:
        if self._pointer_id is None:
            raise RuntimeError("Virtual pointer not initialized.")
        return self._pointer_id

    def move_absolute(self, x: int, y: int, x_extent: int, y_extent: int) -> None:
        """Move cursor to absolute position (x, y) within [0..x_extent, 0..y_extent]."""
        pid = self._require_pointer()
        cx = max(0, min(int(x_extent), int(x)))
        cy = max(0, min(int(y_extent), int(y)))
        payload = struct.pack("<IIIII", self._now_ms(), cx, cy, max(1, int(x_extent)), max(1, int(y_extent)))
        self._send(wl_pack_msg(pid, 1, payload) + wl_pack_msg(pid, 4))
        self.roundtrip()

    def button_press(self, button: str = "left") -> None:
        pid = self._require_pointer()
        code = BUTTON_CODES.get(button.lower())
        if code is None:
            raise ValueError(f"Unsupported mouse button '{button}'. Use left, right, or middle.")
        payload = struct.pack("<III", self._now_ms(), code, WL_POINTER_BUTTON_PRESSED)
        self._send(wl_pack_msg(pid, 2, payload) + wl_pack_msg(pid, 4))
        self.roundtrip()

    def button_release(self, button: str = "left") -> None:
        pid = self._require_pointer()
        code = BUTTON_CODES.get(button.lower())
        if code is None:
            raise ValueError(f"Unsupported mouse button '{button}'. Use left, right, or middle.")
        payload = struct.pack("<III", self._now_ms(), code, WL_POINTER_BUTTON_RELEASED)
        self._send(wl_pack_msg(pid, 2, payload) + wl_pack_msg(pid, 4))
        self.roundtrip()

    def scroll(self, *, vertical: int = 0, horizontal: int = 0, step_px: float = 28.0) -> None:
        """Emit smooth discrete wheel scroll ticks (positive vertical = scroll down, negative = scroll up)."""
        pid = self._require_pointer()
        v_rem = int(vertical)
        h_rem = int(horizontal)
        if v_rem == 0 and h_rem == 0:
            return

        steps = max(abs(v_rem), abs(h_rem))
        v_sign = 1 if v_rem > 0 else (-1 if v_rem < 0 else 0)
        h_sign = 1 if h_rem > 0 else (-1 if h_rem < 0 else 0)

        for idx in range(steps):
            msgs: list[bytes] = [wl_pack_msg(pid, 5, struct.pack("<I", WL_POINTER_AXIS_SOURCE_WHEEL))]
            now = self._now_ms()
            if idx < abs(v_rem):
                msgs.append(
                    wl_pack_msg(
                        pid,
                        7,
                        struct.pack("<IIii", now, WL_POINTER_AXIS_VERTICAL, wl_fixed(v_sign * step_px), v_sign),
                    )
                )
            if idx < abs(h_rem):
                msgs.append(
                    wl_pack_msg(
                        pid,
                        7,
                        struct.pack("<IIii", now, WL_POINTER_AXIS_HORIZONTAL, wl_fixed(h_sign * step_px), h_sign),
                    )
                )
            msgs.append(wl_pack_msg(pid, 4))  # frame
            self._send(b"".join(msgs))
            self.roundtrip()
            if idx + 1 < steps:
                time.sleep(0.018)

        # Send axis_stop (opcode 6) so Wayland clients finalize the wheel gesture cleanly
        stop_msgs: list[bytes] = []
        now = self._now_ms()
        if v_rem != 0:
            stop_msgs.append(wl_pack_msg(pid, 6, struct.pack("<II", now, WL_POINTER_AXIS_VERTICAL)))
        if h_rem != 0:
            stop_msgs.append(wl_pack_msg(pid, 6, struct.pack("<II", now, WL_POINTER_AXIS_HORIZONTAL)))
        if stop_msgs:
            stop_msgs.append(wl_pack_msg(pid, 4))  # frame
            self._send(b"".join(stop_msgs))
            self.roundtrip()


def probe_wayland_global(interface_name: str, socket_path: Path | None = None) -> tuple[bool, str]:
    """Non-destructively check whether the active Wayland compositor advertises a given global interface."""
    try:
        path = socket_path or resolve_wayland_socket_path()
    except Exception as exc:
        return False, str(exc)
    if not path.exists():
        return False, f"Wayland socket not found at {path}"

    sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    sock.settimeout(1.5)
    try:
        sock.connect(str(path))
        sock.sendall(
            wl_pack_msg(1, 1, struct.pack("<I", 2)) + wl_pack_msg(1, 0, struct.pack("<I", 3))
        )
        buf = b""
        while True:
            chunk = sock.recv(4096)
            if not chunk:
                return False, "Wayland compositor closed connection during probe"
            buf += chunk
            while len(buf) >= 8:
                oid, sz_op = struct.unpack("<II", buf[:8])
                size = sz_op >> 16
                opcode = sz_op & 0xFFFF
                if len(buf) < size:
                    break
                payload = buf[8:size]
                buf = buf[size:]
                if oid == 2 and opcode == 0 and len(payload) >= 8:
                    _g_name, slen = struct.unpack("<II", payload[:8])
                    iface = payload[8 : 8 + max(0, slen - 1)].decode("utf-8", errors="replace")
                    if iface == interface_name:
                        return True, f"{interface_name} available on {path.name}"
                elif oid == 3 and opcode == 0:
                    return False, f"Compositor on {path.name} does not advertise {interface_name}"
    except Exception as exc:
        return False, str(exc)
    finally:
        try:
            sock.close()
        except OSError:
            pass


def probe_virtual_pointer_support(socket_path: Path | None = None) -> tuple[bool, str]:
    """Non-destructively check whether the active Wayland compositor exposes `zwlr_virtual_pointer_manager_v1`."""
    return probe_wayland_global(VIRTUAL_POINTER_MANAGER_IFACE, socket_path=socket_path)


def probe_screencopy_support(socket_path: Path | None = None) -> tuple[bool, str]:
    """Non-destructively check whether the active Wayland compositor exposes `zwlr_screencopy_manager_v1`."""
    return probe_wayland_global(SCREENCOPY_MANAGER_IFACE, socket_path=socket_path)
