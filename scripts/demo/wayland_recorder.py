#!/usr/bin/env python3
"""Zero-dependency pure-Python Wayland `zwlr_screencopy_manager_v1` recorder for headless Hyprland outputs.

Streams raw SHM frames directly from a named `wl_output` (e.g. `OMADIVE-DEMO`) with cursor overlay
into `ffmpeg` using wallclock timestamps, producing an exact real-time 60fps MP4/MKV.
"""

from __future__ import annotations

import array
import mmap
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

WL_SHM_FORMATS: dict[int, str] = {
    0: "bgra",          # WL_SHM_FORMAT_ARGB8888
    1: "bgr0",          # WL_SHM_FORMAT_XRGB8888
    0x34324241: "rgba", # DRM_FORMAT_ABGR8888
    0x34324258: "rgb0", # DRM_FORMAT_XBGR8888
}


def _wl_pack_string(text: str) -> bytes:
    raw = text.encode("utf-8") + b"\x00"
    pad = (-len(raw)) % 4
    return struct.pack("<I", len(raw)) + raw + (b"\x00" * pad)


def _wl_unpack_string(payload: bytes, offset: int = 0) -> tuple[str, int]:
    slen = struct.unpack_from("<I", payload, offset)[0]
    padded = (slen + 3) & ~3
    end = offset + 4 + max(0, slen - 1)
    text = payload[offset + 4 : end].decode("utf-8", errors="replace")
    return text, offset + 4 + padded


def _wl_pack_msg(object_id: int, opcode: int, payload: bytes = b"") -> bytes:
    size = 8 + len(payload)
    return struct.pack("<II", object_id, (size << 16) | (opcode & 0xFFFF)) + payload


def _resolve_wayland_socket() -> Path:
    display = os.environ.get("WAYLAND_DISPLAY", "").strip()
    if not display:
        raise RuntimeError("WAYLAND_DISPLAY is not set.")
    p = Path(display)
    if p.is_absolute():
        return p
    runtime_dir = os.environ.get("XDG_RUNTIME_DIR", "").strip()
    if not runtime_dir:
        raise RuntimeError("XDG_RUNTIME_DIR is not set.")
    return Path(runtime_dir) / display


class WaylandOutputRecorder:
    """Records a specific Wayland output via `zwlr_screencopy_manager_v1` into an ffmpeg pipeline."""

    def __init__(
        self,
        output_name: str,
        output_video_path: Path,
        *,
        fps: int = 60,
        overlay_cursor: bool = True,
        crf: int = 14,
    ) -> None:
        self.output_name = output_name
        self.output_video_path = output_video_path
        self.fps = max(1, int(fps))
        self.overlay_cursor = overlay_cursor
        self.crf = crf

        self._sock: socket.socket | None = None
        self._buf = b""
        self._next_id = 2

        self._globals: list[tuple[int, str, int]] = []
        self._output_names: dict[int, str] = {}
        self._shm_id: int | None = None
        self._sc_mgr_id: int | None = None
        self._target_output_id: int | None = None

        self._memfd: int | None = None
        self._mmap: mmap.mmap | None = None
        self._pool_id: int | None = None
        self._buffer_id: int | None = None
        self._buf_spec: tuple[int, int, int, int] | None = None  # (fmt, w, h, stride)

        self._ffmpeg: subprocess.Popen[bytes] | None = None
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._started_event = threading.Event()
        self._error: BaseException | None = None

        self.start_monotonic: float = 0.0
        self.frames_captured: int = 0

    def _alloc_id(self) -> int:
        oid = self._next_id
        self._next_id += 1
        return oid

    def _send(self, data: bytes, fds: list[int] | None = None) -> None:
        assert self._sock is not None
        if fds:
            anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds).tobytes())]
            self._sock.sendmsg([data], anc)
        else:
            self._sock.sendall(data)

    def _next_event(self) -> tuple[int, int, bytes]:
        assert self._sock is not None
        while True:
            if len(self._buf) >= 8:
                oid, sz_op = struct.unpack("<II", self._buf[:8])
                size = sz_op >> 16
                opcode = sz_op & 0xFFFF
                if size < 8:
                    raise RuntimeError(f"Malformed Wayland event size: {size}")
                if len(self._buf) >= size:
                    payload = self._buf[8:size]
                    self._buf = self._buf[size:]
                    if oid == 1 and opcode == 0 and len(payload) >= 12:
                        err_oid, err_code = struct.unpack("<II", payload[:8])
                        msg, _ = _wl_unpack_string(payload, 8)
                        raise RuntimeError(f"Wayland protocol error on obj {err_oid} (code {err_code}): {msg}")
                    return oid, opcode, payload
            chunk = self._sock.recv(8192)
            if not chunk:
                raise RuntimeError("Wayland compositor closed connection.")
            self._buf += chunk

    def _roundtrip(self) -> None:
        cb_id = self._alloc_id()
        self._send(_wl_pack_msg(1, 0, struct.pack("<I", cb_id)))
        while True:
            oid, opcode, payload = self._next_event()
            if oid == 2 and opcode == 0 and len(payload) >= 8:
                g_name = struct.unpack("<I", payload[:4])[0]
                iface, pos = _wl_unpack_string(payload, 4)
                version = struct.unpack("<I", payload[pos : pos + 4])[0]
                self._globals.append((g_name, iface, version))
            elif oid in self._output_names and opcode == 4:
                name_str, _ = _wl_unpack_string(payload, 0)
                self._output_names[oid] = name_str
            elif oid == cb_id and opcode == 0:
                return

    def _bind(self, g_name: int, iface: str, version: int) -> int:
        oid = self._alloc_id()
        payload = struct.pack("<I", g_name) + _wl_pack_string(iface) + struct.pack("<II", version, oid)
        self._send(_wl_pack_msg(2, 0, payload))
        return oid

    def _connect(self) -> None:
        sock_path = _resolve_wayland_socket()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(5.0)
        sock.connect(str(sock_path))
        self._sock = sock

        reg_id = self._alloc_id()
        assert reg_id == 2
        self._send(_wl_pack_msg(1, 1, struct.pack("<I", reg_id)))
        self._roundtrip()

        shm_global: tuple[int, int] | None = None
        sc_global: tuple[int, int] | None = None
        output_globals: list[tuple[int, int]] = []

        for g_name, iface, ver in self._globals:
            if iface == "wl_shm":
                shm_global = (g_name, ver)
            elif iface == "zwlr_screencopy_manager_v1":
                sc_global = (g_name, ver)
            elif iface == "wl_output":
                output_globals.append((g_name, ver))

        if shm_global is None:
            raise RuntimeError("Wayland compositor does not advertise wl_shm.")
        if sc_global is None:
            raise RuntimeError("Wayland compositor does not advertise zwlr_screencopy_manager_v1.")
        if not output_globals:
            raise RuntimeError("No wl_output globals found.")

        self._shm_id = self._bind(shm_global[0], "wl_shm", 1)
        self._sc_mgr_id = self._bind(sc_global[0], "zwlr_screencopy_manager_v1", min(sc_global[1], 3))

        bound_outputs: list[int] = []
        for g_name, ver in output_globals:
            out_id = self._bind(g_name, "wl_output", min(ver, 4))
            self._output_names[out_id] = ""
            bound_outputs.append(out_id)

        self._roundtrip()

        for out_id in bound_outputs:
            if self._output_names.get(out_id) == self.output_name:
                self._target_output_id = out_id
                break

        if self._target_output_id is None:
            avail = sorted(v for v in self._output_names.values() if v)
            raise RuntimeError(
                f"Wayland output '{self.output_name}' not found (available: {', '.join(avail) or 'none'})."
            )

    def _ensure_shm_buffer(self, fmt: int, width: int, height: int, stride: int) -> int:
        spec = (fmt, width, height, stride)
        if self._buffer_id is not None and self._buf_spec == spec:
            return self._buffer_id

        self._release_shm()
        size = stride * height
        fd = os.memfd_create("omadive-demo-screencopy", os.MFD_CLOEXEC)
        os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)

        assert self._shm_id is not None
        pool_id = self._alloc_id()
        # wl_shm.create_pool(id, fd, size) -> opcode 0
        self._send(_wl_pack_msg(self._shm_id, 0, struct.pack("<Ii", pool_id, size)), fds=[fd])

        buf_id = self._alloc_id()
        # wl_shm_pool.create_buffer(id, offset, width, height, stride, format) -> opcode 0
        self._send(
            _wl_pack_msg(pool_id, 0, struct.pack("<IiiiiI", buf_id, 0, width, height, stride, fmt))
        )

        self._memfd = fd
        self._mmap = mm
        self._pool_id = pool_id
        self._buffer_id = buf_id
        self._buf_spec = spec
        return buf_id

    def _release_shm(self) -> None:
        if self._sock is not None:
            try:
                if self._buffer_id is not None:
                    self._send(_wl_pack_msg(self._buffer_id, 0))  # wl_buffer.destroy
                if self._pool_id is not None:
                    self._send(_wl_pack_msg(self._pool_id, 1))  # wl_shm_pool.destroy
            except OSError:
                pass
        self._buffer_id = None
        self._pool_id = None
        self._buf_spec = None
        if self._mmap is not None:
            try:
                self._mmap.close()
            except BufferError:
                pass
            self._mmap = None
        if self._memfd is not None:
            try:
                os.close(self._memfd)
            except OSError:
                pass
            self._memfd = None

    def _start_ffmpeg(self, pix_fmt: str, width: int, height: int, y_invert: bool) -> None:
        self.output_video_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-use_wallclock_as_timestamps",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix_fmt,
            "-video_size",
            f"{width}x{height}",
            "-i",
            "-",
        ]
        if y_invert:
            cmd.extend(["-vf", "vflip"])
        cmd.extend(
            [
                "-r",
                str(self.fps),
                "-fps_mode",
                "cfr",
                "-c:v",
                "libx264",
                "-preset",
                "ultrafast",
                "-crf",
                str(self.crf),
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.output_video_path),
            ]
        )
        self._ffmpeg = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )

    def _capture_one_frame(self) -> tuple[int, int, int, int, int] | None:
        """Capture a single frame into shared memory. Returns (fmt, w, h, stride, flags) or None if failed."""
        assert self._sc_mgr_id is not None and self._target_output_id is not None
        frame_id = self._alloc_id()
        # zwlr_screencopy_manager_v1.capture_output(frame, overlay_cursor, output) -> opcode 0
        self._send(
            _wl_pack_msg(
                self._sc_mgr_id,
                0,
                struct.pack("<IiI", frame_id, 1 if self.overlay_cursor else 0, self._target_output_id),
            )
        )

        chosen_buf: tuple[int, int, int, int] | None = None
        flags = 0
        copied = False
        try:
            while True:
                oid, opcode, payload = self._next_event()
                if oid != frame_id:
                    continue
                if opcode == 0 and len(payload) >= 16:  # buffer(fmt, w, h, stride)
                    fmt, w, h, stride = struct.unpack("<IIII", payload[:16])
                    if fmt in WL_SHM_FORMATS and chosen_buf is None:
                        chosen_buf = (fmt, w, h, stride)
                    # For v1/v2 compositors without buffer_done, buffer event is immediately followed by copy
                    # Wait for buffer_done (opcode 6) when supported, or copy right away if we haven't
                    if chosen_buf is not None and not copied:
                        buf_id = self._ensure_shm_buffer(*chosen_buf)
                        self._send(_wl_pack_msg(frame_id, 0, struct.pack("<I", buf_id)))  # frame.copy
                        copied = True
                elif opcode == 6:  # buffer_done
                    if not copied and chosen_buf is not None:
                        buf_id = self._ensure_shm_buffer(*chosen_buf)
                        self._send(_wl_pack_msg(frame_id, 0, struct.pack("<I", buf_id)))
                        copied = True
                elif opcode == 1 and len(payload) >= 4:  # flags
                    flags = struct.unpack("<I", payload[:4])[0]
                elif opcode == 2:  # ready
                    if chosen_buf is None:
                        return None
                    return (*chosen_buf, flags)
                elif opcode == 3:  # failed
                    return None
        finally:
            try:
                self._send(_wl_pack_msg(frame_id, 1))  # zwlr_screencopy_frame_v1.destroy
            except OSError:
                pass

    def _run_loop(self) -> None:
        frame_interval = 1.0 / float(self.fps)
        try:
            self._connect()
            while not self._stop_event.is_set():
                t0 = time.monotonic()
                res = self._capture_one_frame()
                if res is None:
                    time.sleep(0.01)
                    continue
                fmt, w, h, stride, flags = res
                pix_fmt = WL_SHM_FORMATS[fmt]
                if self._ffmpeg is None:
                    self._start_ffmpeg(pix_fmt, w, h, bool(flags & 1))
                    self.start_monotonic = time.monotonic()
                    self._started_event.set()

                assert self._ffmpeg is not None and self._ffmpeg.stdin is not None
                assert self._mmap is not None
                # Handle possible row padding (normally stride == w * 4 on 1920x1080)
                if stride == w * 4:
                    self._ffmpeg.stdin.write(memoryview(self._mmap)[: stride * h])
                else:
                    mv = memoryview(self._mmap)
                    row_bytes = w * 4
                    for row in range(h):
                        off = row * stride
                        self._ffmpeg.stdin.write(mv[off : off + row_bytes])
                self.frames_captured += 1

                elapsed = time.monotonic() - t0
                sleep_s = frame_interval - elapsed
                if sleep_s > 0.001:
                    time.sleep(sleep_s)
        except BaseException as exc:
            self._error = exc
            self._started_event.set()
        finally:
            self._cleanup_ffmpeg()
            self._release_shm()
            if self._sock is not None:
                try:
                    self._sock.close()
                except OSError:
                    pass
                self._sock = None

    def _cleanup_ffmpeg(self) -> None:
        proc = self._ffmpeg
        self._ffmpeg = None
        if proc is None:
            return
        if proc.stdin is not None:
            try:
                proc.stdin.flush()
                proc.stdin.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
        if proc.returncode not in (0, None) and proc.stderr is not None:
            err = proc.stderr.read().decode("utf-8", errors="replace").strip()
            if err:
                self._error = RuntimeError(f"ffmpeg exited ({proc.returncode}): {err}")

    def start(self, *, timeout: float = 10.0) -> float:
        """Start recording in a background thread and wait until the first frame is written."""
        self._stop_event.clear()
        self._started_event.clear()
        self._error = None
        self._thread = threading.Thread(target=self._run_loop, name="wayland-screencopy-rec", daemon=True)
        self._thread.start()
        if not self._started_event.wait(timeout=timeout):
            self.stop()
            raise TimeoutError(f"Timed out waiting for first screencopy frame from '{self.output_name}'.")
        if self._error is not None:
            self.stop()
            raise RuntimeError(f"Recorder failed to start: {self._error}") from self._error
        return self.start_monotonic

    def stop(self) -> int:
        """Stop recording, finalize the video container, and return total captured frames."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=20.0)
            self._thread = None
        if self._error is not None:
            raise RuntimeError(f"Recorder encountered an error: {self._error}") from self._error
        return self.frames_captured


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Record a named Wayland output via zwlr_screencopy_v1.")
    parser.add_argument("output_name", help="Wayland output name (e.g. OMADIVE-DEMO)")
    parser.add_argument("video_path", type=Path, help="Output MP4/MKV path")
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds to record (0 = until Ctrl+C)")
    args = parser.parse_args()

    rec = WaylandOutputRecorder(args.output_name, args.video_path, fps=args.fps)
    rec.start()
    print(f"Recording {args.output_name} -> {args.video_path}...", flush=True)

    stop_flag = False

    def _on_sig(_signum: int, _frame: object) -> None:
        nonlocal stop_flag
        stop_flag = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    deadline = time.monotonic() + args.duration if args.duration > 0 else None
    while not stop_flag:
        if deadline is not None and time.monotonic() >= deadline:
            break
        time.sleep(0.05)

    frames = rec.stop()
    print(f"Done: {frames} captured frames -> {args.video_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
