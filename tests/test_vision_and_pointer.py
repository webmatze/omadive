"""Tests for Phase 2B: AT-SPI perception, window-scoped grim vision, multimodal providers, Wayland virtual pointer, physical takeover, and click-through overlays."""

from __future__ import annotations

import asyncio
import contextlib
import json
import socket
import struct
import threading
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from omadive.agent import DesktopAgent
from omadive.config import OmadiveConfig, SafetyConfig
from omadive.daemon import OmadiveDaemon, send_daemon_command
from omadive.mcp_server import create_mcp_server
from omadive.providers.anthropic import messages_to_anthropic_messages
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall, ToolResponse
from omadive.providers.gemini import messages_to_gemini_contents
from omadive.providers.openai_compat import messages_to_openai_messages
from omadive.tools import ToolRegistry, ToolRisk, create_default_registry
from omadive.tools import pointer as pointer_mod
from omadive.tools import vision as vision_mod
from omadive.tools.pointer import OverlayTarget, PhysicalTakeoverError
from omadive.tools.vision import (
    CaptureRegion,
    desktop_logical_bounds,
    monitor_logical_bounds,
)
from omadive.wayland_pointer import (
    VIRTUAL_POINTER_MANAGER_IFACE,
    WaylandVirtualPointer,
    probe_virtual_pointer_support,
    wl_fixed,
    wl_pack_msg,
    wl_pack_string,
)


def test_coordinate_mapping_with_fractional_scaling_and_multi_monitor() -> None:
    # 4K display at 1.5x scale -> logical 2560x1440; vertical monitor rotated 90 deg -> 1080x1920
    monitors = [
        {"name": "DP-1", "x": 0, "y": 0, "width": 3840, "height": 2160, "scale": 1.5, "transform": 0, "focused": True},
        {"name": "DP-2", "x": 2560, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "transform": 1, "focused": False},
    ]
    assert monitor_logical_bounds(monitors[0]) == (0, 0, 2560, 1440)
    assert monitor_logical_bounds(monitors[1]) == (2560, 0, 1080, 1920)
    assert desktop_logical_bounds(monitors) == (0, 0, 3640, 1920)

    region = CaptureRegion(scope="active_window", x=100, y=50, width=1000, height=500)
    assert region.to_grim_geometry() == "100,50 1000x500"
    lx, ly = region.norm_to_logical(500, 500)
    assert abs(lx - 600) <= 1 and abs(ly - 300) <= 1
    assert region.logical_to_norm(600, 300) == (500, 500)


@pytest.mark.asyncio
async def test_capture_screen_and_atspi_ui_elements(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_hyprctl(*args: str) -> Any:
        if args == ("monitors",):
            return [{"name": "DP-1", "x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "focused": True}]
        if args == ("activewindow",):
            return {"address": "0xabc", "class": "firefox", "title": "GitHub", "at": [20, 40], "size": [1200, 800]}
        return {}

    captured_cmds: list[list[str]] = []

    async def fake_run(cmd: list[str], **_kw: Any) -> tuple[int, str, str]:
        captured_cmds.append(cmd)
        if cmd[0].endswith("grim"):
            Path(cmd[-1]).write_bytes(b"\x89PNG\r\n\x1a\nfake-png")
            return 0, "", ""
        if cmd[0].endswith("magick"):
            Path(cmd[-1]).write_bytes(b"\xff\xd8\xff\xe0fake-jpeg")
            return 0, "", ""
        if "_atspi_dump.py" in " ".join(cmd):
            return (
                0,
                json.dumps(
                    {
                        "available": True,
                        "apps": ["firefox"],
                        "count": 1,
                        "elements": [
                            {
                                "id": 1,
                                "app": "firefox",
                                "role": "push button",
                                "name": "Submit",
                                "focused": False,
                                "bounds": {"x": 600, "y": 400, "width": 80, "height": 40},
                                "center": {"x": 640, "y": 420},
                            }
                        ],
                    }
                ),
                "",
            )
        return 0, "", ""

    monkeypatch.setattr(vision_mod, "hyprctl_json", fake_hyprctl)
    monkeypatch.setattr(vision_mod, "run_subprocess", fake_run)
    monkeypatch.setattr(vision_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    reg = create_default_registry()

    # 1. Window-scoped capture_screen attaches transient image_bytes without leaking into to_dict()
    cap = await reg.execute("capture_screen", {"scope": "active_window"})
    assert cap.ok
    assert cap.image_bytes == b"\xff\xd8\xff\xe0fake-jpeg"
    assert cap.image_mime_type == "image/jpeg"
    assert "_image_bytes" not in cap.to_dict().get("result", {})
    assert any("-g" in c and "20,40 1200x800" in c for c in captured_cmds)

    # 2. AT-SPI get_ui_elements enriches elements with normalized 0..1000 coordinates
    ui = await reg.execute("get_ui_elements", {"query": "Submit"})
    assert ui.ok and ui.result["count"] == 1
    elem = ui.result["elements"][0]
    assert elem["name"] == "Submit"
    assert 0 <= elem["norm_center"]["x"] <= 1000
    assert 0 <= elem["norm_center"]["y"] <= 1000


def test_multimodal_tool_image_conversion_across_all_providers() -> None:
    fake_jpg = b"\xff\xd8\xff\xe0img"
    msgs = [
        Message(role="user", text="Click Submit"),
        Message(role="assistant", tool_calls=[ToolCall(id="c1", name="capture_screen", arguments={})]),
        Message(
            role="tool",
            tool_responses=[
                ToolResponse(
                    call_id="c1",
                    name="capture_screen",
                    payload={"ok": True, "region": {"scope": "active_window"}},
                    image_bytes=fake_jpg,
                    image_mime_type="image/jpeg",
                )
            ],
        ),
    ]

    # Gemini attaches inline image part in tool turn
    gem = messages_to_gemini_contents(msgs)
    assert len(gem[2].parts) == 2

    # OpenAI emits tool response followed by user image_url message
    oai = messages_to_openai_messages("sys", msgs)
    assert oai[-1]["role"] == "user"
    assert any(p.get("type") == "image_url" for p in oai[-1]["content"])

    # Anthropic embeds base64 image block directly inside tool_result content
    anth = messages_to_anthropic_messages(msgs)
    tr_block = anth[-1]["content"][0]
    assert tr_block["type"] == "tool_result"
    assert any(b.get("type") == "image" for b in tr_block["content"])


@pytest.mark.asyncio
async def test_mcp_returns_image_content_for_capture_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    reg = ToolRegistry()

    async def fake_cap() -> dict[str, Any]:
        return {
            "region": {"scope": "active_window"},
            "_image_bytes": b"\xff\xd8\xff\xe0mcp-img",
            "_image_mime_type": "image/jpeg",
        }

    reg.register(name="capture_screen", description="cap", parameters={"type": "object", "properties": {}}, handler=fake_cap, risk=ToolRisk.READ)
    server = create_mcp_server(reg)

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        c_read, c_write = client_streams
        s_read, s_write = server_streams
        stask = asyncio.create_task(server.run(s_read, s_write, server.create_initialization_options()))
        try:
            async with ClientSession(c_read, c_write) as session:
                await session.initialize()
                res = await session.call_tool("capture_screen", {})
                assert not res.is_error
                types_seen = [c.type for c in res.content]
                assert "text" in types_seen and "image" in types_seen
        finally:
            stask.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await stask


def test_wayland_virtual_pointer_wire_protocol_handshake_and_events(tmp_path: Path) -> None:
    """Spin up a minimal mock Wayland compositor socket and verify zwlr_virtual_pointer_v1 packets."""
    sock_path = tmp_path / "wayland-test"
    received_ops: list[tuple[int, int]] = []
    ready = threading.Event()

    def _mock_compositor() -> None:
        srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        srv.bind(str(sock_path))
        srv.listen(2)
        ready.set()
        for _ in range(2):
            conn, _ = srv.accept()
            conn.settimeout(2.0)
            buf = b""
            try:
                while True:
                    chunk = conn.recv(4096)
                    if not chunk:
                        break
                    buf += chunk
                    while len(buf) >= 8:
                        oid, sz_op = struct.unpack("<II", buf[:8])
                        sz, op = sz_op >> 16, sz_op & 0xFFFF
                        if len(buf) < sz:
                            break
                        payload = buf[8:sz]
                        buf = buf[sz:]
                        received_ops.append((oid, op))
                        if oid == 1 and op == 1:
                            # get_registry -> advertise zwlr_virtual_pointer_manager_v1
                            reg_id = struct.unpack("<I", payload[:4])[0]
                            g_payload = struct.pack("<I", 30) + wl_pack_string(VIRTUAL_POINTER_MANAGER_IFACE) + struct.pack("<I", 2)
                            conn.sendall(wl_pack_msg(reg_id, 0, g_payload))
                        elif oid == 1 and op == 0:
                            # sync -> callback.done
                            cb_id = struct.unpack("<I", payload[:4])[0]
                            conn.sendall(wl_pack_msg(cb_id, 0, struct.pack("<I", 0)))
            except OSError:
                pass
            finally:
                conn.close()
        srv.close()

    t = threading.Thread(target=_mock_compositor, daemon=True)
    t.start()
    ready.wait(timeout=2.0)

    # 1. Probe detects zwlr_virtual_pointer_manager_v1
    ok, detail = probe_virtual_pointer_support(sock_path)
    assert ok and VIRTUAL_POINTER_MANAGER_IFACE in detail

    # 2. Full virtual pointer lifecycle: move_absolute, press, release, scroll, destroy
    assert wl_fixed(15.0) == 3840
    with WaylandVirtualPointer(sock_path) as vp:
        vp.move_absolute(500, 300, 1920, 1080)
        vp.button_press("left")
        vp.button_release("left")
        vp.scroll(vertical=-3)

    t.join(timeout=2.0)
    # Verify pointer opcodes sent: motion_absolute (1), button (2), frame (4), axis_source (5), axis_discrete (7), destroy (8)
    opcodes = {op for _oid, op in received_ops}
    assert {1, 2, 4, 5, 7, 8}.issubset(opcodes)


@pytest.mark.asyncio
async def test_pointer_tools_preview_mode_physical_takeover_and_daemon_overlay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_hyprctl(*args: str) -> Any:
        if args == ("monitors",):
            return [{"name": "DP-1", "x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "focused": True}]
        if args == ("activewindow",):
            return {"address": "0x1", "class": "firefox", "title": "Docs", "at": [100, 100], "size": [1000, 800]}
        if args == ("cursorpos",):
            return dict(cursor_state)
        return {}

    cursor_state = {"x": 200, "y": 200}
    vp_actions: list[tuple[str, Any]] = []

    class FakeVP:
        def connect(self) -> None:
            vp_actions.append(("connect", None))

        def close(self) -> None:
            vp_actions.append(("close", None))

        def __enter__(self) -> FakeVP:
            self.connect()
            return self

        def __exit__(self, *_a: Any) -> None:
            self.close()

        def move_absolute(self, x: int, y: int, xe: int, ye: int) -> None:
            vp_actions.append(("move", (x, y, xe, ye)))
            cursor_state["x"], cursor_state["y"] = x, y

        def button_press(self, button: str) -> None:
            vp_actions.append(("press", button))

        def button_release(self, button: str) -> None:
            vp_actions.append(("release", button))

        def scroll(self, *, vertical: int = 0, horizontal: int = 0) -> None:
            vp_actions.append(("scroll", (vertical, horizontal)))

    monkeypatch.setattr(vision_mod, "hyprctl_json", fake_hyprctl)
    monkeypatch.setattr(pointer_mod, "hyprctl_json", fake_hyprctl)
    monkeypatch.setattr(pointer_mod, "_create_virtual_pointer", FakeVP)

    overlays: list[OverlayTarget] = []

    async def capture_overlay(target: OverlayTarget) -> None:
        overlays.append(target)

    pointer_mod.set_overlay_callback(capture_overlay)
    try:
        reg = create_default_registry()

        # 1. preview_only highlights overlay WITHOUT invoking virtual pointer
        prev = await reg.execute("click_at", {"x": 500, "y": 500, "label": "Submit", "preview_only": True})
        assert prev.ok and prev.result["preview_only"] is True
        assert vp_actions == []
        assert len(overlays) == 1 and overlays[0].kind == "preview"

        # 2. Normal click_at translates 0..1000 window coords and clicks via virtual pointer
        clk = await reg.execute("click_at", {"x": 500, "y": 500, "button": "left", "clicks": 2})
        assert clk.ok and clk.result["clicked"] is True
        assert ("press", "left") in vp_actions
        assert ("release", "left") in vp_actions

        # 3. Physical takeover during drag_mouse releases mouse button immediately and aborts
        vp_actions.clear()
        orig_move = FakeVP.move_absolute

        def hijacked_move(self: FakeVP, x: int, y: int, xe: int, ye: int) -> None:
            orig_move(self, x, y, xe, ye)
            # Simulate user yanking physical mouse away by 300px after first drag move
            if sum(1 for a in vp_actions if a[0] == "move") >= 2:
                cursor_state["x"] = x + 300

        monkeypatch.setattr(FakeVP, "move_absolute", hijacked_move)
        drag = await reg.execute("drag_mouse", {"start_x": 100, "start_y": 100, "end_x": 900, "end_y": 900, "steps": 5})
        assert not drag.ok
        assert "takeover" in (drag.error or "").lower()
        # Button MUST have been released cleanly in finally block!
        assert ("release", "left") in vp_actions

        # 4. confirm_pointer = True triggers target overlay BEFORE confirmation gate
        overlays.clear()
        confirm_called = False

        async def fake_confirm(_req: Any) -> bool:
            nonlocal confirm_called
            confirm_called = True
            assert len(overlays) >= 1  # overlay was shown before confirm!
            return False

        class ClickProvider(LLMProvider):
            name = "mock"
            supports_native_audio = False

            def __init__(self) -> None:
                self.n = 0

            async def generate(self, **_kw: Any) -> ProviderTurn:
                self.n += 1
                if self.n == 1:
                    return ProviderTurn(tool_calls=[ToolCall(id="1", name="click_at", arguments={"x": 500, "y": 500, "label": "Delete"})])
                return ProviderTurn(text="Cancelled click.")

        cfg = OmadiveConfig(safety=SafetyConfig(confirm_pointer=True, audit_log=False))
        agent = DesktopAgent(config=cfg, registry=reg, llm_provider=ClickProvider(), on_confirm=fake_confirm)
        res = await agent.run_text("Click Delete")
        assert res.ok and confirm_called is True
        assert res.actions[0]["ok"] is False
    finally:
        pointer_mod.set_overlay_callback(None)

    # 5. Daemon broadcasts overlay_target in status snapshot
    sock = tmp_path / "omadive-ov.sock"
    d_cfg = OmadiveConfig(socket_path=sock, safety=SafetyConfig(osd_feedback=False, audit_log=False))
    daemon = OmadiveDaemon(d_cfg)
    await daemon.start()
    try:
        await daemon._on_overlay_target(OverlayTarget(x=400, y=300, label="Click: Search", duration_ms=1500))
        st = await send_daemon_command(sock, {"cmd": "status"})
        assert st["status"]["overlay_target"]["x"] == 400
        assert st["status"]["overlay_target"]["label"] == "Click: Search"
    finally:
        await daemon.close()
