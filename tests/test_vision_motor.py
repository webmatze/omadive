"""Tests for Issue #6: pluggable live vision-motor workers (Dexter-1 / Valen-Decision-1.5) via WebSocket & MCP."""

from __future__ import annotations

import asyncio
import base64
import json
import shutil
import socket
import subprocess
from types import SimpleNamespace
from typing import Any

import mcp.types as mcp_types
import pytest
import uvicorn
import websockets
from mcp.server.lowlevel import Server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount

from omadive.agent import ConfirmationRequest, DesktopAgent
from omadive.config import FastPathConfig, MotorConfig, OmadiveConfig, SafetyConfig, load_config
from omadive.daemon import OmadiveDaemon
from omadive.doctor import run_doctor
from omadive.motor import (
    MCPVisionMotorClient,
    MotorStepAction,
    VisionMotorClient,
    VisionMotorRunner,
    WebSocketVisionMotorClient,
    abort_active_motor_runs,
    create_vision_motor_client,
    discover_omarchy_motor_endpoint,
    parse_motor_action,
    resolve_motor_endpoint,
)
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.tools import create_default_registry
from omadive.tools.motor import set_default_motor_config
from omadive.tools.pointer import OverlayTarget
from omadive.tools.vision import CaptureRegion


class _FakeVirtualPointer:
    """In-memory WaylandVirtualPointer double tracking connect/move/press/release/scroll/close."""

    def __init__(self, cursor_state: dict[str, int]) -> None:
        self.cursor = cursor_state
        self.connected = False
        self.closed = False
        self.events: list[tuple[Any, ...]] = []
        self.held: set[str] = set()
        self.released_buttons: list[str] = []

    def connect(self) -> None:
        self.connected = True
        self.events.append(("connect",))

    def move_absolute(self, x: int, y: int, x_extent: int, y_extent: int) -> None:
        self.cursor["x"] = x
        self.cursor["y"] = y
        self.events.append(("move", x, y, x_extent, y_extent))

    def button_press(self, button: str = "left") -> None:
        self.held.add(button)
        self.events.append(("press", button))

    def button_release(self, button: str = "left") -> None:
        self.held.discard(button)
        self.released_buttons.append(button)
        self.events.append(("release", button))

    def scroll(self, *, vertical: int = 0, horizontal: int = 0, step_px: float = 15.0) -> None:
        self.events.append(("scroll", vertical, horizontal))

    def close(self) -> None:
        self.closed = True
        self.events.append(("close",))


def _sample_region() -> CaptureRegion:
    return CaptureRegion(
        scope="active_window",
        x=100,
        y=50,
        width=1000,
        height=500,
        monitor="DP-1",
        window_class="pavucontrol",
        window_title="Volume Control",
    )


def _sample_monitors() -> list[dict[str, Any]]:
    return [{"name": "DP-1", "x": 0, "y": 0, "width": 1920, "height": 1080, "scale": 1.0, "focused": True}]


# ---------------------------------------------------------------------------
# 1. Action Parsing (Dexter-1 & Valen-Decision-1.5 schemas)
# ---------------------------------------------------------------------------

def test_parse_motor_action_supports_dexter_and_valen_bbox_schemas() -> None:
    # Valen-Decision-1.5 single-forward-pass decision + 0..1 normalized bbox
    valen = parse_motor_action(
        {
            "decision": "left_click",
            "bbox": [0.2, 0.4, 0.4, 0.6],
            "confidence": 0.91,
            "reason": "Volume slider handle",
        }
    )
    assert valen.action == "click"
    assert valen.bbox == pytest.approx((200.0, 400.0, 400.0, 600.0))
    assert valen.x == pytest.approx(300.0)
    assert valen.y == pytest.approx(500.0)
    assert valen.confidence == pytest.approx(0.91)

    # Dexter-1 style drag in 0..1000 normalized coordinates
    dexter = parse_motor_action(
        {"action": "drag_mouse", "x": 250, "y": 500, "end_x": 750, "end_y": 500, "confidence": 0.96}
    )
    assert dexter.action == "drag"
    assert (dexter.x, dexter.y, dexter.end_x, dexter.end_y) == (250.0, 500.0, 750.0, 500.0)

    # Abstain flag overrides action
    abst = parse_motor_action({"abstain": True, "reason": "ambiguous UI target"})
    assert abst.action == "abstain"
    assert "ambiguous" in abst.reason

    # Full-frame unit bbox [0, 0, 1, 1] normalizes to 0..1000 and keys list joins with '+'
    full_bbox = parse_motor_action({"decision": "click", "bbox": [0, 0, 1, 1]})
    assert full_bbox.bbox == pytest.approx((0.0, 0.0, 1000.0, 1000.0))
    assert (full_bbox.x, full_bbox.y) == pytest.approx((500.0, 500.0))

    key_list = parse_motor_action({"action": "hotkey", "keys": ["ctrl", "shift", "t"]})
    assert key_list.action == "key"
    assert key_list.key == "ctrl+shift+t"

    # Non-finite confidence and coordinates must be rejected
    with pytest.raises(ValueError, match="non-finite confidence"):
        parse_motor_action({"action": "click", "x": 500, "y": 500, "confidence": float("nan")})
    with pytest.raises(ValueError, match="non-finite coordinate"):
        parse_motor_action({"action": "move", "x": float("inf"), "y": 500})

    with pytest.raises(ValueError, match="Unsupported vision-motor action"):
        parse_motor_action({"action": "teleport"})


# ---------------------------------------------------------------------------
# 2. Live WebSocket Mock Server Integration (Dexter-1 Slider Drag Loop)
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_websocket_vision_motor_end_to_end_slider_drag(monkeypatch: pytest.MonkeyPatch) -> None:
    received_messages: list[dict[str, Any]] = []
    received_headers: list[str | None] = []
    scripted = [
        {"action": "press", "x": 200, "y": 500, "button": "left", "confidence": 0.95},
        {"action": "move", "x": 500, "y": 500, "confidence": 0.94},
        {"action": "release", "x": 500, "y": 500, "button": "left", "confidence": 0.97},
        {"action": "done", "reason": "Slider moved to 50%"},
    ]

    async def ws_handler(websocket: Any) -> None:
        req_headers = getattr(getattr(websocket, "request", None), "headers", None)
        received_headers.append(req_headers.get("Authorization") if req_headers else None)
        idx = 0
        async for raw in websocket:
            msg = json.loads(raw)
            received_messages.append(msg)
            if msg.get("type") == "frame":
                reply = scripted[min(idx, len(scripted) - 1)]
                idx += 1
                await websocket.send(json.dumps(reply))
            elif msg.get("type") == "stop":
                break

    async with websockets.serve(ws_handler, "127.0.0.1", 0) as server:
        port = server.sockets[0].getsockname()[1]
        monkeypatch.setenv("TEST_MOTOR_TOKEN", "tailnet-secret-token")
        cfg = MotorConfig(
            endpoint=f"ws://127.0.0.1:{port}/ws",
            transport="auto",
            model_hint="dexter-1",
            api_key_env="TEST_MOTOR_TOKEN",
            target_fps=30.0,
            max_steps=10,
        )
        client = create_vision_motor_client(cfg)
        assert isinstance(client, WebSocketVisionMotorClient)

        cursor = {"x": 200, "y": 200}
        pointer = _FakeVirtualPointer(cursor)
        overlays: list[OverlayTarget] = []

        async def fake_capture(_region: CaptureRegion, _max_w: int) -> tuple[bytes, str]:
            return b"\xff\xd8\xff\xe0fake-jpeg", "image/jpeg"

        async def fake_cursor() -> dict[str, Any]:
            return dict(cursor)

        async def fake_monitors() -> list[dict[str, Any]]:
            return _sample_monitors()

        async def fake_region(_scope: str) -> CaptureRegion:
            return _sample_region()

        async def fake_overlay(target: OverlayTarget) -> None:
            overlays.append(target)

        runner = VisionMotorRunner(
            client,
            motor_cfg=cfg,
            frame_capturer=fake_capture,
            pointer_factory=lambda: pointer,  # type: ignore[arg-type]
            cursor_getter=fake_cursor,
            monitors_getter=fake_monitors,
            region_resolver=fake_region,
            overlay_emitter=fake_overlay,
        )
        result = await runner.run("Drag volume slider to 50%", scope="active_window")

    assert result.completed is True
    assert result.abstained is False
    assert result.aborted is False
    assert result.takeover is False
    assert result.transport == "websocket"
    assert result.steps == 4
    assert "50%" in result.reason
    assert received_headers == ["Bearer tailnet-secret-token"]
    assert received_messages[0]["type"] == "start"
    assert received_messages[0]["protocol"] == "omadive-motor-v1"
    frame_msgs = [m for m in received_messages if m.get("type") == "frame"]
    assert len(frame_msgs) == 4
    assert base64.b64decode(frame_msgs[0]["image_base64"]).startswith(b"\xff\xd8")
    assert received_messages[-1] == {"type": "stop", "reason": "completed"}

    # Verify virtual pointer pressed, moved, released, and closed cleanly with no stuck buttons,
    # and live runs skip visual overlays so captured frames stay unoccluded.
    assert pointer.held == set()
    assert pointer.closed is True
    assert ("press", "left") in pointer.events
    assert ("release", "left") in pointer.events
    assert overlays == []


# ---------------------------------------------------------------------------
# 3. Live Streamable HTTP MCP Mock Server Integration (Valen-Decision-1.5)
# ---------------------------------------------------------------------------

def _pick_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


@pytest.mark.asyncio
async def test_mcp_streamable_http_vision_motor_end_to_end_with_valen_bbox() -> None:
    mcp_calls: list[dict[str, Any]] = []

    async def list_tools(_ctx: Any, _params: Any) -> mcp_types.ListToolsResult:
        return mcp_types.ListToolsResult(
            tools=[
                mcp_types.Tool(
                    name="motor_step",
                    description="Single-forward-pass Valen motor decision",
                    input_schema={"type": "object", "properties": {}},
                )
            ]
        )

    async def call_tool(_ctx: Any, params: mcp_types.CallToolRequestParams) -> mcp_types.CallToolResult:
        args = dict(params.arguments or {})
        mcp_calls.append(args)
        if int(args.get("step", 1)) == 1:
            payload: dict[str, Any] = {
                "decision": "click",
                "bbox": [0.4, 0.2, 0.6, 0.4],
                "confidence": 0.89,
                "reason": "Apply button",
            }
        else:
            payload = {"decision": "done", "reason": "Apply button clicked"}
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type="text", text=json.dumps(payload))],
            structured_content=payload,
            is_error=False,
        )

    server = Server("mock-valen-motor", on_list_tools=list_tools, on_call_tool=call_tool)

    session_mgr = StreamableHTTPSessionManager(app=server, stateless=True)

    async def handle_mcp(scope: Any, receive: Any, send: Any) -> None:
        await session_mgr.handle_request(scope, receive, send)

    app = Starlette(routes=[Mount("/mcp", app=handle_mcp)])
    port = _pick_free_port()
    uv_config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    uv_server = uvicorn.Server(uv_config)

    async with session_mgr.run():
        serve_task = asyncio.create_task(uv_server.serve())
        try:
            for _ in range(50):
                if uv_server.started:
                    break
                await asyncio.sleep(0.02)

            cfg = MotorConfig(
                endpoint=f"http://127.0.0.1:{port}/mcp",
                transport="auto",
                model_hint="valen-decision-1.5",
                target_fps=30.0,
                max_steps=5,
            )
            client = create_vision_motor_client(cfg)
            assert isinstance(client, MCPVisionMotorClient)

            cursor = {"x": 150, "y": 150}
            pointer = _FakeVirtualPointer(cursor)
            overlays: list[OverlayTarget] = []

            runner = VisionMotorRunner(
                client,
                motor_cfg=cfg,
                frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"fake-jpg", "image/jpeg")),
                pointer_factory=lambda: pointer,  # type: ignore[arg-type]
                cursor_getter=lambda: asyncio.sleep(0, result=dict(cursor)),
                monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
                region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
                overlay_emitter=lambda t: asyncio.sleep(0, result=overlays.append(t)),
            )
            result = await runner.run("Click Apply button")
        finally:
            uv_server.should_exit = True
            await serve_task

    assert result.completed is True
    assert result.transport == "mcp"
    assert result.steps == 2
    assert len(mcp_calls) == 2
    assert mcp_calls[0]["model_hint"] == "valen-decision-1.5"
    # Live run skips overlays to avoid occluding frames; virtual pointer clicked and released cleanly
    assert overlays == []
    assert ("press", "left") in pointer.events
    assert ("release", "left") in pointer.events
    assert pointer.held == set()


# ---------------------------------------------------------------------------
# 4. Safety Guards: Physical Takeover, Kill-Switch Abort, Abstain, Preview Mode
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_physical_mouse_takeover_detected_before_first_move_and_releases_held_button() -> None:
    ended_reasons: list[str] = []

    class _HoldingClient(VisionMotorClient):
        transport_name = "mock"
        endpoint = "ws://mock"

        async def start_session(self, task: str, *, region: CaptureRegion, metadata: dict[str, Any] | None = None) -> None:
            pass

        async def next_action(
            self, frame_bytes: bytes, *, mime_type: str, step: int, cursor_norm: tuple[int, int] | None = None
        ) -> MotorStepAction:
            if step == 1:
                return MotorStepAction(action="press", x=200.0, y=500.0, button="left", confidence=0.95)
            return MotorStepAction(action="move", x=800.0, y=500.0, confidence=0.95)

        async def end_session(self, reason: str = "completed") -> None:
            ended_reasons.append(reason)

    cursor = {"x": 300, "y": 300}
    pointer = _FakeVirtualPointer(cursor)

    async def shifting_cursor() -> dict[str, Any]:
        # After step 1 presses & moves the cursor, simulate the user physically grabbing the mouse!
        if ("press", "left") in pointer.events:
            return {"x": cursor["x"] + 180, "y": cursor["y"] + 40}
        return dict(cursor)

    runner = VisionMotorRunner(
        _HoldingClient(),
        motor_cfg=MotorConfig(target_fps=30.0, max_steps=10),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer,  # type: ignore[arg-type]
        cursor_getter=shifting_cursor,
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda _t: asyncio.sleep(0),
    )
    res = await runner.run("Drag slider")
    assert res.takeover is True
    assert res.completed is False
    assert "physical mouse takeover" in res.reason.lower()
    # CRITICAL SAFETY GUARANTEE: held left mouse button MUST be released on takeover!
    assert pointer.held == set()
    assert "left" in pointer.released_buttons
    assert pointer.closed is True
    assert ended_reasons == ["physical_takeover"]

    # Also verify takeover during step 1 inference (BEFORE the worker ever issued a move!)
    step1_cursor = {"x": 100, "y": 100}
    pointer_step1 = _FakeVirtualPointer(step1_cursor)

    async def step1_move_during_infer(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        # User moves mouse physically while step 1 inference is running
        step1_cursor["x"] = 350
        return {"action": "click", "x": 500, "y": 500, "confidence": 0.95}

    runner_step1 = VisionMotorRunner(
        MCPVisionMotorClient("http://127.0.0.1:8767/mcp", tool_caller=step1_move_during_infer),
        motor_cfg=MotorConfig(target_fps=30.0, max_steps=5),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer_step1,  # type: ignore[arg-type]
        cursor_getter=lambda: asyncio.sleep(0, result=dict(step1_cursor)),
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda _t: asyncio.sleep(0),
    )
    res_step1 = await runner_step1.run("Click button")
    assert res_step1.takeover is True
    assert ("press", "left") not in pointer_step1.events


@pytest.mark.asyncio
async def test_kill_switch_abort_reraises_outer_cancel_cancels_inflight_and_releases_buttons(tmp_path: Any) -> None:
    step2_started = asyncio.Event()
    step2_cancelled = False

    class _SlowClient(VisionMotorClient):
        transport_name = "mock"
        endpoint = "ws://tailnet-gpu"

        async def start_session(self, task: str, *, region: CaptureRegion, metadata: dict[str, Any] | None = None) -> None:
            pass

        async def next_action(
            self, frame_bytes: bytes, *, mime_type: str, step: int, cursor_norm: tuple[int, int] | None = None
        ) -> MotorStepAction:
            nonlocal step2_cancelled
            if step == 1:
                return MotorStepAction(action="press", x=300.0, y=500.0, button="left", confidence=0.95)
            step2_started.set()
            try:
                await asyncio.sleep(10.0)
            except asyncio.CancelledError:
                step2_cancelled = True
                raise
            return MotorStepAction(action="done")

        async def end_session(self, reason: str = "completed") -> None:
            pass

    cursor = {"x": 300, "y": 300}
    pointer = _FakeVirtualPointer(cursor)
    runner = VisionMotorRunner(
        _SlowClient(),
        motor_cfg=MotorConfig(target_fps=30.0, max_steps=10),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer,  # type: ignore[arg-type]
        cursor_getter=lambda: asyncio.sleep(0, result=dict(cursor)),
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda _t: asyncio.sleep(0),
    )

    # Simulate daemon's real abort path: _active_run_task is running AND daemon calls abort_current_action()
    # (which sets the abort event AND cancels _active_run_task). Outer CancelledError MUST propagate!
    after_run_executed = False

    async def agent_like_wrapper() -> None:
        nonlocal after_run_executed
        await runner.run("Slow remote drag")
        after_run_executed = True

    daemon = OmadiveDaemon(
        OmadiveConfig(socket_path=tmp_path / "abort.sock", safety=SafetyConfig(osd_feedback=False, audit_log=False))
    )
    active_task = asyncio.create_task(agent_like_wrapper())
    daemon._active_run_task = active_task

    await asyncio.wait_for(step2_started.wait(), timeout=2.0)
    await daemon.abort_current_action()

    assert active_task.cancelled() is True
    assert after_run_executed is False  # Agent loop MUST NOT continue after abort!
    assert step2_cancelled is True      # In-flight worker coroutine MUST be cancelled, not orphaned!
    assert pointer.held == set()
    assert "left" in pointer.released_buttons
    assert pointer.closed is True
    assert abort_active_motor_runs() == 0


@pytest.mark.asyncio
async def test_slow_pointer_cancel_never_presses_after_close_or_leaks_held_button() -> None:
    import time as _time

    press_entered = asyncio.Event()
    loop = asyncio.get_running_loop()

    class _SlowPressPointer(_FakeVirtualPointer):
        def button_press(self, button: str = "left") -> None:
            loop.call_soon_threadsafe(press_entered.set)
            _time.sleep(0.08)
            assert not self.closed, "button_press executed after pointer.close()!"
            super().button_press(button)

    cursor = {"x": 300, "y": 300}
    pointer = _SlowPressPointer(cursor)

    async def press_caller(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {"action": "press", "x": 300, "y": 500, "button": "left", "confidence": 0.95}

    runner = VisionMotorRunner(
        MCPVisionMotorClient("http://127.0.0.1:8767/mcp", tool_caller=press_caller),
        motor_cfg=MotorConfig(target_fps=30.0, max_steps=5),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer,  # type: ignore[arg-type]
        cursor_getter=lambda: asyncio.sleep(0, result=dict(cursor)),
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda _t: asyncio.sleep(0),
    )

    task = asyncio.create_task(runner.run("Press slowly"))
    await asyncio.wait_for(press_entered.wait(), timeout=2.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert pointer.closed is True
    assert pointer.held == set()
    # Close MUST be the final event (never press-after-close), and if pressed it was released before close
    assert pointer.events[-1] == ("close",)
    if ("press", "left") in pointer.events:
        assert pointer.events.index(("release", "left")) > pointer.events.index(("press", "left"))
        assert pointer.events.index(("close",)) > pointer.events.index(("release", "left"))


@pytest.mark.asyncio
async def test_keyboard_blocked_by_default_confidence_abstain_and_preview_stops_after_first_step() -> None:
    cursor = {"x": 100, "y": 100}

    # 1. Worker keyboard actions (`type` / `key`) are blocked by default and escalate as abstained
    typed: list[str] = []
    keys_sent: list[str] = []

    async def kb_caller(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {"action": "type", "text": "rm -rf /", "confidence": 0.99}

    pointer_kb = _FakeVirtualPointer(cursor)
    runner_kb = VisionMotorRunner(
        MCPVisionMotorClient("http://127.0.0.1:8767/mcp", tool_caller=kb_caller),
        motor_cfg=MotorConfig(allow_keyboard=False, target_fps=30.0),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer_kb,  # type: ignore[arg-type]
        cursor_getter=lambda: asyncio.sleep(0, result=dict(cursor)),
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda _t: asyncio.sleep(0),
        text_typer=lambda t: asyncio.sleep(0, result={"typed": typed.append(t)}),
        key_presser=lambda k: asyncio.sleep(0, result={"key": keys_sent.append(k)}),
    )
    res_kb = await runner_kb.run("Type something")
    assert res_kb.abstained is True
    assert res_kb.completed is False
    assert "allow_keyboard" in res_kb.reason
    assert typed == [] and keys_sent == []

    # 2. Low confidence triggers abstain escalation before clicking
    async def low_conf_caller(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        return {"action": "click", "x": 500, "y": 500, "confidence": 0.15}

    pointer = _FakeVirtualPointer(cursor)
    client = MCPVisionMotorClient("http://127.0.0.1:8767/mcp", tool_caller=low_conf_caller)
    runner = VisionMotorRunner(
        client,
        motor_cfg=MotorConfig(min_confidence=0.4, target_fps=30.0),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer,  # type: ignore[arg-type]
        cursor_getter=lambda: asyncio.sleep(0, result=dict(cursor)),
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda _t: asyncio.sleep(0),
    )
    res_low = await runner.run("Click uncertain target")
    assert res_low.abstained is True
    assert res_low.completed is False
    assert ("press", "left") not in pointer.events

    # 3. Preview-only (`--show`) renders Valen bbox overlay and stops after the FIRST actionable step!
    preview_calls = 0

    async def preview_caller(_name: str, _args: dict[str, Any]) -> dict[str, Any]:
        nonlocal preview_calls
        preview_calls += 1
        # Worker keeps returning click on the unchanged screen — preview MUST stop after step 1!
        return {"decision": "click", "bbox": [0.4, 0.2, 0.6, 0.4], "confidence": 0.92}

    pointer_preview = _FakeVirtualPointer(cursor)
    overlays: list[OverlayTarget] = []
    runner_preview = VisionMotorRunner(
        MCPVisionMotorClient("http://127.0.0.1:8767/mcp", tool_caller=preview_caller),
        motor_cfg=MotorConfig(target_fps=30.0, max_steps=40),
        frame_capturer=lambda _r, _w: asyncio.sleep(0, result=(b"jpg", "image/jpeg")),
        pointer_factory=lambda: pointer_preview,  # type: ignore[arg-type]
        cursor_getter=lambda: asyncio.sleep(0, result=dict(cursor)),
        monitors_getter=lambda: asyncio.sleep(0, result=_sample_monitors()),
        region_resolver=lambda _s: asyncio.sleep(0, result=_sample_region()),
        overlay_emitter=lambda t: asyncio.sleep(0, result=overlays.append(t)),
    )
    res_prev = await runner_preview.run("Preview target", preview_only=True)
    assert res_prev.completed is True
    assert res_prev.preview_only is True
    assert res_prev.steps == 1
    assert preview_calls == 1
    assert pointer_preview.connected is False
    assert len(overlays) == 1
    assert overlays[0].kind == "preview"
    assert overlays[0].width >= 190
    assert overlays[0].height >= 95


# ---------------------------------------------------------------------------
# 5. Tailnet / `omarchy models` Discovery, Config, Doctor, and Agent Safety Gate
# ---------------------------------------------------------------------------

def test_discover_omarchy_motor_endpoint_supports_tailnet_and_validates_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_status = {
        "models": {
            "qwen2.5:7b": {"kind": "text", "running": True, "port": 11434},
            "dexter-stopped": {"kind": "motor", "running": False, "port": 8765},
            "dexter-1-tailnet": {
                "kind": "vla",
                "running": True,
                "tailnet_host": "rtx4090.tailnet.ts.net",
                "port": 8766,
                "transport": "websocket",
                "model": "dexter-1-0.8b",
            },
        }
    }
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/omarchy" if name == "omarchy" else None)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=json.dumps(fake_status), stderr=""),
    )

    found = discover_omarchy_motor_endpoint("dexter-1")
    assert found == ("ws://rtx4090.tailnet.ts.net:8766/ws", "websocket", "dexter-1-0.8b")

    ep, transport, model = resolve_motor_endpoint(MotorConfig(endpoint="auto", model_hint="dexter-1"))
    assert ep == "ws://rtx4090.tailnet.ts.net:8766/ws"
    assert transport == "websocket"
    assert model == "dexter-1-0.8b"

    with pytest.raises(ValueError, match="Unsupported vision-motor endpoint scheme"):
        resolve_motor_endpoint(MotorConfig(endpoint="ftp://bad-host:21"))

    with pytest.raises(ValueError, match="WebSocket motor transport requires"):
        resolve_motor_endpoint(MotorConfig(endpoint="http://127.0.0.1:8767/mcp", transport="websocket"))

    # Env overrides in load_config
    monkeypatch.setenv("OMADIVE_MOTOR_ENDPOINT", "ws://gpu-box.tailnet.ts.net:8766/ws")
    monkeypatch.setenv("OMADIVE_MOTOR_TRANSPORT", "websocket")
    monkeypatch.setenv("OMADIVE_MOTOR_MODEL", "dexter-1")
    monkeypatch.setenv("OMADIVE_MOTOR_FPS", "12.5")
    monkeypatch.setenv("OMADIVE_MOTOR_MAX_STEPS", "60")
    monkeypatch.setenv("OMADIVE_MOTOR_MIN_CONFIDENCE", "0.45")
    cfg = load_config()
    assert cfg.motor.endpoint == "ws://gpu-box.tailnet.ts.net:8766/ws"
    assert cfg.motor.transport == "websocket"
    assert cfg.motor.target_fps == pytest.approx(12.5)
    assert cfg.motor.max_steps == 60
    assert cfg.motor.min_confidence == pytest.approx(0.45)

    monkeypatch.setenv("OMADIVE_MOTOR_TRANSPORT", "carrier-pigeon")
    with pytest.raises(ValueError, match="OMADIVE_MOTOR_TRANSPORT"):
        load_config()


def test_doctor_reports_vision_motor_status(monkeypatch: pytest.MonkeyPatch) -> None:
    # Unconfigured motor worker is optional -> OK
    checks_default = {c.name: c for c in run_doctor(OmadiveConfig())}
    assert checks_default["vision_motor"].status == "ok"
    assert "optional" in checks_default["vision_motor"].detail.lower()

    # Configured valid endpoint + grim present -> OK
    real_which = shutil.which
    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/grim" if name == "grim" else real_which(name))
    cfg_ok = OmadiveConfig(motor=MotorConfig(endpoint="ws://127.0.0.1:8766/ws", model_hint="dexter-1"))
    checks_ok = {c.name: c for c in run_doctor(cfg_ok)}
    assert checks_ok["vision_motor"].status == "ok"
    assert "websocket worker configured" in checks_ok["vision_motor"].detail

    # Configured invalid endpoint -> fail with actionable hint
    cfg_bad = OmadiveConfig(motor=MotorConfig(endpoint="ftp://invalid"))
    checks_bad = {c.name: c for c in run_doctor(cfg_bad)}
    assert checks_bad["vision_motor"].status == "fail"
    assert "OMADIVE_MOTOR_ENDPOINT" in checks_bad["vision_motor"].hint


@pytest.mark.asyncio
async def test_agent_enforces_confirm_pointer_gate_on_run_vision_motor() -> None:
    registry = create_default_registry()
    assert registry.get("run_vision_motor") is not None

    confirm_seen: list[ConfirmationRequest] = []

    class _MotorCallingLLM(LLMProvider):
        name = "stub"
        supports_native_audio = False

        def __init__(self) -> None:
            self._calls = 0

        async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
            self._calls += 1
            if self._calls == 1:
                return ProviderTurn(
                    tool_calls=[ToolCall(id="call-1", name="run_vision_motor", arguments={"task": "Drag slider"})]
                )
            return ProviderTurn(text="Skipped because confirmation was denied.")

    async def reject_confirm(req: ConfirmationRequest) -> bool:
        confirm_seen.append(req)
        return False

    cfg = OmadiveConfig(
        safety=SafetyConfig(confirm_pointer=True, audit_log=False),
        fast_path=FastPathConfig(enabled=False),
        motor=MotorConfig(endpoint="ws://127.0.0.1:8766/ws"),
    )
    set_default_motor_config(cfg.motor)
    agent = DesktopAgent(config=cfg, registry=registry, llm_provider=_MotorCallingLLM(), on_confirm=reject_confirm)
    result = await agent.run_text("Drag the slider")
    assert len(confirm_seen) == 1
    assert confirm_seen[0].tool == "run_vision_motor"
    assert result.actions[0]["ok"] is False
    assert "rejected" in (result.actions[0].get("error") or "").lower()
