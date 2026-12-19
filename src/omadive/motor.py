"""Pluggable live vision-motor workers (Dexter-1 0.8B / Valen-Decision-1.5) over WebSocket & MCP.

Decouples Omadive's high-level LLM planner from high-frequency visual-motor action models
running on a local CUDA GPU or a remote Tailnet machine (`omarchy models network` / `share`),
while strictly enforcing Omadive's physical mouse takeover guard, held-button release guarantees,
confidence/abstain escalation, click-through target overlays, and `omadive abort` kill-switch.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import shlex
import shutil
import subprocess
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

import websockets

from omadive.config import MotorConfig
from omadive.tools.hyprland import hyprctl_json
from omadive.tools.input import press_keys, type_text
from omadive.tools.pointer import (
    TAKEOVER_THRESHOLD_PX,
    OverlayTarget,
    PhysicalTakeoverError,
    _create_virtual_pointer,
    _emit_overlay,
    _fallback_ydotool_click,
    _fallback_ydotool_move,
    _fallback_ydotool_scroll,
    _to_virtual_pointer_coords,
    get_cursor_position,
    is_preview_only_mode,
    resolve_monitor_local_point,
)
from omadive.tools.vision import (
    CaptureRegion,
    _run_grim_bytes,
    desktop_logical_bounds,
    resolve_capture_region,
)
from omadive.wayland_pointer import WaylandVirtualPointer

# Supported normalized motor action verbs
VALID_MOTOR_ACTIONS: frozenset[str] = frozenset(
    {
        "move",
        "click",
        "double_click",
        "right_click",
        "middle_click",
        "press",
        "release",
        "drag",
        "scroll",
        "type",
        "key",
        "wait",
        "done",
        "abstain",
    }
)

_ACTION_ALIASES: dict[str, str] = {
    "move_mouse": "move",
    "cursor_move": "move",
    "hover": "move",
    "left_click": "click",
    "click_at": "click",
    "tap": "click",
    "dblclick": "double_click",
    "mouse_down": "press",
    "button_down": "press",
    "down": "press",
    "mouse_up": "release",
    "button_up": "release",
    "up": "release",
    "drag_mouse": "drag",
    "scroll_at": "scroll",
    "wheel": "scroll",
    "type_text": "type",
    "input_text": "type",
    "press_key": "key",
    "hotkey": "key",
    "noop": "wait",
    "pause": "wait",
    "sleep": "wait",
    "finish": "done",
    "complete": "done",
    "completed": "done",
    "stop": "done",
    "escalate": "abstain",
    "uncertain": "abstain",
}

_MOTOR_MODEL_KINDS: frozenset[str] = frozenset({"motor", "vla", "vision-motor", "vision_motor", "cua", "grounder"})
_MOTOR_MODEL_KEYWORDS: tuple[str, ...] = ("dexter", "valen", "holo", "motor", "vla", "lumine")

# Active motor abort events wired into OmadiveDaemon.abort_current_action()
_active_abort_events: set[asyncio.Event] = set()


def abort_active_motor_runs() -> int:
    """Immediately signal every active vision-motor runner to halt and release held buttons."""
    count = 0
    for ev in list(_active_abort_events):
        if not ev.is_set():
            ev.set()
            count += 1
    return count


@dataclass(slots=True)
class MotorStepAction:
    """Single normalized visual-motor action returned by a worker (Dexter-1, Valen-Decision, etc.)."""

    action: str
    x: float | None = None
    y: float | None = None
    end_x: float | None = None
    end_y: float | None = None
    button: str = "left"
    scroll_x: int = 0
    scroll_y: int = 0
    text: str = ""
    key: str = ""
    confidence: float | None = None
    reason: str = ""
    bbox: tuple[float, float, float, float] | None = None  # (x1, y1, x2, y2) in 0..1000
    raw: dict[str, Any] = field(default_factory=dict)

    def to_summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"action": self.action}
        if self.x is not None and self.y is not None:
            out["x"] = round(self.x, 1)
            out["y"] = round(self.y, 1)
        if self.end_x is not None and self.end_y is not None:
            out["end_x"] = round(self.end_x, 1)
            out["end_y"] = round(self.end_y, 1)
        if self.button != "left":
            out["button"] = self.button
        if self.scroll_x or self.scroll_y:
            out["scroll_x"] = self.scroll_x
            out["scroll_y"] = self.scroll_y
        if self.key:
            out["key"] = self.key
        if self.text:
            out["text_len"] = len(self.text)
        if self.confidence is not None:
            out["confidence"] = round(self.confidence, 3)
        if self.bbox is not None:
            out["bbox"] = [round(v, 1) for v in self.bbox]
        if self.reason:
            out["reason"] = self.reason
        return out


@dataclass(slots=True)
class MotorRunResult:
    """Outcome summary of a vision-motor control loop."""

    completed: bool
    abstained: bool = False
    aborted: bool = False
    takeover: bool = False
    preview_only: bool = False
    steps: int = 0
    duration_ms: int = 0
    reason: str = ""
    endpoint: str = ""
    transport: str = ""
    region: dict[str, Any] = field(default_factory=dict)
    actions: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "completed": self.completed,
            "abstained": self.abstained,
            "aborted": self.aborted,
            "takeover": self.takeover,
            "preview_only": self.preview_only,
            "steps": self.steps,
            "duration_ms": self.duration_ms,
            "reason": self.reason,
            "endpoint": self.endpoint,
            "transport": self.transport,
            "region": self.region,
            "actions": self.actions,
        }


def _to_norm_1000(value: Any, *, unit_scale: bool) -> float | None:
    if value is None:
        return None
    fval = float(value)
    if unit_scale:
        fval *= 1000.0
    return max(0.0, min(1000.0, fval))


def parse_motor_action(raw: dict[str, Any]) -> MotorStepAction:
    """Parse Dexter-1 / Valen-Decision-1.5 / generic OpenSkydive worker responses into a `MotorStepAction`."""
    if not isinstance(raw, dict):
        raise ValueError(f"Motor worker returned non-object payload: {type(raw).__name__}")

    # Allow nested {"step": {...}} or {"result": {...}} envelopes
    data = raw
    for envelope in ("step", "prediction", "decision_payload"):
        if isinstance(raw.get(envelope), dict):
            data = raw[envelope]
            break

    if data.get("abstain") is True or data.get("should_abstain") is True:
        raw_action = "abstain"
    elif data.get("done") is True or data.get("completed") is True:
        raw_action = "done"
    else:
        raw_action = str(
            data.get("action")
            or data.get("decision")
            or data.get("type")
            or data.get("op")
            or ("click" if data.get("bbox") is not None else "wait")
        ).strip().lower()

    action = _ACTION_ALIASES.get(raw_action, raw_action)
    if action not in VALID_MOTOR_ACTIONS:
        raise ValueError(f"Unsupported vision-motor action '{raw_action}'")

    # Detect whether coordinates are 0..1 unit-normalized (common in Valen/Holo/Dexter outputs) vs 0..1000
    coord_scale_flag = str(data.get("coord_scale") or data.get("coordinate_system") or "").strip().lower()
    explicit_unit = coord_scale_flag in {"unit", "0_1", "0..1", "normalized_0_1"} or bool(data.get("unit_coords"))

    raw_bbox = data.get("bbox") or data.get("box")
    bbox_vals: list[float] | None = None
    if isinstance(raw_bbox, (list, tuple)) and len(raw_bbox) == 4:
        bbox_vals = [float(v) for v in raw_bbox]

    raw_x = data.get("x")
    raw_y = data.get("y")
    if (raw_x is None or raw_y is None) and isinstance(data.get("point"), (list, tuple)) and len(data["point"]) == 2:
        raw_x, raw_y = data["point"][0], data["point"][1]
    if (raw_x is None or raw_y is None) and isinstance(data.get("target"), dict):
        raw_x = data["target"].get("x", raw_x)
        raw_y = data["target"].get("y", raw_y)

    raw_end_x = data.get("end_x")
    raw_end_y = data.get("end_y")
    if (raw_end_x is None or raw_end_y is None) and isinstance(data.get("to"), (list, tuple)) and len(data["to"]) == 2:
        raw_end_x, raw_end_y = data["to"][0], data["to"][1]

    # Auto-detect 0..1 floats when no coordinate exceeds 1.0 and at least one is fractional (e.g. 0.42)
    # or a full-frame unit bbox [0, 0, 1, 1] is provided.
    sample_nums = [
        float(v)
        for v in (raw_x, raw_y, raw_end_x, raw_end_y, *(bbox_vals or []))
        if v is not None
    ]
    if any(not math.isfinite(v) for v in sample_nums):
        raise ValueError("Vision-motor worker returned non-finite coordinate value.")
    unit_bbox_full = (
        bbox_vals is not None
        and all(0.0 <= v <= 1.0 for v in bbox_vals)
        and min(bbox_vals) == 0.0
        and max(bbox_vals) == 1.0
    )
    inferred_unit = bool(sample_nums) and all(0.0 <= v <= 1.0 for v in sample_nums) and (
        any(0.0 < v < 1.0 for v in sample_nums) or unit_bbox_full
    )
    unit_scale = explicit_unit or inferred_unit

    bbox: tuple[float, float, float, float] | None = None
    if bbox_vals is not None:
        x1 = _to_norm_1000(bbox_vals[0], unit_scale=unit_scale) or 0.0
        y1 = _to_norm_1000(bbox_vals[1], unit_scale=unit_scale) or 0.0
        x2 = _to_norm_1000(bbox_vals[2], unit_scale=unit_scale) or 0.0
        y2 = _to_norm_1000(bbox_vals[3], unit_scale=unit_scale) or 0.0
        bbox = (min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2))

    nx = _to_norm_1000(raw_x, unit_scale=unit_scale)
    ny = _to_norm_1000(raw_y, unit_scale=unit_scale)
    if (nx is None or ny is None) and bbox is not None:
        nx = (bbox[0] + bbox[2]) / 2.0
        ny = (bbox[1] + bbox[3]) / 2.0

    end_nx = _to_norm_1000(raw_end_x, unit_scale=unit_scale)
    end_ny = _to_norm_1000(raw_end_y, unit_scale=unit_scale)

    button = str(data.get("button") or "left").strip().lower()
    if button not in {"left", "right", "middle"}:
        button = "left"

    conf_raw = data.get("confidence", data.get("score"))
    confidence: float | None = None
    if conf_raw is not None:
        confidence = float(conf_raw)
        if not math.isfinite(confidence):
            raise ValueError(f"Vision-motor worker returned non-finite confidence: {conf_raw!r}")

    scroll_y = int(data.get("scroll_y", data.get("vertical", data.get("dy", 0))) or 0)
    scroll_x = int(data.get("scroll_x", data.get("horizontal", data.get("dx", 0))) or 0)

    raw_key = data.get("key")
    if raw_key is None:
        raw_key = data.get("keys")
    if isinstance(raw_key, (list, tuple)):
        key_str = "+".join(str(tok).strip() for tok in raw_key if str(tok).strip())
    else:
        key_str = str(raw_key or "")

    return MotorStepAction(
        action=action,
        x=nx,
        y=ny,
        end_x=end_nx,
        end_y=end_ny,
        button=button,
        scroll_x=scroll_x,
        scroll_y=scroll_y,
        text=str(data.get("text") or ""),
        key=key_str,
        confidence=confidence,
        reason=str(data.get("reason") or data.get("message") or ""),
        bbox=bbox,
        raw=dict(data),
    )


class VisionMotorClient(ABC):
    """Pluggable transport interface for live vision-motor workers (WebSocket or MCP)."""

    transport_name: str = "custom"
    endpoint: str = ""

    @abstractmethod
    async def start_session(
        self,
        task: str,
        *,
        region: CaptureRegion,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Open a control session with the vision-motor worker for a bounded GUI task."""

    @abstractmethod
    async def next_action(
        self,
        frame_bytes: bytes,
        *,
        mime_type: str,
        step: int,
        cursor_norm: tuple[int, int] | None = None,
    ) -> MotorStepAction:
        """Submit the latest screen frame and receive the next motor action."""

    @abstractmethod
    async def end_session(self, reason: str = "completed") -> None:
        """Close the control session cleanly and release any network/process handles."""

    async def __aenter__(self) -> VisionMotorClient:
        return self

    async def __aexit__(self, *_exc: Any) -> None:
        await self.end_session(reason="exit")


WsConnectFn = Callable[..., Any]


class WebSocketVisionMotorClient(VisionMotorClient):
    """Low-latency bidirectional WebSocket client for local or Tailnet vision-motor workers (e.g. Dexter-1)."""

    transport_name = "websocket"

    def __init__(
        self,
        endpoint: str,
        *,
        model_hint: str = "dexter-1",
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        connect_fn: WsConnectFn | None = None,
    ) -> None:
        self.endpoint = endpoint.strip()
        self.model_hint = model_hint
        self.api_key = api_key
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._connect_fn = connect_fn or websockets.connect
        self._ws: Any | None = None
        self._task: str = ""
        self._closed = False

    async def start_session(
        self,
        task: str,
        *,
        region: CaptureRegion,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._task = task
        self._closed = False
        headers: dict[str, str] = {}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        connect_kwargs: dict[str, Any] = {
            "open_timeout": self.timeout_seconds,
            "close_timeout": 2.0,
            "max_size": 8 * 1024 * 1024,
        }
        if headers:
            connect_kwargs["additional_headers"] = headers

        self._ws = await asyncio.wait_for(
            self._connect_fn(self.endpoint, **connect_kwargs),
            timeout=self.timeout_seconds,
        )
        start_payload: dict[str, Any] = {
            "type": "start",
            "protocol": "omadive-motor-v1",
            "task": task,
            "model_hint": self.model_hint,
            "coordinate_system": "normalized_0_1000",
            "region": region.to_dict(),
        }
        if metadata:
            start_payload["metadata"] = metadata
        await asyncio.wait_for(
            self._ws.send(json.dumps(start_payload, ensure_ascii=False)),
            timeout=self.timeout_seconds,
        )

    async def next_action(
        self,
        frame_bytes: bytes,
        *,
        mime_type: str,
        step: int,
        cursor_norm: tuple[int, int] | None = None,
    ) -> MotorStepAction:
        if self._ws is None:
            raise RuntimeError("WebSocketVisionMotorClient session has not been started.")
        payload: dict[str, Any] = {
            "type": "frame",
            "step": step,
            "task": self._task,
            "mime_type": mime_type,
            "image_base64": base64.b64encode(frame_bytes).decode("ascii"),
        }
        if cursor_norm is not None:
            payload["cursor"] = {"x": cursor_norm[0], "y": cursor_norm[1]}

        await asyncio.wait_for(
            self._ws.send(json.dumps(payload, ensure_ascii=False)),
            timeout=self.timeout_seconds,
        )
        raw_reply = await asyncio.wait_for(self._ws.recv(), timeout=self.timeout_seconds)
        if isinstance(raw_reply, bytes):
            raw_reply = raw_reply.decode("utf-8", errors="replace")
        parsed = json.loads(raw_reply)
        if not isinstance(parsed, dict):
            raise ValueError("WebSocket motor worker must return a JSON object.")
        if parsed.get("error"):
            raise RuntimeError(f"Vision-motor worker error: {parsed['error']}")
        return parse_motor_action(parsed)

    async def end_session(self, reason: str = "completed") -> None:
        if self._closed:
            return
        self._closed = True
        ws = self._ws
        self._ws = None
        if ws is None:
            return
        with contextlib.suppress(Exception):
            await asyncio.wait_for(
                ws.send(json.dumps({"type": "stop", "reason": reason})),
                timeout=1.5,
            )
        with contextlib.suppress(Exception):
            await asyncio.wait_for(ws.close(), timeout=1.5)


MCPToolCaller = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]


class MCPVisionMotorClient(VisionMotorClient):
    """MCP client transport for vision-motor servers over Streamable HTTP (`http://`/`https://`) or `stdio:`."""

    transport_name = "mcp"

    def __init__(
        self,
        endpoint: str,
        *,
        tool_name: str = "motor_step",
        model_hint: str = "dexter-1",
        api_key: str | None = None,
        timeout_seconds: float = 10.0,
        tool_caller: MCPToolCaller | None = None,
    ) -> None:
        self.endpoint = endpoint.strip()
        self.tool_name = (tool_name or "motor_step").strip()
        self.model_hint = model_hint
        self.api_key = api_key
        self.timeout_seconds = max(1.0, float(timeout_seconds))
        self._tool_caller = tool_caller
        self._owner_task: asyncio.Task[None] | None = None
        self._close_event: asyncio.Event | None = None
        self._session: Any | None = None
        self._task: str = ""
        self._region: dict[str, Any] = {}
        self._closed = False

    async def start_session(
        self,
        task: str,
        *,
        region: CaptureRegion,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._task = task
        self._region = region.to_dict()
        self._closed = False
        if self._tool_caller is not None:
            return

        from mcp.client.session import ClientSession

        loop = asyncio.get_running_loop()
        ready: asyncio.Future[Any] = loop.create_future()
        close_event = asyncio.Event()

        async def _session_owner() -> None:
            # Enter and exit the AsyncExitStack strictly inside this dedicated task so anyio
            # cancel scopes are never closed from a different task.
            async with contextlib.AsyncExitStack() as stack:
                try:
                    if self.endpoint.lower().startswith("stdio:"):
                        from mcp.client.stdio import StdioServerParameters, stdio_client

                        cmdline = self.endpoint[len("stdio:") :].strip()
                        argv = shlex.split(cmdline)
                        if not argv:
                            raise ValueError("MCP stdio motor endpoint requires a command after 'stdio:'.")
                        params = StdioServerParameters(command=argv[0], args=argv[1:])
                        streams = await stack.enter_async_context(stdio_client(params))
                    else:
                        from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

                        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
                        http_client = await stack.enter_async_context(create_mcp_http_client(headers=headers))
                        streams = await stack.enter_async_context(
                            streamable_http_client(self.endpoint, http_client=http_client)
                        )

                    read_stream, write_stream = streams[0], streams[1]
                    session = await stack.enter_async_context(ClientSession(read_stream, write_stream))
                    await session.initialize()
                except BaseException as exc:
                    if not ready.done():
                        ready.set_exception(exc)
                    return
                if not ready.done():
                    ready.set_result(session)
                await close_event.wait()

        owner_task = asyncio.create_task(_session_owner(), name="omadive-mcp-motor-owner")
        self._owner_task = owner_task
        self._close_event = close_event
        try:
            self._session = await asyncio.wait_for(ready, timeout=self.timeout_seconds)
        except BaseException:
            close_event.set()
            if not owner_task.done():
                owner_task.cancel()
            with contextlib.suppress(BaseException):
                await owner_task
            self._owner_task = None
            self._close_event = None
            self._session = None
            raise

    @staticmethod
    def _extract_mcp_result(result: Any) -> dict[str, Any]:
        if isinstance(result, dict):
            return result
        if getattr(result, "isError", False) or getattr(result, "is_error", False):
            texts = [
                str(getattr(item, "text", ""))
                for item in (getattr(result, "content", None) or [])
                if getattr(item, "text", None)
            ]
            raise RuntimeError("MCP motor worker tool error: " + (" ".join(texts) or "unknown error"))

        structured = getattr(result, "structuredContent", None)
        if structured is None:
            structured = getattr(result, "structured_content", None)
        if isinstance(structured, dict):
            return structured

        for item in getattr(result, "content", None) or []:
            text = getattr(item, "text", None)
            if isinstance(text, str) and text.strip():
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    return parsed
        raise ValueError("MCP motor worker returned neither structured JSON nor JSON text content.")

    async def next_action(
        self,
        frame_bytes: bytes,
        *,
        mime_type: str,
        step: int,
        cursor_norm: tuple[int, int] | None = None,
    ) -> MotorStepAction:
        arguments: dict[str, Any] = {
            "task": self._task,
            "step": step,
            "model_hint": self.model_hint,
            "coordinate_system": "normalized_0_1000",
            "region": self._region,
            "mime_type": mime_type,
            "image_base64": base64.b64encode(frame_bytes).decode("ascii"),
        }
        if cursor_norm is not None:
            arguments["cursor"] = {"x": cursor_norm[0], "y": cursor_norm[1]}

        if self._tool_caller is not None:
            raw = await asyncio.wait_for(
                self._tool_caller(self.tool_name, arguments),
                timeout=self.timeout_seconds,
            )
            return parse_motor_action(raw)

        if self._session is None:
            raise RuntimeError("MCPVisionMotorClient session has not been started.")
        res = await asyncio.wait_for(
            self._session.call_tool(self.tool_name, arguments=arguments),
            timeout=self.timeout_seconds,
        )
        return parse_motor_action(self._extract_mcp_result(res))

    async def end_session(self, reason: str = "completed") -> None:
        if self._closed:
            return
        self._closed = True
        self._session = None
        close_event = self._close_event
        owner_task = self._owner_task
        self._close_event = None
        self._owner_task = None
        if close_event is not None:
            close_event.set()
        if owner_task is not None:
            try:
                await asyncio.wait_for(owner_task, timeout=2.0)
            except TimeoutError:
                owner_task.cancel()
                with contextlib.suppress(BaseException):
                    await owner_task
            except Exception:
                pass


def _is_omarchy_model_running(info: dict[str, Any]) -> bool:
    if info.get("running") is True:
        return True
    if str(info.get("state", "")).lower() == "running":
        return True
    if str(info.get("unit", "")).lower() == "active":
        return True
    if str(info.get("sub_state", "")).lower() == "running":
        return True
    return False


def _is_omarchy_motor_model(name: str, info: dict[str, Any]) -> bool:
    kind = str(info.get("kind") or "").strip().lower()
    if kind in _MOTOR_MODEL_KINDS:
        return True
    haystack = f"{name} {info.get('model', '')} {info.get('id', '')}".lower()
    return any(kw in haystack for kw in _MOTOR_MODEL_KEYWORDS)


def discover_omarchy_motor_endpoint(model_hint: str | None = None) -> tuple[str, str, str] | None:
    """Discover a running local or Tailnet vision-motor worker from `omarchy models status --json`."""
    omarchy_bin = shutil.which("omarchy")
    if not omarchy_bin:
        return None
    try:
        proc = subprocess.run(
            [omarchy_bin, "models", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        data = json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None

    models = data.get("models")
    if not isinstance(models, dict) or not models:
        return None

    running_motors: dict[str, dict[str, Any]] = {
        str(name): info
        for name, info in models.items()
        if isinstance(info, dict) and _is_omarchy_model_running(info) and _is_omarchy_motor_model(str(name), info)
    }
    if not running_motors:
        return None

    hint = (model_hint or "").strip().lower()
    selected_name: str | None = None
    selected_info: dict[str, Any] | None = None
    if hint and hint != "auto":
        for name, info in running_motors.items():
            if hint in name.lower() or hint in str(info.get("model", "")).lower():
                selected_name, selected_info = name, info
                break
    if selected_info is None:
        selected_name, selected_info = next(iter(running_motors.items()))

    assert selected_name is not None and selected_info is not None
    raw_url = (
        selected_info.get("ws_url")
        or selected_info.get("motor_url")
        or selected_info.get("mcp_url")
        or selected_info.get("endpoint")
        or selected_info.get("url")
        or selected_info.get("base_url")
    )
    if isinstance(raw_url, str) and raw_url.strip():
        endpoint = raw_url.strip().rstrip("/")
    elif port := selected_info.get("port"):
        host = str(selected_info.get("tailnet_host") or selected_info.get("host") or "127.0.0.1")
        scheme = "ws" if str(selected_info.get("transport", "websocket")).lower() == "websocket" else "http"
        path = str(selected_info.get("path") or ("/ws" if scheme == "ws" else "/mcp"))
        endpoint = f"{scheme}://{host}:{port}{path}"
    else:
        return None

    transport_hint = str(selected_info.get("transport") or "").strip().lower()
    if transport_hint in {"websocket", "mcp"}:
        transport = transport_hint
        if transport == "websocket" and endpoint.lower().startswith("http://"):
            endpoint = "ws://" + endpoint[len("http://") :]
        elif transport == "websocket" and endpoint.lower().startswith("https://"):
            endpoint = "wss://" + endpoint[len("https://") :]
    else:
        transport = infer_motor_transport(endpoint)
    model_id = str(selected_info.get("model") or selected_info.get("id") or selected_name)
    return endpoint, transport, model_id


def infer_motor_transport(endpoint: str) -> str:
    """Infer 'websocket' or 'mcp' transport from an endpoint URL/URI."""
    ep = endpoint.strip()
    lower = ep.lower()
    if lower.startswith(("ws://", "wss://")):
        return "websocket"
    if lower.startswith(("http://", "https://", "stdio:")):
        return "mcp"
    raise ValueError(
        f"Unsupported vision-motor endpoint scheme '{endpoint}'. "
        "Expected ws://, wss:// (WebSocket) or http://, https://, stdio: (MCP)."
    )


def resolve_motor_endpoint(motor_cfg: MotorConfig) -> tuple[str, str, str]:
    """Resolve `(endpoint, transport, model_hint)` from `MotorConfig` or `omarchy models` discovery."""
    raw_ep = (motor_cfg.endpoint or "").strip()
    if not raw_ep:
        raise RuntimeError(
            "No vision-motor worker endpoint configured. Set `[motor] endpoint = \"ws://...\"` "
            "(or `\"http://.../mcp\"` / `\"auto\"` for `omarchy models`) in ~/.config/omadive/config.toml "
            "or set OMADIVE_MOTOR_ENDPOINT."
        )
    if raw_ep.lower() == "auto":
        discovered = discover_omarchy_motor_endpoint(motor_cfg.model_hint)
        if discovered is None:
            raise RuntimeError(
                "No running vision-motor worker found via `omarchy models status --json`. "
                "Start a Dexter-1 / Valen worker locally or over Tailnet (`omarchy models share`), "
                "or set OMADIVE_MOTOR_ENDPOINT directly."
            )
        ep, inferred_transport, model_id = discovered
        transport = inferred_transport if motor_cfg.transport == "auto" else motor_cfg.transport
        return ep, transport, model_id

    inferred = infer_motor_transport(raw_ep)
    transport = inferred if motor_cfg.transport == "auto" else motor_cfg.transport
    parsed = urlparse(raw_ep)
    if transport == "websocket" and parsed.scheme.lower() not in {"ws", "wss"}:
        raise ValueError(f"WebSocket motor transport requires a ws:// or wss:// endpoint, got '{raw_ep}'.")
    if transport == "mcp" and not (
        parsed.scheme.lower() in {"http", "https"} or raw_ep.lower().startswith("stdio:")
    ):
        raise ValueError(f"MCP motor transport requires http://, https://, or stdio: endpoint, got '{raw_ep}'.")
    return raw_ep, transport, motor_cfg.model_hint


def create_vision_motor_client(
    motor_cfg: MotorConfig,
    *,
    connect_fn: WsConnectFn | None = None,
    tool_caller: MCPToolCaller | None = None,
) -> VisionMotorClient:
    """Instantiate the configured `VisionMotorClient` (WebSocket or MCP)."""
    endpoint, transport, model_hint = resolve_motor_endpoint(motor_cfg)
    api_key: str | None = None
    if motor_cfg.api_key_env:
        api_key = (os.environ.get(motor_cfg.api_key_env) or "").strip() or None
    elif os.environ.get("OMADIVE_MOTOR_API_KEY"):
        api_key = os.environ["OMADIVE_MOTOR_API_KEY"].strip() or None

    if transport == "websocket":
        return WebSocketVisionMotorClient(
            endpoint,
            model_hint=model_hint,
            api_key=api_key,
            timeout_seconds=motor_cfg.timeout_seconds,
            connect_fn=connect_fn,
        )
    return MCPVisionMotorClient(
        endpoint,
        tool_name=motor_cfg.mcp_tool_name,
        model_hint=model_hint,
        api_key=api_key,
        timeout_seconds=motor_cfg.timeout_seconds,
        tool_caller=tool_caller,
    )


FrameCaptureFn = Callable[[CaptureRegion, int], Awaitable[tuple[bytes, str]]]


async def capture_motor_frame(region: CaptureRegion, max_width: int = 960) -> tuple[bytes, str]:
    """Capture a live region frame via Wayland `zwlr_screencopy_v1` (`grim`) for the motor worker."""
    geometry = None if region.scope == "full" else region.to_grim_geometry()
    return await _run_grim_bytes(geometry, region_width=region.width, max_width=max_width)


class VisionMotorRunner:
    """Closed-loop visual-motor runner with takeover guard, button-release safety, and instant abort."""

    def __init__(
        self,
        client: VisionMotorClient,
        *,
        motor_cfg: MotorConfig | None = None,
        frame_capturer: FrameCaptureFn | None = None,
        pointer_factory: Callable[[], WaylandVirtualPointer] | None = None,
        cursor_getter: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        monitors_getter: Callable[[], Awaitable[list[dict[str, Any]]]] | None = None,
        region_resolver: Callable[[str], Awaitable[CaptureRegion]] | None = None,
        overlay_emitter: Callable[[OverlayTarget], Awaitable[None]] | None = None,
        text_typer: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
        key_presser: Callable[[str], Awaitable[dict[str, Any]]] | None = None,
    ) -> None:
        self.client = client
        self.motor_cfg = motor_cfg or MotorConfig()
        self._capture_frame = frame_capturer or capture_motor_frame
        self._pointer_factory = pointer_factory or _create_virtual_pointer
        self._get_cursor = cursor_getter or get_cursor_position
        self._get_monitors = monitors_getter or (lambda: hyprctl_json("monitors"))
        self._resolve_region = region_resolver or resolve_capture_region
        self._emit_overlay = overlay_emitter or _emit_overlay
        self._type_text = text_typer or type_text
        self._press_key = key_presser or press_keys

    async def _check_takeover(self, expected: tuple[int, int] | None) -> tuple[bool, int, bool]:
        """Return `(took_over, distance_px, read_ok)` comparing live cursor against `expected`."""
        if expected is None:
            return False, 0, True
        try:
            cur = await self._get_cursor()
        except Exception:
            return False, 0, False
        dist = math.hypot(int(cur["x"]) - expected[0], int(cur["y"]) - expected[1])
        return dist > TAKEOVER_THRESHOLD_PX, int(dist), True

    async def _cursor_norm_in_region(self, region: CaptureRegion) -> tuple[int, int] | None:
        try:
            cur = await self._get_cursor()
            return region.logical_to_norm(int(cur["x"]), int(cur["y"]))
        except Exception:
            return None

    async def _await_or_abort(self, coro: Awaitable[Any], abort_event: asyncio.Event) -> Any:
        action_task = asyncio.ensure_future(coro)
        abort_task = asyncio.create_task(abort_event.wait())
        try:
            done, _pending = await asyncio.wait(
                {action_task, abort_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if abort_task in done and not action_task.done():
                action_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await action_task
                raise asyncio.CancelledError("Vision-motor run aborted via kill-switch.")
            return action_task.result()
        finally:
            if not abort_task.done():
                abort_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await abort_task
            if not action_task.done():
                action_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await action_task

    async def run(
        self,
        task: str,
        *,
        scope: str = "active_window",
        max_steps: int | None = None,
        target_fps: float | None = None,
        max_duration_seconds: float | None = None,
        min_confidence: float | None = None,
        preview_only: bool = False,
        abort_event: asyncio.Event | None = None,
    ) -> MotorRunResult:
        """Execute a bounded closed-loop visual-motor task on Wayland with full safety guarantees."""
        started = time.monotonic()
        effective_steps = max(1, min(200, int(max_steps if max_steps is not None else self.motor_cfg.max_steps)))
        effective_fps = max(0.5, min(30.0, float(target_fps if target_fps is not None else self.motor_cfg.target_fps)))
        effective_duration = max(
            1.0,
            float(max_duration_seconds if max_duration_seconds is not None else self.motor_cfg.max_duration_seconds),
        )
        effective_conf = max(
            0.0,
            min(1.0, float(min_confidence if min_confidence is not None else self.motor_cfg.min_confidence)),
        )
        step_interval = 1.0 / effective_fps
        is_preview = bool(preview_only) or is_preview_only_mode()

        region = await self._resolve_region(scope)
        monitors = (await self._get_monitors()) or []
        bounds = desktop_logical_bounds(monitors)

        ev = abort_event or asyncio.Event()
        _active_abort_events.add(ev)

        held_buttons: set[str] = set()
        pointer_lock = threading.Lock()
        pointer_closed = False
        vp: WaylandVirtualPointer | None = None
        use_ydotool_fallback = False
        expected_cursor: tuple[int, int] | None = None
        cursor_read_failures = 0
        executed_actions: list[dict[str, Any]] = []
        session_started = False
        end_reason = "completed"

        def _open_pointer_sync() -> WaylandVirtualPointer:
            p = self._pointer_factory()
            p.connect()
            return p

        def _release_all_sync() -> None:
            nonlocal pointer_closed
            with pointer_lock:
                pointer_closed = True
                if vp is not None:
                    for btn in list(held_buttons):
                        with contextlib.suppress(Exception):
                            vp.button_release(btn)
                    with contextlib.suppress(Exception):
                        vp.close()
                held_buttons.clear()

        def _pointer_call(fn: Callable[[WaylandVirtualPointer], Any], *, track_press: str | None = None, track_release: str | None = None) -> bool:
            with pointer_lock:
                if pointer_closed or vp is None:
                    return False
                if track_press is not None:
                    held_buttons.add(track_press)
                try:
                    fn(vp)
                except Exception:
                    if track_press is not None:
                        held_buttons.discard(track_press)
                    raise
                if track_release is not None:
                    held_buttons.discard(track_release)
                return True

        try:
            if not is_preview:
                # Seed physical takeover baseline immediately so mouse movement during step 1 is caught
                try:
                    init_cur = await self._get_cursor()
                    expected_cursor = (int(init_cur["x"]), int(init_cur["y"]))
                except Exception:
                    expected_cursor = None
                try:
                    vp = await asyncio.to_thread(_open_pointer_sync)
                except (RuntimeError, OSError):
                    if shutil.which("ydotool"):
                        use_ydotool_fallback = True
                    else:
                        raise

            await self._await_or_abort(
                self.client.start_session(
                    task,
                    region=region,
                    metadata={"target_fps": effective_fps, "max_steps": effective_steps, "preview_only": is_preview},
                ),
                ev,
            )
            session_started = True

            for step in range(1, effective_steps + 1):
                loop_start = time.monotonic()
                if ev.is_set():
                    end_reason = "aborted"
                    return MotorRunResult(
                        completed=False,
                        aborted=True,
                        preview_only=is_preview,
                        steps=step - 1,
                        duration_ms=int((time.monotonic() - started) * 1000),
                        reason="Vision-motor run aborted via kill-switch.",
                        endpoint=self.client.endpoint,
                        transport=self.client.transport_name,
                        region=region.to_dict(),
                        actions=executed_actions,
                    )

                if (time.monotonic() - started) >= effective_duration:
                    end_reason = "timeout"
                    return MotorRunResult(
                        completed=False,
                        preview_only=is_preview,
                        steps=step - 1,
                        duration_ms=int((time.monotonic() - started) * 1000),
                        reason=f"Vision-motor duration cap reached ({effective_duration:.1f}s).",
                        endpoint=self.client.endpoint,
                        transport=self.client.transport_name,
                        region=region.to_dict(),
                        actions=executed_actions,
                    )

                # Enforce physical mouse takeover guard before capturing/actuating next step
                if not is_preview:
                    took_over, dist, read_ok = await self._check_takeover(expected_cursor)
                    if not read_ok:
                        cursor_read_failures += 1
                        if cursor_read_failures >= 3:
                            raise PhysicalTakeoverError(
                                "Vision-motor aborted: cursor position unavailable (takeover guard cannot verify safety)."
                            )
                    else:
                        cursor_read_failures = 0
                    if took_over:
                        end_reason = "physical_takeover"
                        return MotorRunResult(
                            completed=False,
                            takeover=True,
                            preview_only=is_preview,
                            steps=step - 1,
                            duration_ms=int((time.monotonic() - started) * 1000),
                            reason=f"Vision-motor aborted: physical mouse takeover detected (moved {dist}px).",
                            endpoint=self.client.endpoint,
                            transport=self.client.transport_name,
                            region=region.to_dict(),
                            actions=executed_actions,
                        )

                frame_bytes, mime_type = await self._await_or_abort(
                    self._capture_frame(region, self.motor_cfg.frame_max_width),
                    ev,
                )
                cursor_norm = await self._cursor_norm_in_region(region)
                step_action = await self._await_or_abort(
                    self.client.next_action(
                        frame_bytes,
                        mime_type=mime_type,
                        step=step,
                        cursor_norm=cursor_norm,
                    ),
                    ev,
                )

                # Check completion or confidence/abstain escalation
                if step_action.action == "done":
                    executed_actions.append(step_action.to_summary())
                    end_reason = "completed"
                    return MotorRunResult(
                        completed=True,
                        preview_only=is_preview,
                        steps=step,
                        duration_ms=int((time.monotonic() - started) * 1000),
                        reason=step_action.reason or "Vision-motor task completed.",
                        endpoint=self.client.endpoint,
                        transport=self.client.transport_name,
                        region=region.to_dict(),
                        actions=executed_actions,
                    )

                low_conf = (
                    step_action.confidence is not None
                    and step_action.action != "wait"
                    and step_action.confidence < effective_conf
                )
                if step_action.action == "abstain" or low_conf:
                    executed_actions.append(step_action.to_summary())
                    end_reason = "abstained"
                    why = step_action.reason or (
                        f"Worker confidence {step_action.confidence:.2f} below threshold {effective_conf:.2f}."
                        if low_conf and step_action.confidence is not None
                        else "Vision-motor worker abstained and escalated to planner."
                    )
                    return MotorRunResult(
                        completed=False,
                        abstained=True,
                        preview_only=is_preview,
                        steps=step,
                        duration_ms=int((time.monotonic() - started) * 1000),
                        reason=why,
                        endpoint=self.client.endpoint,
                        transport=self.client.transport_name,
                        region=region.to_dict(),
                        actions=executed_actions,
                    )

                # Block worker keyboard injection unless explicitly opted in via motor.allow_keyboard
                if step_action.action in {"type", "key"} and not self.motor_cfg.allow_keyboard:
                    executed_actions.append(step_action.to_summary())
                    end_reason = "abstained"
                    return MotorRunResult(
                        completed=False,
                        abstained=True,
                        preview_only=is_preview,
                        steps=step,
                        duration_ms=int((time.monotonic() - started) * 1000),
                        reason=(
                            f"Vision-motor worker requested keyboard action '{step_action.action}', which is disabled "
                            "by default (motor.allow_keyboard = false); escalating to planner safety gates."
                        ),
                        endpoint=self.client.endpoint,
                        transport=self.client.transport_name,
                        region=region.to_dict(),
                        actions=executed_actions,
                    )

                # Re-check takeover right before physically actuating (in case user moved mouse during inference)
                if not is_preview:
                    took_over, dist, read_ok = await self._check_takeover(expected_cursor)
                    if not read_ok:
                        cursor_read_failures += 1
                        if cursor_read_failures >= 3:
                            raise PhysicalTakeoverError(
                                "Vision-motor aborted: cursor position unavailable (takeover guard cannot verify safety)."
                            )
                    else:
                        cursor_read_failures = 0
                    if took_over:
                        end_reason = "physical_takeover"
                        return MotorRunResult(
                            completed=False,
                            takeover=True,
                            preview_only=is_preview,
                            steps=step - 1,
                            duration_ms=int((time.monotonic() - started) * 1000),
                            reason=f"Vision-motor aborted: physical mouse takeover detected (moved {dist}px).",
                            endpoint=self.client.endpoint,
                            transport=self.client.transport_name,
                            region=region.to_dict(),
                            actions=executed_actions,
                        )

                expected_cursor = await self._execute_step(
                    step_action,
                    region=region,
                    monitors=monitors,
                    bounds=bounds,
                    pointer_call=_pointer_call,
                    has_vp=(vp is not None),
                    use_ydotool=use_ydotool_fallback,
                    expected_cursor=expected_cursor,
                    preview_only=is_preview,
                    abort_event=ev,
                )
                executed_actions.append(step_action.to_summary())

                # In --show / preview-only mode, nothing actuates so stop after rendering the first actionable step
                if is_preview and step_action.action != "wait":
                    end_reason = "preview"
                    return MotorRunResult(
                        completed=True,
                        preview_only=True,
                        steps=step,
                        duration_ms=int((time.monotonic() - started) * 1000),
                        reason=f"Preview highlighted planned motor action '{step_action.action}' without executing.",
                        endpoint=self.client.endpoint,
                        transport=self.client.transport_name,
                        region=region.to_dict(),
                        actions=executed_actions,
                    )

                elapsed = time.monotonic() - loop_start
                sleep_for = step_interval - elapsed
                if sleep_for > 0.002 and step < effective_steps:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(ev.wait(), timeout=sleep_for)

            end_reason = "max_steps"
            return MotorRunResult(
                completed=False,
                preview_only=is_preview,
                steps=effective_steps,
                duration_ms=int((time.monotonic() - started) * 1000),
                reason=f"Vision-motor step cap reached ({effective_steps} steps).",
                endpoint=self.client.endpoint,
                transport=self.client.transport_name,
                region=region.to_dict(),
                actions=executed_actions,
            )
        except PhysicalTakeoverError as exc:
            end_reason = "physical_takeover"
            return MotorRunResult(
                completed=False,
                takeover=True,
                preview_only=is_preview,
                steps=len(executed_actions),
                duration_ms=int((time.monotonic() - started) * 1000),
                reason=str(exc),
                endpoint=self.client.endpoint,
                transport=self.client.transport_name,
                region=region.to_dict(),
                actions=executed_actions,
            )
        except asyncio.CancelledError:
            end_reason = "aborted"
            current = asyncio.current_task()
            # Re-raise if the outer task itself was cancelled (e.g. daemon abort_current_action) so the
            # agent loop stops immediately instead of continuing with another LLM round.
            if ev.is_set() and (current is None or current.cancelling() == 0):
                return MotorRunResult(
                    completed=False,
                    aborted=True,
                    preview_only=is_preview,
                    steps=len(executed_actions),
                    duration_ms=int((time.monotonic() - started) * 1000),
                    reason="Vision-motor run aborted via kill-switch.",
                    endpoint=self.client.endpoint,
                    transport=self.client.transport_name,
                    region=region.to_dict(),
                    actions=executed_actions,
                )
            raise
        finally:
            _active_abort_events.discard(ev)
            # ALWAYS serialize button release & pointer close under pointer_lock so no thread can press after close!
            _release_all_sync()
            if session_started:
                with contextlib.suppress(Exception, asyncio.CancelledError):
                    await self.client.end_session(reason=end_reason)

    async def _execute_step(
        self,
        step: MotorStepAction,
        *,
        region: CaptureRegion,
        monitors: list[dict[str, Any]],
        bounds: tuple[int, int, int, int],
        pointer_call: Callable[..., bool],
        has_vp: bool,
        use_ydotool: bool,
        expected_cursor: tuple[int, int] | None,
        preview_only: bool,
        abort_event: asyncio.Event,
    ) -> tuple[int, int] | None:
        act = step.action
        if act == "wait":
            return expected_cursor

        target_logical: tuple[int, int] | None = None
        if step.x is not None and step.y is not None:
            target_logical = region.norm_to_logical(step.x, step.y)
            # Emit visual overlay only in preview mode so live high-FPS frames sent to the worker stay unoccluded
            if preview_only:
                mon_name, local_x, local_y = resolve_monitor_local_point(target_logical[0], target_logical[1], monitors)
                box_w = 0
                box_h = 0
                if step.bbox is not None:
                    bx1, by1 = region.norm_to_logical(step.bbox[0], step.bbox[1])
                    bx2, by2 = region.norm_to_logical(step.bbox[2], step.bbox[3])
                    box_w = max(8, abs(bx2 - bx1))
                    box_h = max(8, abs(by2 - by1))
                await self._emit_overlay(
                    OverlayTarget(
                        x=target_logical[0],
                        y=target_logical[1],
                        local_x=local_x,
                        local_y=local_y,
                        monitor=mon_name,
                        width=box_w,
                        height=box_h,
                        label=f"Motor: {act}",
                        kind="preview",
                        duration_ms=1800,
                    )
                )

        if preview_only:
            return expected_cursor

        async def _move_to(lx: int, ly: int) -> tuple[int, int]:
            vx, vy, x_ext, y_ext = _to_virtual_pointer_coords(lx, ly, bounds)
            if has_vp:
                await asyncio.to_thread(pointer_call, lambda p: p.move_absolute(vx, vy, x_ext, y_ext))
            elif use_ydotool:
                await _fallback_ydotool_move(lx, ly)
            return lx, ly

        if act == "move":
            if target_logical is None:
                return expected_cursor
            return await _move_to(*target_logical)

        if act in {"click", "double_click", "right_click", "middle_click"}:
            btn = "right" if act == "right_click" else ("middle" if act == "middle_click" else step.button)
            clicks = 2 if act == "double_click" else 1
            if target_logical is not None:
                expected_cursor = await _move_to(*target_logical)
            if has_vp:
                def _do_clicks() -> None:
                    for i in range(clicks):
                        if not pointer_call(lambda p: p.button_press(btn), track_press=btn):
                            return
                        try:
                            pointer_call(lambda p: p.button_release(btn), track_release=btn)
                        except Exception:
                            raise
                        if i + 1 < clicks:
                            time.sleep(0.05)

                await asyncio.to_thread(_do_clicks)
            elif use_ydotool and expected_cursor is not None:
                await _fallback_ydotool_click(expected_cursor[0], expected_cursor[1], btn, clicks)
            return expected_cursor

        if act == "press":
            if target_logical is not None:
                expected_cursor = await _move_to(*target_logical)
            if not has_vp:
                raise RuntimeError("Continuous button press requires Wayland zwlr_virtual_pointer_v1.")
            await asyncio.to_thread(pointer_call, lambda p: p.button_press(step.button), track_press=step.button)
            return expected_cursor

        if act == "release":
            if target_logical is not None:
                expected_cursor = await _move_to(*target_logical)
            if not has_vp:
                raise RuntimeError("Continuous button release requires Wayland zwlr_virtual_pointer_v1.")
            await asyncio.to_thread(pointer_call, lambda p: p.button_release(step.button), track_release=step.button)
            return expected_cursor

        if act == "drag":
            if target_logical is None or step.end_x is None or step.end_y is None:
                return expected_cursor
            if not has_vp:
                raise RuntimeError("Continuous drag requires Wayland zwlr_virtual_pointer_v1.")
            end_logical = region.norm_to_logical(step.end_x, step.end_y)
            expected_cursor = await _move_to(*target_logical)
            try:
                pressed = await asyncio.to_thread(
                    pointer_call, lambda p: p.button_press(step.button), track_press=step.button
                )
                if not pressed:
                    return expected_cursor
                steps = 6
                for i in range(1, steps + 1):
                    if abort_event.is_set():
                        raise asyncio.CancelledError("Vision-motor drag aborted via kill-switch.")
                    took_over, dist, read_ok = await self._check_takeover(expected_cursor)
                    if not read_ok:
                        raise PhysicalTakeoverError(
                            "Vision-motor drag aborted: cursor position unavailable."
                        )
                    if took_over:
                        raise PhysicalTakeoverError(
                            f"Vision-motor drag aborted: physical mouse takeover detected (moved {dist}px)."
                        )
                    t = i / steps
                    ix = round(target_logical[0] + (end_logical[0] - target_logical[0]) * t)
                    iy = round(target_logical[1] + (end_logical[1] - target_logical[1]) * t)
                    expected_cursor = await _move_to(ix, iy)
                    await asyncio.sleep(0.015)
            finally:
                with contextlib.suppress(Exception):
                    pointer_call(lambda p: p.button_release(step.button), track_release=step.button)
            return expected_cursor

        if act == "scroll":
            if target_logical is not None:
                expected_cursor = await _move_to(*target_logical)
            if has_vp:
                await asyncio.to_thread(
                    pointer_call, lambda p: p.scroll(vertical=step.scroll_y, horizontal=step.scroll_x)
                )
            elif use_ydotool:
                await _fallback_ydotool_scroll(step.scroll_y, step.scroll_x)
            return expected_cursor

        if act == "type":
            if step.text:
                await self._type_text(step.text)
            return expected_cursor

        if act == "key":
            if step.key:
                await self._press_key(step.key)
            return expected_cursor

        return expected_cursor
