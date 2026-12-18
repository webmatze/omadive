"""Tests for Wave 2B (#4): Gemini Live API, OpenAI Realtime API, LiveVoiceController, and instant barge-in."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audit import read_audit_history
from omadive.audio.capture import build_capture_command
from omadive.audio.playback import PipeWireAudioPlayer, build_playback_command
from omadive.config import AudioConfig, FastPathConfig, OmadiveConfig, ProviderConfig, SafetyConfig
from omadive.daemon import OmadiveDaemon, send_daemon_command
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall, ToolResponse
from omadive.providers.realtime import (
    GeminiLiveSession,
    OpenAIRealtimeSession,
    RealtimeEvent,
    RealtimeSession,
    build_openai_realtime_url,
    create_realtime_session,
    tool_specs_to_openai_realtime_tools,
)
from omadive.tools import ToolRegistry, ToolResult, ToolRisk, ToolSpec


# ---------------------------------------------------------------------------
# 1. Gemini Live API Adapter Tests
# ---------------------------------------------------------------------------

@pytest.mark.asyncio
async def test_gemini_live_session_connect_send_and_receive() -> None:
    sent_realtime: list[dict[str, Any]] = []
    sent_tool_resps: list[Any] = []
    captured_connect: dict[str, Any] = {}

    raw_audio_out = b"\x01\x02\x03\x04" * 20

    server_msgs = [
        SimpleNamespace(setup_complete=SimpleNamespace()),
        SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=SimpleNamespace(text="Switch to workspace 2"),
                output_transcription=None,
                model_turn=None,
                interrupted=False,
                turn_complete=False,
            )
        ),
        SimpleNamespace(
            tool_call=SimpleNamespace(
                function_calls=[
                    SimpleNamespace(id="fc_1", name="switch_workspace", args={"target": "2"}),
                ]
            )
        ),
        SimpleNamespace(
            tool_call_cancellation=SimpleNamespace(ids=["fc_old"]),
        ),
        SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=None,
                output_transcription=SimpleNamespace(text="Switched to workspace 2."),
                model_turn=SimpleNamespace(
                    parts=[
                        SimpleNamespace(
                            inline_data=SimpleNamespace(data=raw_audio_out, mime_type="audio/pcm;rate=24000"),
                            text=None,
                        )
                    ]
                ),
                interrupted=False,
                turn_complete=True,
            )
        ),
        SimpleNamespace(
            server_content=SimpleNamespace(
                input_transcription=None,
                output_transcription=None,
                model_turn=None,
                interrupted=True,
                turn_complete=False,
            )
        ),
    ]

    # Mimic google-genai 3.9.0 AsyncSession.receive(): breaks after turn_complete on each turn!
    turn_batches = [
        server_msgs[:5],  # Turn 1 ends with turn_complete=True
        [
            server_msgs[5],  # Turn 2: interrupted
            SimpleNamespace(
                server_content=SimpleNamespace(
                    input_transcription=SimpleNamespace(text="Second turn"),
                    output_transcription=SimpleNamespace(text="Done second."),
                    model_turn=None,
                    interrupted=False,
                    turn_complete=True,
                )
            ),
        ],
    ]
    receive_calls = 0

    class FakeAsyncSession:
        async def send_realtime_input(self, **kwargs: Any) -> None:
            sent_realtime.append(kwargs)

        async def send_tool_response(self, **kwargs: Any) -> None:
            sent_tool_resps.append(kwargs)

        async def send_client_content(self, **kwargs: Any) -> None:
            sent_realtime.append({"client_content": kwargs})

        async def receive(self) -> AsyncIterator[Any]:
            nonlocal receive_calls
            if receive_calls >= len(turn_batches):
                return
            batch = turn_batches[receive_calls]
            receive_calls += 1
            for m in batch:
                yield m

    class FakeConnectCtx:
        def __init__(self, model: str, config: Any) -> None:
            captured_connect["model"] = model
            captured_connect["config"] = config

        async def __aenter__(self) -> FakeAsyncSession:
            return FakeAsyncSession()

        async def __aexit__(self, *args: Any) -> None:
            captured_connect["closed"] = True

    class FakeClient:
        def __init__(self) -> None:
            self.aio = SimpleNamespace(
                live=SimpleNamespace(connect=lambda *, model, config: FakeConnectCtx(model, config))
            )

    spec = ToolSpec(
        name="switch_workspace",
        description="Switch workspace",
        parameters={"type": "object", "properties": {"target": {"type": "string"}}, "required": ["target"]},
        handler=lambda **_: None,  # type: ignore[arg-type]
    )

    session = GeminiLiveSession(
        api_key="fake-key",
        model="gemini-2.5-flash-native-audio-preview-12-2025",
        audio_output=True,
        client_factory=FakeClient,
    )
    await session.connect(system_prompt="You are Omadive.", tools=[spec])
    assert captured_connect["model"] == "gemini-2.5-flash-native-audio-preview-12-2025"

    await session.send_audio(b"\x00\x01" * 160)
    await session.send_image(b"\xff\xd8\xff\xd9", mime_type="image/jpeg")
    await session.send_tool_responses(
        [
            ToolResponse(
                call_id="fc_1",
                name="switch_workspace",
                payload={"ok": True},
                image_bytes=b"\xff\xd8\xff\xd9",
                image_mime_type="image/jpeg",
            )
        ]
    )

    # Audio + direct image + trailing image from tool response
    assert any("audio" in item for item in sent_realtime)
    assert sum(1 for item in sent_realtime if "video" in item) == 2
    assert len(sent_tool_resps) == 1

    events = [ev async for ev in session.receive()]
    kinds = [ev.kind for ev in events]
    assert kinds == [
        "ready",
        "input_transcript",
        "tool_call",
        "tool_call_cancel",
        "output_transcript",
        "audio",
        "turn_complete",
        "interrupted",
        "input_transcript",
        "output_transcript",
        "turn_complete",
    ]
    assert receive_calls == 2  # Proves adapter re-entered session.receive() after Turn 1's turn_complete!
    assert events[2].tool_calls[0].name == "switch_workspace"
    assert events[3].cancelled_call_ids == ["fc_old"]
    assert events[5].audio_bytes == raw_audio_out

    await session.close()
    assert captured_connect.get("closed") is True


# ---------------------------------------------------------------------------
# 2. OpenAI Realtime API Adapter Tests
# ---------------------------------------------------------------------------

def test_openai_realtime_url_and_flat_tool_schema() -> None:
    assert (
        build_openai_realtime_url("https://api.openai.com/v1", "gpt-realtime")
        == "wss://api.openai.com/v1/realtime?model=gpt-realtime"
    )
    assert (
        build_openai_realtime_url("http://127.0.0.1:8080/v1", "local-rt")
        == "ws://127.0.0.1:8080/v1/realtime?model=local-rt"
    )

    spec = ToolSpec(
        name="set_volume",
        description="Adjust volume",
        parameters={"type": "object", "properties": {"percent": {"type": "integer"}}},
        handler=lambda **_: None,  # type: ignore[arg-type]
    )
    rt_tools = tool_specs_to_openai_realtime_tools([spec])
    assert rt_tools == [
        {
            "type": "function",
            "name": "set_volume",
            "description": "Adjust volume",
            "parameters": {"type": "object", "properties": {"percent": {"type": "integer"}}},
        }
    ]


@pytest.mark.asyncio
async def test_openai_realtime_session_protocol_and_barge_in() -> None:
    sent_frames: list[dict[str, Any]] = []
    audio_chunk = b"\x10\x20\x30\x40" * 10
    incoming = [
        json.dumps({"type": "session.created"}),
        json.dumps({"type": "input_audio_buffer.speech_started"}),
        json.dumps({"type": "conversation.item.input_audio_transcription.completed", "transcript": "Mute audio"}),
        json.dumps(
            {
                "type": "response.function_call_arguments.done",
                "call_id": "call_abc",
                "name": "set_volume",
                "arguments": '{"mute": "on"}',
            }
        ),
        # Intermediate function-call-only response.done MUST NOT emit turn_complete!
        json.dumps({"type": "response.done", "response": {"status": "completed", "output": [{"type": "function_call"}]}}),
        # Benign cancel-when-idle error MUST NOT emit error!
        json.dumps({"type": "error", "error": {"code": "response_cancel_not_active", "message": "no active response"}}),
        json.dumps({"type": "response.audio.delta", "delta": base64.b64encode(audio_chunk).decode("ascii")}),
        json.dumps({"type": "response.audio_transcript.delta", "delta": "Muted."}),
        json.dumps({"type": "response.done", "response": {"status": "completed", "output": [{"type": "message"}]}}),
        json.dumps({"type": "error", "error": {"message": "rate limited"}}),
    ]

    class FakeWS:
        closed = False

        async def send(self, data: str) -> None:
            sent_frames.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

        def __aiter__(self) -> AsyncIterator[str]:
            async def _gen() -> AsyncIterator[str]:
                for raw in incoming:
                    yield raw

            return _gen()

    ws = FakeWS()
    connect_args: dict[str, Any] = {}

    async def fake_ws_connect(url: str, *, additional_headers: dict[str, str]) -> FakeWS:
        connect_args["url"] = url
        connect_args["headers"] = additional_headers
        return ws

    session = OpenAIRealtimeSession(
        api_key="sk-test",
        model="gpt-realtime",
        voice="verse",
        ws_connect=fake_ws_connect,
    )
    await session.connect(system_prompt="You are Omadive.", tools=[])
    assert connect_args["url"] == "wss://api.openai.com/v1/realtime?model=gpt-realtime"
    assert connect_args["headers"]["OpenAI-Beta"] == "realtime=v1"
    assert sent_frames[0]["type"] == "session.update"
    assert sent_frames[0]["session"]["turn_detection"]["interrupt_response"] is True
    assert sent_frames[0]["session"]["voice"] == "verse"

    await session.send_audio(b"\x01\x02" * 240)
    await session.send_image(b"\xff\xd8\xff\xd9")
    await session.send_tool_responses(
        [ToolResponse(call_id="call_abc", name="set_volume", payload={"ok": True})]
    )
    await session.cancel_response()

    sent_types = [f["type"] for f in sent_frames]
    assert "input_audio_buffer.append" in sent_types
    assert "conversation.item.create" in sent_types
    assert "response.create" in sent_types
    assert "response.cancel" in sent_types

    events = [ev async for ev in session.receive()]
    assert [e.kind for e in events] == [
        "ready",
        "interrupted",
        "input_transcript",
        "tool_call",
        "audio",
        "output_transcript",
        "turn_complete",
        "error",
    ]
    assert events[3].tool_calls[0].arguments == {"mute": "on"}
    assert events[4].audio_bytes == audio_chunk
    assert events[7].error == "rate limited"

    await session.close()
    assert ws.closed is True


def test_create_realtime_session_factory_and_audio_commands(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gem-key")
    monkeypatch.setenv("OPENAI_API_KEY", "oai-key")

    gem = create_realtime_session(OmadiveConfig(provider=ProviderConfig(provider="gemini")))
    assert isinstance(gem, GeminiLiveSession)
    assert gem.input_sample_rate == 16000
    assert gem.voice_name is None  # Must NOT send OpenAI's 'alloy' voice to Gemini by default!

    oai = create_realtime_session(OmadiveConfig(provider=ProviderConfig(provider="openai")))
    assert isinstance(oai, OpenAIRealtimeSession)
    assert oai.input_sample_rate == 24000
    assert oai.voice == "alloy"

    with pytest.raises(RuntimeError, match="requires provider 'gemini' or 'openai'"):
        create_realtime_session(OmadiveConfig(provider=ProviderConfig(provider="ollama")))

    # Verify default activation mode remains privacy-first Push-to-Talk
    assert OmadiveConfig().audio.activation_mode == "ptt"

    # Verify capture command honors live sample-rate override (24 kHz for OpenAI Realtime)
    cmd = build_capture_command(AudioConfig(backend="pw-record"), sample_rate=24000)
    assert "24000" in cmd

    # Verify playback command builder across pw-cat, paplay fallback, and missing binary
    monkeypatch.setattr(
        "omadive.audio.playback.shutil.which",
        lambda name: "/usr/bin/pw-cat" if name == "pw-cat" else None,
    )
    play_pw = build_playback_command(sample_rate=24000)
    assert play_pw[0] == "/usr/bin/pw-cat" and "24000" in play_pw

    monkeypatch.setattr(
        "omadive.audio.playback.shutil.which",
        lambda name: "/usr/bin/paplay" if name == "paplay" else None,
    )
    play_pa = build_playback_command(sample_rate=24000)
    assert play_pa[0] == "/usr/bin/paplay" and "--rate=24000" in play_pa

    monkeypatch.setattr("omadive.audio.playback.shutil.which", lambda _name: None)
    with pytest.raises(RuntimeError, match="pw-cat"):
        build_playback_command(sample_rate=24000)


# ---------------------------------------------------------------------------
# 3. LiveVoiceController + Daemon Integration (Tools, Confirmation, Barge-In, Abort)
# ---------------------------------------------------------------------------

class _StubLLM(LLMProvider):
    name = "stub"

    async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
        return ProviderTurn(text="ok")


class _FakeAudioPlayer:
    def __init__(self, *, sample_rate: int = 24000, channels: int = 1) -> None:
        self.sample_rate = sample_rate
        self.written: list[bytes] = []
        self.interrupt_count = 0
        self.closed = False

    async def write(self, pcm_bytes: bytes) -> None:
        self.written.append(pcm_bytes)

    async def interrupt(self) -> None:
        self.interrupt_count += 1

    async def close(self) -> None:
        self.closed = True


class _FakeRealtimeSession(RealtimeSession):
    name = "fake-live"
    model = "fake-live-1"
    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(self) -> None:
        self.queue: asyncio.Queue[RealtimeEvent | None] = asyncio.Queue()
        self.audio_in: list[bytes] = []
        self.images_in: list[bytes] = []
        self.tool_responses: list[list[ToolResponse]] = []
        self.cancel_calls = 0
        self.closed = False
        self.connected = asyncio.Event()

    async def connect(self, *, system_prompt: str, tools: list[ToolSpec]) -> None:
        self.connected.set()

    async def send_audio(self, pcm_bytes: bytes) -> None:
        self.audio_in.append(pcm_bytes)

    async def send_image(self, image_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        self.images_in.append(image_bytes)

    async def send_text(self, text: str, *, end_of_turn: bool = True) -> None:
        return None

    async def send_tool_responses(self, responses: list[ToolResponse]) -> None:
        self.tool_responses.append(responses)

    async def cancel_response(self) -> None:
        self.cancel_calls += 1

    async def receive(self) -> AsyncIterator[RealtimeEvent]:
        while True:
            ev = await self.queue.get()
            if ev is None:
                break
            yield ev

    async def close(self) -> None:
        self.closed = True
        await self.queue.put(None)


@pytest.mark.asyncio
async def test_daemon_live_mode_tools_barge_in_and_abort(tmp_path: Path) -> None:
    sock = tmp_path / "omadive-live.sock"
    audit_path = tmp_path / "state" / "history.jsonl"

    cfg = OmadiveConfig(
        socket_path=sock,
        audio=AudioConfig(activation_mode="ptt"),
        safety=SafetyConfig(
            osd_feedback=False,
            confirm_destructive=True,
            audit_log=True,
            audit_log_path=audit_path,
        ),
        fast_path=FastPathConfig(enabled=False),
    )

    reg = ToolRegistry()
    ws_calls: list[str] = []
    slow_started = asyncio.Event()
    slow_cancelled = asyncio.Event()

    async def fake_ws(target: str) -> dict[str, Any]:
        ws_calls.append(target)
        return {"workspace": target}

    async def fake_slow() -> dict[str, Any]:
        slow_started.set()
        try:
            await asyncio.sleep(10.0)
        except asyncio.CancelledError:
            slow_cancelled.set()
            raise
        return {"done": True}

    reg.register(name="switch_workspace", description="ws", parameters={"type": "object", "properties": {}}, handler=fake_ws, risk=ToolRisk.ACTION)
    reg.register(name="slow_task", description="slow", parameters={"type": "object", "properties": {}}, handler=fake_slow, risk=ToolRisk.ACTION)

    fake_session = _FakeRealtimeSession()
    fake_player = _FakeAudioPlayer()

    async def fake_pcm_stream(_cfg: AudioConfig, *, sample_rate: int | None = None) -> AsyncIterator[bytes]:
        yield b"\x01\x02" * 160
        await asyncio.sleep(10.0)

    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=_StubLLM())
    daemon = OmadiveDaemon(
        cfg,
        registry=reg,
        agent=agent,
        realtime_session_factory=lambda _c: fake_session,
        pcm_stream_factory=fake_pcm_stream,
        audio_player_factory=lambda **kw: fake_player,
    )
    await daemon.start()
    try:
        # Switch to opt-in `live` mode via IPC and start streaming
        res_mode = await send_daemon_command(sock, {"cmd": "set_mode", "mode": "live"})
        assert res_mode["ok"] and res_mode["status"]["mode"] == "live"

        res_start = await send_daemon_command(sock, {"cmd": "start"})
        assert res_start["ok"] and res_start["status"]["active"] is True
        await asyncio.wait_for(fake_session.connected.wait(), timeout=2.0)
        await asyncio.sleep(0.05)
        assert len(fake_session.audio_in) >= 1

        # 1. Normal live turn: transcript -> tool call -> audio reply -> turn_complete
        await fake_session.queue.put(RealtimeEvent(kind="input_transcript", text="Workspace 4"))
        await fake_session.queue.put(
            RealtimeEvent(
                kind="tool_call",
                tool_calls=[ToolCall(id="c1", name="switch_workspace", arguments={"target": "4"})],
            )
        )
        for _ in range(30):
            if fake_session.tool_responses:
                break
            await asyncio.sleep(0.02)
        assert ws_calls == ["4"]
        assert fake_session.tool_responses[0][0].payload["ok"] is True

        await fake_session.queue.put(RealtimeEvent(kind="audio", audio_bytes=b"\x05\x06" * 50))
        await fake_session.queue.put(RealtimeEvent(kind="output_transcript", text="Switched to 4."))
        await fake_session.queue.put(RealtimeEvent(kind="turn_complete"))
        await asyncio.sleep(0.05)

        assert len(fake_player.written) == 1
        entries = read_audit_history(audit_path, limit=5)
        assert len(entries) == 1
        assert entries[0]["source"] == "live"
        assert entries[0]["command"] == "Workspace 4"

        # 2. Server-detected barge-in (`interrupted`) cuts off playback AND cancels in-flight tool chain!
        await fake_session.queue.put(
            RealtimeEvent(kind="tool_call", tool_calls=[ToolCall(id="c2", name="slow_task", arguments={})])
        )
        await asyncio.wait_for(slow_started.wait(), timeout=2.0)
        await fake_session.queue.put(RealtimeEvent(kind="interrupted"))
        await asyncio.wait_for(slow_cancelled.wait(), timeout=2.0)
        assert fake_player.interrupt_count >= 1

        # 3. Explicit `omadive abort` cancels response, suppresses trailing audio until next turn,
        #    audits partial turn, and keeps live mode armed!
        await fake_session.queue.put(RealtimeEvent(kind="input_transcript", text="Workspace 5"))
        await fake_session.queue.put(
            RealtimeEvent(
                kind="tool_call",
                tool_calls=[ToolCall(id="c3", name="switch_workspace", arguments={"target": "5"})],
            )
        )
        for _ in range(30):
            if len(fake_session.tool_responses) >= 2:
                break
            await asyncio.sleep(0.02)

        written_before_abort = len(fake_player.written)
        res_abort = await send_daemon_command(sock, {"cmd": "abort"})
        assert res_abort["ok"]
        assert res_abort["status"]["active"] is True
        assert fake_session.cancel_calls >= 1
        assert fake_player.interrupt_count >= 2

        # Stray audio chunk arriving after abort MUST be dropped (must NOT respawn playback!)
        await fake_session.queue.put(RealtimeEvent(kind="audio", audio_bytes=b"\x99\x88" * 50))
        await asyncio.sleep(0.05)
        assert len(fake_player.written) == written_before_abort

        # Abort recorded an audit entry with error="Aborted"
        entries_after_abort = read_audit_history(audit_path, limit=5)
        assert entries_after_abort[-1]["ok"] is False
        assert entries_after_abort[-1]["error"] == "Aborted"
        assert entries_after_abort[-1]["command"] == "Workspace 5"
    finally:
        await daemon.close()
    assert fake_session.closed is True
    assert fake_player.closed is True


@pytest.mark.asyncio
async def test_live_mode_stop_does_not_hang_max_steps_trips_and_eof_deactivates(tmp_path: Path) -> None:
    sock = tmp_path / "omadive-live-edge.sock"
    audit_path = tmp_path / "state" / "history.jsonl"
    cfg = OmadiveConfig(
        socket_path=sock,
        audio=AudioConfig(activation_mode="live"),
        safety=SafetyConfig(
            osd_feedback=False,
            max_steps=2,
            audit_log=True,
            audit_log_path=audit_path,
        ),
        fast_path=FastPathConfig(enabled=False),
    )

    reg = ToolRegistry()
    step_count = 0
    slow_started = asyncio.Event()
    mic_cancelled = asyncio.Event()

    async def fake_step() -> dict[str, Any]:
        nonlocal step_count
        step_count += 1
        return {"step": step_count}

    async def fake_slow() -> dict[str, Any]:
        slow_started.set()
        await asyncio.sleep(30.0)
        return {"ok": True}

    async def fake_cap(scope: str = "active_window") -> dict[str, Any]:
        return {"scope": scope, "_image_bytes": b"\xff\xd8\xff\xd9", "_image_mime_type": "image/jpeg"}

    reg.register(name="step_tool", description="s", parameters={"type": "object", "properties": {}}, handler=fake_step)
    reg.register(name="slow_tool", description="sl", parameters={"type": "object", "properties": {}}, handler=fake_slow)
    reg.register(name="capture_screen", description="cap", parameters={"type": "object", "properties": {}}, handler=fake_cap)

    fake_session = _FakeRealtimeSession()
    fake_player = _FakeAudioPlayer()

    async def fake_pcm_stream(_cfg: AudioConfig, *, sample_rate: int | None = None) -> AsyncIterator[bytes]:
        try:
            yield b"\x01\x02" * 160
            await asyncio.sleep(30.0)
        except asyncio.CancelledError:
            mic_cancelled.set()
            raise

    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=_StubLLM())
    daemon = OmadiveDaemon(
        cfg,
        registry=reg,
        agent=agent,
        realtime_session_factory=lambda _c: fake_session,
        pcm_stream_factory=fake_pcm_stream,
        audio_player_factory=lambda **kw: fake_player,
    )
    await daemon.start()
    try:
        await send_daemon_command(sock, {"cmd": "start"})
        await asyncio.wait_for(fake_session.connected.wait(), timeout=2.0)

        # 1. `live_frame` IPC pushes an on-demand screenshot into the live session
        res_frame = await send_daemon_command(sock, {"cmd": "live_frame"})
        assert res_frame["ok"] is True
        assert fake_session.images_in == [b"\xff\xd8\xff\xd9"]

        # 2. Blocker 3 regression: multi-round tool calls accumulate `_turn_steps` and trip `max_steps=2`
        await fake_session.queue.put(RealtimeEvent(kind="input_transcript", text="Run three steps"))
        for idx in range(3):
            await fake_session.queue.put(
                RealtimeEvent(kind="tool_call", tool_calls=[ToolCall(id=f"s{idx}", name="step_tool", arguments={})])
            )
            # Even if a provider emits turn_complete while tools are pending, steps MUST NOT reset!
            await fake_session.queue.put(RealtimeEvent(kind="turn_complete"))
        for _ in range(40):
            if len(fake_session.tool_responses) >= 3:
                break
            await asyncio.sleep(0.02)
        assert step_count == 2  # 3rd call blocked by max_steps=2!
        assert fake_session.tool_responses[2][0].payload["ok"] is False
        assert "max_steps" in fake_session.tool_responses[2][0].payload["error"]
        await fake_session.queue.put(RealtimeEvent(kind="output_transcript", text="Hit limit."))
        await fake_session.queue.put(RealtimeEvent(kind="turn_complete"))
        await asyncio.sleep(0.05)

        # All 3 tool attempts recorded in a single combined audit entry (not fragmented!)
        hist = read_audit_history(audit_path, limit=5)
        assert len(hist) == 1
        assert hist[0]["command"] == "Run three steps"
        assert len(hist[0]["actions"]) == 3

        # 3. Blocker 2 regression: stop_listening while slow_tool + turn_complete are active MUST NOT HANG
        await fake_session.queue.put(
            RealtimeEvent(kind="tool_call", tool_calls=[ToolCall(id="hang1", name="slow_tool", arguments={})])
        )
        await asyncio.wait_for(slow_started.wait(), timeout=2.0)
        await fake_session.queue.put(RealtimeEvent(kind="turn_complete"))
        await asyncio.sleep(0.02)

        res_stop = await asyncio.wait_for(send_daemon_command(sock, {"cmd": "stop"}), timeout=1.5)
        assert res_stop["ok"] and res_stop["status"]["active"] is False
        await asyncio.wait_for(mic_cancelled.wait(), timeout=1.0)
        assert fake_session.closed is True

        # 4. Blocker 1 + Should-fix (deaf session): clean EOF on mic stream deactivates daemon (`active=False`)
        eof_session = _FakeRealtimeSession()

        async def finite_mic(_cfg: AudioConfig, *, sample_rate: int | None = None) -> AsyncIterator[bytes]:
            yield b"\x01\x02" * 160
            # Mic ends cleanly immediately (EOF)

        daemon._realtime_session_factory = lambda _c: eof_session
        daemon._pcm_stream_factory = finite_mic
        await send_daemon_command(sock, {"cmd": "start"})
        for _ in range(30):
            st = await send_daemon_command(sock, {"cmd": "status"})
            if st["status"]["active"] is False and st["status"]["state"] == "off":
                break
            await asyncio.sleep(0.05)
        st_final = await send_daemon_command(sock, {"cmd": "status"})
        assert st_final["status"]["active"] is False
        assert st_final["status"]["state"] == "off"
        assert eof_session.closed is True
    finally:
        await daemon.close()


@pytest.mark.asyncio
async def test_pipewire_audio_player_write_is_non_blocking_and_interrupt_clears_queue(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    drain_gate = asyncio.Event()

    class SlowStdin:
        closed = False

        def write(self, data: bytes) -> None:
            pass

        async def drain(self) -> None:
            await drain_gate.wait()

        def close(self) -> None:
            self.closed = True

    class FakeProc:
        pid = 999999
        returncode: int | None = None
        stdin = SlowStdin()

        def terminate(self) -> None:
            self.returncode = -15

        def kill(self) -> None:
            self.returncode = -9

        async def wait(self) -> int:
            self.returncode = -15
            return -15

    async def fake_exec(*args: Any, **kwargs: Any) -> FakeProc:
        return FakeProc()

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr("omadive.audio.playback.build_playback_command", lambda **kw: ["fake-pw-cat"])

    player = PipeWireAudioPlayer(sample_rate=24000)
    # Enqueuing 20 chunks MUST return immediately even while stdin.drain() is stalled!
    await asyncio.wait_for(
        asyncio.gather(*(player.write(b"\x01\x02" * 480) for _ in range(20))),
        timeout=0.3,
    )
    assert player.is_playing
    # Interrupt MUST immediately clear the queue & stop playback without waiting for drain_gate!
    await asyncio.wait_for(player.interrupt(), timeout=0.5)
    assert not player.is_playing
