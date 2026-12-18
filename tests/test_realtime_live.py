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
from omadive.audio.playback import build_playback_command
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
from omadive.tools import ToolRegistry, ToolRisk, ToolSpec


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

    class FakeAsyncSession:
        async def send_realtime_input(self, **kwargs: Any) -> None:
            sent_realtime.append(kwargs)

        async def send_tool_response(self, **kwargs: Any) -> None:
            sent_tool_resps.append(kwargs)

        async def send_client_content(self, **kwargs: Any) -> None:
            sent_realtime.append({"client_content": kwargs})

        async def receive(self) -> AsyncIterator[Any]:
            for m in server_msgs:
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
    ]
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
        json.dumps({"type": "response.audio.delta", "delta": base64.b64encode(audio_chunk).decode("ascii")}),
        json.dumps({"type": "response.audio_transcript.delta", "delta": "Muted."}),
        json.dumps({"type": "response.done"}),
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

    oai = create_realtime_session(OmadiveConfig(provider=ProviderConfig(provider="openai")))
    assert isinstance(oai, OpenAIRealtimeSession)
    assert oai.input_sample_rate == 24000

    with pytest.raises(RuntimeError, match="requires provider 'gemini' or 'openai'"):
        create_realtime_session(OmadiveConfig(provider=ProviderConfig(provider="ollama")))

    # Verify default activation mode remains privacy-first Push-to-Talk
    assert OmadiveConfig().audio.activation_mode == "ptt"

    # Verify capture command honors live sample-rate override (24 kHz for OpenAI Realtime)
    cmd = build_capture_command(AudioConfig(backend="pw-record"), sample_rate=24000)
    assert "24000" in cmd
    play_cmd = build_playback_command(sample_rate=24000)
    assert any("24000" in part for part in play_cmd)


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
        self.tool_responses: list[list[ToolResponse]] = []
        self.cancel_calls = 0
        self.closed = False
        self.connected = asyncio.Event()

    async def connect(self, *, system_prompt: str, tools: list[ToolSpec]) -> None:
        self.connected.set()

    async def send_audio(self, pcm_bytes: bytes) -> None:
        self.audio_in.append(pcm_bytes)

    async def send_image(self, image_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        return None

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

        # 3. Explicit `omadive abort` cancels response, flushes audio, and keeps live mode armed!
        res_abort = await send_daemon_command(sock, {"cmd": "abort"})
        assert res_abort["ok"]
        assert res_abort["status"]["active"] is True
        assert fake_session.cancel_calls >= 1
        assert fake_player.interrupt_count >= 2
    finally:
        await daemon.close()
    assert fake_session.closed is True
    assert fake_player.closed is True
