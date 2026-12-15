"""Tests for PipeWire SpeechSegmenter and OmadiveDaemon Unix socket IPC."""

from __future__ import annotations

import array
import asyncio
import json
import math
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audio.capture import AudioEvent, SpeechSegmenter, build_capture_command, frame_rms, pcm_to_wav
from omadive.config import AudioConfig, OmadiveConfig
from omadive.daemon import OmadiveDaemon, send_daemon_command
from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.tools import ToolRegistry, ToolRisk


def _make_sine_frame(amplitude: int, samples: int = 320, freq: float = 440.0, rate: int = 16000) -> bytes:
    arr = array.array(
        "h",
        [int(amplitude * math.sin(2.0 * math.pi * freq * i / rate)) for i in range(samples)],
    )
    return arr.tobytes()


def test_build_capture_command_includes_raw_flag() -> None:
    pw_cmd = build_capture_command(AudioConfig(pw_target="my-mic"))
    assert pw_cmd[:2] == ["pw-record", "--raw"]
    assert "--target" in pw_cmd and "my-mic" in pw_cmd

    parec_cmd = build_capture_command(AudioConfig(backend="parec", pw_target="alsa_input.usb"))
    assert parec_cmd[:2] == ["parec", "--raw"]
    assert "--device=alsa_input.usb" in parec_cmd


def test_speech_segmenter_detects_utterance_and_ignores_clicks() -> None:
    cfg = AudioConfig(
        sample_rate=16000,
        frame_ms=20,
        speech_threshold=500,
        pre_roll_ms=60,
        silence_ms=100,
        min_speech_ms=80,
    )
    seg = SpeechSegmenter(cfg)
    silence = _make_sine_frame(20)
    speech = _make_sine_frame(3000)
    assert frame_rms(speech) > 1500

    # Brief 1-frame click (20ms < min_speech_ms=80ms) must NOT emit an utterance
    for _ in range(3):
        assert seg.feed(silence) == []
    assert [e.kind for e in seg.feed(speech)] == ["speech_start"]
    emitted: list[AudioEvent] = []
    for _ in range(6):
        emitted.extend(seg.feed(silence))
    assert not any(e.kind == "utterance" for e in emitted)

    # Sustained speech (6 frames = 120ms) followed by 5 silent frames (100ms) emits WAV utterance
    events: list[AudioEvent] = []
    for _ in range(6):
        events.extend(seg.feed(speech))
    for _ in range(5):
        events.extend(seg.feed(silence))

    utterances = [e for e in events if e.kind == "utterance"]
    assert len(utterances) == 1
    assert utterances[0].wav_bytes.startswith(b"RIFF")
    assert utterances[0].duration_ms >= 220

    # Direct WAV helper check
    wav = pcm_to_wav(speech)
    assert wav[:4] == b"RIFF" and b"WAVE" in wav[:16]


def test_speech_segmenter_hysteresis_keeps_soft_syllables_and_short_pauses() -> None:
    cfg = AudioConfig(
        sample_rate=16000,
        frame_ms=20,
        speech_threshold=400,
        continue_ratio=0.5,
        pre_roll_ms=60,
        silence_ms=160,  # 8 frames
        min_speech_ms=60,
    )
    seg = SpeechSegmenter(cfg)
    silence = _make_sine_frame(20)
    loud = _make_sine_frame(1200)  # RMS ~ 850 (above start threshold 400)
    soft = _make_sine_frame(350)   # RMS ~ 247 (below start 400, above continue 200)

    # Start speaking loudly
    assert [e.kind for e in seg.feed(loud)] == ["speech_start"]
    # Short mid-sentence pause (4 silent frames = 80ms < 160ms)
    for _ in range(4):
        assert seg.feed(silence) == []
    # Continue with softer syllable -> must reset silence counter and NOT cut off!
    for _ in range(5):
        assert seg.feed(soft) == []
    # Another short pause (4 frames) + loud word -> still one continuous utterance!
    for _ in range(4):
        assert seg.feed(silence) == []
    for _ in range(3):
        assert seg.feed(loud) == []

    # Final silence (8 frames = 160ms) completes the single full utterance
    done: list[AudioEvent] = []
    for _ in range(8):
        done.extend(seg.feed(silence))
    assert len(done) == 1 and done[0].kind == "utterance"
    assert done[0].duration_ms >= 480


class StubLLM(LLMProvider):
    name = "stub"
    supports_native_audio = True

    async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
        if any(m.role == "tool" for m in messages):
            return ProviderTurn(text="Fenster maximiert.")
        return ProviderTurn(tool_calls=[ToolCall(id="1", name="toggle_fullscreen", arguments={"mode": "maximize"})])


@pytest.mark.asyncio
async def test_daemon_socket_toggle_text_subscribe_and_voice(tmp_path: Path) -> None:
    sock_path = tmp_path / "omadive.sock"
    cfg = OmadiveConfig(socket_path=sock_path)

    reg = ToolRegistry()
    calls: list[str] = []

    async def fake_state() -> dict[str, Any]:
        return {"active_workspace": {"id": 1}, "windows": []}

    async def fake_fs(mode: str = "full") -> dict[str, Any]:
        calls.append(f"fullscreen:{mode}")
        return {"mode": mode}

    reg.register(name="get_desktop_state", description="state", parameters={"type": "object", "properties": {}}, handler=fake_state, risk=ToolRisk.READ)
    reg.register(name="toggle_fullscreen", description="fs", parameters={"type": "object", "properties": {"mode": {"type": "string"}}}, handler=fake_fs, risk=ToolRisk.ACTION)

    voice_done = asyncio.Event()

    async def fake_audio_stream(_audio_cfg: AudioConfig) -> AsyncIterator[AudioEvent]:
        yield AudioEvent(kind="speech_start")
        yield AudioEvent(kind="utterance", wav_bytes=pcm_to_wav(_make_sine_frame(2000)), duration_ms=400)
        voice_done.set()
        await asyncio.sleep(30)

    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=StubLLM())
    daemon = OmadiveDaemon(cfg, registry=reg, agent=agent, audio_stream_factory=fake_audio_stream)
    await daemon.start()

    try:
        # Initial status is off
        st = await send_daemon_command(sock_path, {"cmd": "status"})
        assert st["ok"] and st["status"]["state"] == "off"

        # Open a live subscriber stream (like BarWidget.qml)
        sub_reader, sub_writer = await asyncio.open_unix_connection(str(sock_path))
        sub_writer.write((json.dumps({"cmd": "subscribe"}) + "\n").encode())
        await sub_writer.drain()
        first_line = json.loads((await asyncio.wait_for(sub_reader.readline(), timeout=2.0)).decode())
        assert first_line["state"] == "off"

        # Toggle voice ON -> fake_audio_stream emits utterance -> tool executes
        toggled = await send_daemon_command(sock_path, {"cmd": "toggle"})
        assert toggled["ok"] and toggled["status"]["active"] is True

        await asyncio.wait_for(voice_done.wait(), timeout=2.0)
        # Wait briefly for agent loop to complete
        for _ in range(20):
            if "fullscreen:maximize" in calls:
                break
            await asyncio.sleep(0.05)
        assert "fullscreen:maximize" in calls

        # Text command through daemon works too
        text_res = await send_daemon_command(sock_path, {"cmd": "text", "text": "Maximieren"})
        assert text_res["ok"]
        assert text_res["reply"] == "Fenster maximiert."

        # Toggle OFF stops voice loop cleanly
        stopped = await send_daemon_command(sock_path, {"cmd": "toggle"})
        assert stopped["ok"] and stopped["status"]["active"] is False
        assert stopped["status"]["state"] == "off"

        sub_writer.close()
        await sub_writer.wait_closed()
    finally:
        await daemon.close()
