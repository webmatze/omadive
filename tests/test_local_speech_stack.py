"""Tests for Wave 3B (#8 & #7): sherpa-onnx / faster-whisper local ASR, Silero neural VAD, openWakeWord, and doctor."""

from __future__ import annotations

import asyncio
import importlib.util
import struct
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omadive.agent import DesktopAgent
from omadive.audio.capture import AudioEvent, SpeechSegmenter, pcm_to_wav
from omadive.audio.vad import SileroSpeechDetector, WakeWordDetector
from omadive.config import AudioConfig, FastPathConfig, OmadiveConfig, ProviderConfig, SafetyConfig, load_config
from omadive.daemon import OmadiveDaemon
from omadive.doctor import run_doctor
from omadive.providers.base import LLMProvider, Message, ProviderTurn
from omadive.providers.factory import create_stt_provider
from omadive.providers.stt import (
    FasterWhisperSTTProvider,
    SherpaOnnxSTTProvider,
    WhisperCliSTTProvider,
    discover_sherpa_model,
)
from omadive.tools import ToolRegistry


def _make_pcm_frame(amplitude: int, samples: int = 320) -> bytes:
    """Create a 20ms (320-sample @ 16 kHz) s16le mono PCM frame."""
    return struct.pack(f"<{samples}h", *([amplitude] * samples))


# ---------------------------------------------------------------------------
# 1. Local Low-Latency ASR Backends (#8): sherpa-onnx & faster-whisper
# ---------------------------------------------------------------------------

def test_discover_sherpa_model_in_xdg_data_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("OMADIVE_SHERPA_MODEL", raising=False)

    # Unrelated sherpa-onnx model (e.g. KWS zipformer sorting alphabetically before sense-voice) must be ignored
    kws_dir = tmp_path / "omadive" / "models" / "sherpa-onnx-kws-zipformer"
    kws_dir.mkdir(parents=True)
    (kws_dir / "encoder.onnx").write_bytes(b"kws-encoder")
    (kws_dir / "tokens.txt").write_text("k 0\n", encoding="utf-8")

    model_dir = tmp_path / "omadive" / "models" / "sherpa-onnx-sense-voice-int8"
    model_dir.mkdir(parents=True)
    model_onnx = model_dir / "model.int8.onnx"
    tokens_txt = model_dir / "tokens.txt"
    model_onnx.write_bytes(b"fake-onnx")
    tokens_txt.write_text("a 0\n", encoding="utf-8")

    found = discover_sherpa_model()
    assert found == (model_onnx, tokens_txt)
    assert discover_sherpa_model(str(model_onnx)) == (model_onnx, tokens_txt)

    # An invalid explicit path must return None rather than silently falling through to auto-discovery
    assert discover_sherpa_model(str(tmp_path / "does-not-exist")) is None
    monkeypatch.setenv("OMADIVE_SHERPA_MODEL", str(tmp_path / "also-missing"))
    assert discover_sherpa_model() is None


@pytest.mark.asyncio
async def test_sherpa_onnx_stt_decodes_wav_strips_sensevoice_tags_and_reuses_recognizer() -> None:
    factory_calls = 0
    seen_rates: list[int] = []
    seen_lengths: list[int] = []

    class FakeStream:
        def __init__(self) -> None:
            self.result = SimpleNamespace(text="<|en|><|NEUTRAL|><|Speech|>Switch to workspace 2")

        def accept_waveform(self, sample_rate: int, samples: list[float]) -> None:
            seen_rates.append(sample_rate)
            seen_lengths.append(len(samples))

    class FakeRecognizer:
        def create_stream(self) -> FakeStream:
            return FakeStream()

        def decode_stream(self, stream: FakeStream) -> None:
            pass

    def fake_factory(*, language: str | None = None) -> FakeRecognizer:
        nonlocal factory_calls
        factory_calls += 1
        return FakeRecognizer()

    provider = SherpaOnnxSTTProvider(language="en", recognizer_factory=fake_factory)
    wav = pcm_to_wav(_make_pcm_frame(4000, samples=1600), sample_rate=16000, channels=1)

    t1 = await provider.transcribe(wav, language="en")
    t2 = await provider.transcribe(wav, language="en")
    assert t1 == "Switch to workspace 2"
    assert t2 == "Switch to workspace 2"
    assert factory_calls == 1  # Loaded once and cached in memory
    assert seen_rates == [16000, 16000]
    assert seen_lengths == [1600, 1600]


def test_sherpa_onnx_missing_package_hint_is_accurate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    model_dir = tmp_path / "sensevoice"
    model_dir.mkdir()
    (model_dir / "model.int8.onnx").write_bytes(b"fake")
    (model_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")

    import importlib

    real_import = importlib.import_module

    def fake_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "sherpa_onnx":
            raise ImportError("No module named 'sherpa_onnx'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    provider = SherpaOnnxSTTProvider(model_dir=str(model_dir))
    with pytest.raises(RuntimeError) as exc_info:
        provider._get_recognizer("en")
    assert "uv pip install sherpa-onnx" in str(exc_info.value)
    assert "omadive[local]" not in str(exc_info.value)


@pytest.mark.asyncio
async def test_faster_whisper_stt_transcribes_segments_and_cleans_noise() -> None:
    factory_calls = 0
    seen_kwargs: list[dict[str, Any]] = []

    class FakeModel:
        def transcribe(self, audio_source: Any, **kwargs: Any) -> tuple[list[Any], Any]:
            seen_kwargs.append(kwargs)
            assert audio_source.read(4) == b"RIFF"
            segs = [
                SimpleNamespace(text=" [BLANK_AUDIO] Open "),
                SimpleNamespace(text=" a terminal on workspace 2. "),
            ]
            return segs, SimpleNamespace(language="en")

    def fake_factory() -> FakeModel:
        nonlocal factory_calls
        factory_calls += 1
        return FakeModel()

    provider = FasterWhisperSTTProvider(
        model="small",
        language="de_DE.UTF-8",
        initial_prompt="Omarchy, Hyprland",
        model_factory=fake_factory,
    )
    wav = pcm_to_wav(_make_pcm_frame(3000, samples=1600), sample_rate=16000, channels=1)

    text = await provider.transcribe(wav, language="en-US")
    assert text == "Open a terminal on workspace 2."
    assert factory_calls == 1
    assert seen_kwargs[0]["vad_filter"] is True
    assert seen_kwargs[0]["language"] == "de"
    assert seen_kwargs[0]["initial_prompt"] == "Omarchy, Hyprland"

    provider_auto = FasterWhisperSTTProvider(language="auto", model_factory=fake_factory)
    await provider_auto.transcribe(wav, language="auto")
    assert "language" not in seen_kwargs[1]


def test_stt_factory_supports_sherpa_faster_whisper_and_keeps_whisper_cli_default(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Ignore any Omarchy voice model installed on the machine running the tests
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    monkeypatch.setattr("omadive.providers.factory._cli_omarchy_status", lambda: None)
    # Default `auto` with non-native-audio provider keeps zero-dep `whisper-cli`
    cfg_default = OmadiveConfig(provider=ProviderConfig(provider="ollama", stt_provider="auto"))
    assert isinstance(create_stt_provider(cfg_default), WhisperCliSTTProvider)

    cfg_sherpa = OmadiveConfig(provider=ProviderConfig(provider="ollama", stt_provider="sherpa-onnx"))
    assert isinstance(create_stt_provider(cfg_sherpa), SherpaOnnxSTTProvider)

    cfg_sv = OmadiveConfig(provider=ProviderConfig(provider="ollama", stt_provider="sensevoice"))
    assert isinstance(create_stt_provider(cfg_sv), SherpaOnnxSTTProvider)

    cfg_fw = OmadiveConfig(provider=ProviderConfig(provider="ollama", stt_provider="faster-whisper"))
    assert isinstance(create_stt_provider(cfg_fw), FasterWhisperSTTProvider)

    # Invalid enum env vars fail cleanly
    monkeypatch.setenv("OMADIVE_STT_PROVIDER", "nonexistent-stt")
    with pytest.raises(ValueError, match="OMADIVE_STT_PROVIDER"):
        load_config()
    monkeypatch.delenv("OMADIVE_STT_PROVIDER", raising=False)

    monkeypatch.setenv("OMADIVE_VAD_BACKEND", "invalid-vad")
    with pytest.raises(ValueError, match="OMADIVE_VAD_BACKEND"):
        load_config()
    monkeypatch.delenv("OMADIVE_VAD_BACKEND", raising=False)

    # Wake-word threshold & window env overrides + default model list
    assert AudioConfig().wake_word_models == ["hey_jarvis"]
    monkeypatch.setenv("OMADIVE_WAKE_WORD_THRESHOLD", "0.72")
    monkeypatch.setenv("OMADIVE_WAKE_WORD_WINDOW_SECONDS", "12.5")
    loaded = load_config()
    assert loaded.audio.wake_word_threshold == pytest.approx(0.72)
    assert loaded.audio.wake_word_window_seconds == pytest.approx(12.5)


# ---------------------------------------------------------------------------
# 2. Local Neural VAD (Silero) & Offline Wake Word (openWakeWord) (#7)
# ---------------------------------------------------------------------------

def test_silero_neural_vad_windows_512_samples_and_segments_utterance() -> None:
    scored_windows: list[int] = []
    # Return high speech probability for high-amplitude frames, low for silence
    def fake_score(samples: list[float], sample_rate: int) -> float:
        assert sample_rate == 16000
        scored_windows.append(len(samples))
        peak = max(abs(x) for x in samples)
        return 0.85 if peak > 0.05 else 0.05

    det = SileroSpeechDetector(sample_rate=16000, threshold=0.5, score_fn=fake_score)
    cfg = AudioConfig(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=40,
        min_speech_ms=60,
        silence_ms=100,
        vad_backend="silero",
        vad_threshold=0.5,
    )
    seg = SpeechSegmenter(cfg, speech_detector=det)

    silent = _make_pcm_frame(0)
    loud = _make_pcm_frame(6000)

    events: list[AudioEvent] = []
    for _ in range(4):
        events.extend(seg.feed(silent))
    assert events == []

    for _ in range(8):
        events.extend(seg.feed(loud))
    assert any(e.kind == "speech_start" for e in events)

    for _ in range(10):
        events.extend(seg.feed(silent))
    utterances = [e for e in events if e.kind == "utterance"]
    assert len(utterances) == 1
    assert utterances[0].wav_bytes.startswith(b"RIFF")
    # Every scored window is Silero's exact 512-sample size at 16 kHz
    assert scored_windows and all(n == 512 for n in scored_windows)

    with pytest.raises(ValueError, match="8000 Hz or 16000 Hz"):
        SileroSpeechDetector(sample_rate=44100, score_fn=fake_score)
    with pytest.raises(ValueError, match="mono"):
        SileroSpeechDetector(sample_rate=16000, channels=2, score_fn=fake_score)
    with pytest.raises(ValueError, match="16000 Hz"):
        WakeWordDetector(sample_rate=8000)
    with pytest.raises(ValueError, match="mono"):
        WakeWordDetector(sample_rate=16000, channels=2)
    assert WakeWordDetector().models == ["hey_jarvis"]


def test_wake_word_gate_blocks_all_audio_until_wake_phrase_and_disarms_after_command() -> None:
    now = [100.0]
    wake_active = [False]
    window_sizes: list[int] = []

    def fake_predict(pcm: Any) -> dict[str, float]:
        window_sizes.append(len(pcm))
        return {"hey_omadive": 0.92 if wake_active[0] else 0.04}

    wake_det = WakeWordDetector(
        models=["hey_omadive"],
        threshold=0.5,
        window_seconds=8.0,
        cooldown_seconds=1.5,
        predict_fn=fake_predict,
        clock=lambda: now[0],
    )
    cfg = AudioConfig(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=40,
        min_speech_ms=60,
        silence_ms=80,
        speech_threshold=300,
        wake_word_enabled=True,
    )
    seg = SpeechSegmenter(cfg, wake_detector=wake_det)
    loud = _make_pcm_frame(5000)
    silent = _make_pcm_frame(0)

    # 1. Even loud speech MUST produce ZERO events before the wake word triggers!
    pre_events: list[AudioEvent] = []
    for _ in range(12):
        pre_events.extend(seg.feed(loud))
    for _ in range(8):
        pre_events.extend(seg.feed(silent))
    assert pre_events == []
    assert window_sizes and all(n == WakeWordDetector.WINDOW_SAMPLES for n in window_sizes)

    # 2. Trigger wake word (4 x 320 samples = 1280-sample openWakeWord window) -> emits wake_word & opens gate
    wake_active[0] = True
    wake_events: list[AudioEvent] = []
    for _ in range(4):
        wake_events.extend(seg.feed(loud))
    assert any(e.kind == "wake_word" and e.wake_word == "hey_omadive" for e in wake_events)
    assert wake_det.is_awake is True

    # 3. User speaks command -> emits speech_start + utterance, then AUTOMATICALLY disarms back to standby
    wake_active[0] = False
    cmd_events: list[AudioEvent] = []
    for _ in range(6):
        cmd_events.extend(seg.feed(loud))
    for _ in range(6):
        cmd_events.extend(seg.feed(silent))
    assert any(e.kind == "speech_start" for e in cmd_events)
    assert any(e.kind == "utterance" for e in cmd_events)
    assert wake_det.is_awake is False

    # 4. Subsequent speech without wake word is once again ignored locally
    now[0] += 5.0
    post_events: list[AudioEvent] = []
    for _ in range(10):
        post_events.extend(seg.feed(loud))
    for _ in range(6):
        post_events.extend(seg.feed(silent))
    assert post_events == []


def test_wake_word_short_blip_keeps_gate_open_and_disarm_resets_model_state() -> None:
    now = [200.0]
    wake_active = [False]
    reset_calls = 0

    class FakeOwwModel:
        def reset(self) -> None:
            nonlocal reset_calls
            reset_calls += 1

    def fake_predict(pcm: Any) -> dict[str, float]:
        return {"hey_jarvis": 0.91 if wake_active[0] else 0.02}

    wake_det = WakeWordDetector(
        models=["hey_jarvis"],
        threshold=0.5,
        window_seconds=8.0,
        cooldown_seconds=1.5,
        predict_fn=fake_predict,
        clock=lambda: now[0],
    )
    wake_det._model = FakeOwwModel()
    cfg = AudioConfig(
        sample_rate=16000,
        frame_ms=20,
        pre_roll_ms=40,
        min_speech_ms=100,  # 5 frames minimum speech
        silence_ms=80,      # 4 frames silence ends utterance
        speech_threshold=300,
        wake_word_enabled=True,
    )
    seg = SpeechSegmenter(cfg, wake_detector=wake_det)
    loud = _make_pcm_frame(5000)
    silent = _make_pcm_frame(0)

    # Trigger wake word
    wake_active[0] = True
    evs: list[AudioEvent] = []
    for _ in range(4):
        evs.extend(seg.feed(loud))
    assert any(e.kind == "wake_word" for e in evs)
    assert wake_det.is_awake is True

    # Short 2-frame (40ms) blip below min_speech_ms (100ms) followed by silence must NOT disarm wake gate!
    wake_active[0] = False
    blip_evs: list[AudioEvent] = []
    for _ in range(2):
        blip_evs.extend(seg.feed(loud))
    for _ in range(6):
        blip_evs.extend(seg.feed(silent))
    assert not any(e.kind == "utterance" for e in blip_evs)
    assert wake_det.is_awake is True
    assert reset_calls == 0

    # Real spoken command inside the wake window still captures an utterance and then disarms + resets model
    now[0] += 1.0
    cmd_evs: list[AudioEvent] = []
    for _ in range(8):
        cmd_evs.extend(seg.feed(loud))
    for _ in range(6):
        cmd_evs.extend(seg.feed(silent))
    assert any(e.kind == "utterance" for e in cmd_evs)
    assert wake_det.is_awake is False
    assert reset_calls == 1


def test_wake_word_window_timeout_emits_wake_timeout_event() -> None:
    now = [300.0]
    wake_active = [True]

    def fake_predict(pcm: Any) -> dict[str, float]:
        return {"hey_jarvis": 0.9 if wake_active[0] else 0.01}

    wake_det = WakeWordDetector(
        models=["hey_jarvis"],
        threshold=0.5,
        window_seconds=4.0,
        predict_fn=fake_predict,
        clock=lambda: now[0],
    )
    cfg = AudioConfig(sample_rate=16000, frame_ms=20, wake_word_enabled=True)
    seg = SpeechSegmenter(cfg, wake_detector=wake_det)
    loud = _make_pcm_frame(4000)
    silent = _make_pcm_frame(0)

    evs: list[AudioEvent] = []
    for _ in range(4):
        evs.extend(seg.feed(loud))
    assert any(e.kind == "wake_word" for e in evs)

    # Advance clock past wake window without speaking -> emits exactly one wake_timeout event
    wake_active[0] = False
    now[0] += 5.0
    timeout_evs = seg.feed(silent)
    assert [e.kind for e in timeout_evs] == ["wake_timeout"]
    assert seg.feed(silent) == []


@pytest.mark.asyncio
async def test_daemon_handles_wake_word_and_wake_timeout_and_keeps_ptt_default(tmp_path: Path) -> None:
    assert OmadiveConfig().audio.activation_mode == "ptt"

    osd_seen: list[str] = []
    observed_states: list[str] = []

    class _StubLLM(LLMProvider):
        name = "stub"
        supports_native_audio = True

        async def generate(self, *, system_prompt: str, messages: list[Message], tools: list[Any]) -> ProviderTurn:
            return ProviderTurn(text="Done")

    async def fake_stream(_cfg: AudioConfig):
        yield AudioEvent(kind="wake_word", wake_word="hey_omadive")
        await asyncio.sleep(0.03)
        observed_states.append(daemon.state)
        yield AudioEvent(kind="wake_timeout")
        await asyncio.sleep(0.03)
        observed_states.append(daemon.state)

    cfg = OmadiveConfig(
        socket_path=tmp_path / "wake.sock",
        audio=AudioConfig(activation_mode="vad"),
        safety=SafetyConfig(osd_feedback=True, audit_log=False),
        fast_path=FastPathConfig(enabled=False),
    )
    reg = ToolRegistry()
    agent = DesktopAgent(config=cfg, registry=reg, llm_provider=_StubLLM())
    daemon = OmadiveDaemon(
        cfg,
        registry=reg,
        agent=agent,
        audio_stream_factory=fake_stream,
        osd_runner=lambda msg, _icon: osd_seen.append(msg),
    )
    await daemon.start_listening()
    await asyncio.sleep(0.12)
    await daemon.stop_listening()
    assert any("hey_omadive" in m for m in osd_seen)
    assert observed_states == ["speech", "listening"]


# ---------------------------------------------------------------------------
# 3. `omadive doctor` Checks for New ASR, Neural VAD, and Wake Word
# ---------------------------------------------------------------------------

def test_doctor_reports_sherpa_faster_whisper_silero_and_wake_word_status(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Default config: rms VAD + wake-word off -> vad_and_wake_word check is OK
    base_checks = {c.name: c for c in run_doctor(OmadiveConfig())}
    assert base_checks["vad_and_wake_word"].status == "ok"
    assert "VAD=rms" in base_checks["vad_and_wake_word"].detail

    # Missing optional deps fail cleanly with actionable hints
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    cfg_missing = OmadiveConfig(
        provider=ProviderConfig(provider="ollama", stt_provider="sherpa-onnx"),
        audio=AudioConfig(vad_backend="silero", wake_word_enabled=True),
    )
    checks_missing = {c.name: c for c in run_doctor(cfg_missing)}
    assert checks_missing["local_stt"].status == "fail"
    assert "sherpa-onnx" in checks_missing["local_stt"].hint
    assert checks_missing["vad_and_wake_word"].status == "fail"
    assert "silero-vad" in checks_missing["vad_and_wake_word"].hint
    assert "openwakeword" in checks_missing["vad_and_wake_word"].hint

    # When optional packages + model files are present, doctor reports OK
    model_dir = tmp_path / "sherpa-sensevoice"
    model_dir.mkdir()
    (model_dir / "model.int8.onnx").write_bytes(b"onnx")
    (model_dir / "tokens.txt").write_text("a 0\n", encoding="utf-8")

    monkeypatch.setattr(importlib.util, "find_spec", lambda name: object())
    cfg_ready = OmadiveConfig(
        provider=ProviderConfig(provider="ollama", stt_provider="sherpa-onnx", sherpa_model_dir=str(model_dir)),
        audio=AudioConfig(vad_backend="silero", wake_word_enabled=True),
    )
    checks_ready = {c.name: c for c in run_doctor(cfg_ready)}
    assert checks_ready["local_stt"].status == "ok"
    assert checks_ready["vad_and_wake_word"].status == "ok"

    cfg_fw_ready = OmadiveConfig(
        provider=ProviderConfig(provider="ollama", stt_provider="faster-whisper", faster_whisper_model="small"),
    )
    checks_fw = {c.name: c for c in run_doctor(cfg_fw_ready)}
    assert checks_fw["local_stt"].status == "ok"
    assert "faster-whisper" in checks_fw["local_stt"].detail

    # Missing custom wake-word model file path fails doctor cleanly
    cfg_bad_wake = OmadiveConfig(
        audio=AudioConfig(wake_word_enabled=True, wake_word_models=[str(tmp_path / "missing_wake.onnx")]),
    )
    checks_bad_wake = {c.name: c for c in run_doctor(cfg_bad_wake)}
    assert checks_bad_wake["vad_and_wake_word"].status == "fail"
    assert "missing_wake.onnx" in checks_bad_wake["vad_and_wake_word"].detail
