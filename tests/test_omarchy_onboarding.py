"""Tests for zero-config Omarchy-first onboarding: omarchy models text/voice discovery, provider=auto, STT, setup, and bindings."""

from __future__ import annotations

import array
import io
import json
import subprocess
import wave
from pathlib import Path
from typing import Any

import pytest

from omadive.cli import _install_hyprland_bindings, main as cli_main
from omadive.config import OmadiveConfig, ProviderConfig
from omadive.daemon import OmadiveDaemon
from omadive.doctor import run_doctor
from omadive.providers import factory as factory_mod
from omadive.providers import omarchy_models as om_mod
from omadive.providers.factory import (
    create_llm_provider,
    create_stt_provider,
    resolve_auto_provider,
)
from omadive.providers.omarchy_models import (
    OmarchyModelEndpoint,
    discover_omarchy_text_model,
    discover_omarchy_voice_model,
)
from omadive.providers.openai_compat import OpenAICompatibleProvider
from omadive.providers.stt import (
    OmarchyVoiceSTTProvider,
    OpenAIWhisperSTTProvider,
    WhisperCliSTTProvider,
    _wav_to_pcm_s16_mono,
)


def _make_wav(samples: list[int], *, sample_rate: int = 16000, channels: int = 1) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(array.array("h", samples).tobytes())
    return buf.getvalue()


def _isolate_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    cfg_root = tmp_path / "cfg"
    state_root = tmp_path / "state"
    data_root = tmp_path / "data"
    cfg_root.mkdir(parents=True, exist_ok=True)
    state_root.mkdir(parents=True, exist_ok=True)
    data_root.mkdir(parents=True, exist_ok=True)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(cfg_root))
    monkeypatch.setenv("XDG_STATE_HOME", str(state_root))
    monkeypatch.setenv("XDG_DATA_HOME", str(data_root))
    for key in (
        "OMADIVE_PROVIDER",
        "OMADIVE_MODEL",
        "OMADIVE_STT_PROVIDER",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OMARCHY_MODELS_API_KEY",
        "OMADIVE_OMARCHY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)
    return cfg_root, state_root


def test_discover_omarchy_text_and_voice_models_local_tailnet_and_security(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_root, state_root = _isolate_env(tmp_path, monkeypatch)
    local_state = state_root / "omarchy" / "agent-local"
    local_cfg = cfg_root / "omarchy" / "agent-local"
    local_state.mkdir(parents=True)
    (local_cfg / "remotes").mkdir(parents=True)
    (local_cfg / "key").write_text("local-secret-key\n", encoding="utf-8")

    # 1. Local status.json: ignores voice-router and non-loopback HTTP, finds stopped local & active voice
    (local_state / "status.json").write_text(
        json.dumps(
            {
                "last": "qwen3-local",
                "models": {
                    "omarchy-voice-router-0.6b": {
                        "kind": "voice-router",
                        "unit": "active",
                        "endpoint": "http://127.0.0.1:11439/v1",
                    },
                    "evil-remote-http": {
                        "kind": "text",
                        "unit": "active",
                        "endpoint": "http://192.168.1.99:8080/v1",
                    },
                    "qwen3-local": {
                        "kind": "text",
                        "unit": "inactive",
                        "endpoint": "http://127.0.0.1:11434/v1",
                        "model": "qwen3-14b",
                    },
                    "kokoro-whisper-voice": {
                        "kind": "voice",
                        "unit": "active",
                        "endpoint": "http://127.0.0.1:11435/v1",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    # Stopped local text model is skipped when include_stopped=False, returned when include_stopped=True
    assert discover_omarchy_text_model(include_stopped=False, cli_loader=lambda: None) is None
    stopped_ep = discover_omarchy_text_model(include_stopped=True, cli_loader=lambda: None)
    assert stopped_ep is not None
    assert stopped_ep.recipe == "qwen3-local"
    assert stopped_ep.model_id == "qwen3-14b"
    assert stopped_ep.running is False
    assert stopped_ep.api_key == "local-secret-key"

    # Active local voice model is discovered cleanly
    voice_ep = discover_omarchy_voice_model(include_stopped=False, cli_loader=lambda: None)
    assert voice_ep is not None
    assert voice_ep.recipe == "kokoro-whisper-voice"
    assert voice_ep.endpoint == "http://127.0.0.1:11435/v1"
    assert voice_ep.api_key == "local-secret-key"
    assert voice_ep.running is True

    # 2. Verified paired Tailnet text model beats stopped local; spoofed DNS or HTTP remote is rejected
    (local_cfg / "remotes" / "gpu-box.json").write_text(
        json.dumps({"dns": "gpu-box.tail123.ts.net"}),
        encoding="utf-8",
    )
    (local_cfg / "remotes" / "gpu-box.key").write_text("tailnet-secret\n", encoding="utf-8")
    (local_state / "network.json").write_text(
        json.dumps(
            {
                "models": {
                    "spoofed/text": {
                        "kind": "text",
                        "paired": True,
                        "offline": False,
                        "unit": "active",
                        "host": "gpu-box",
                        "endpoint": "https://attacker.example.com/v1",
                    },
                    "gpu-box/qwen3-32b": {
                        "kind": "text",
                        "paired": True,
                        "offline": False,
                        "unit": "active",
                        "host": "gpu-box",
                        "endpoint": "https://gpu-box.tail123.ts.net/v1",
                        "model": "qwen3-32b",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    tailnet_ep = discover_omarchy_text_model(include_stopped=True, cli_loader=lambda: None)
    assert tailnet_ep is not None
    assert tailnet_ep.remote is True
    assert tailnet_ep.host == "gpu-box"
    assert tailnet_ep.endpoint == "https://gpu-box.tail123.ts.net/v1"
    assert tailnet_ep.api_key == "tailnet-secret"


@pytest.mark.asyncio
async def test_omarchy_voice_stt_converts_wav_to_pcm_and_auto_starts_stopped_model() -> None:
    # Verify stereo WAV downmixes cleanly to mono s16le PCM
    stereo_wav = _make_wav([1000, 3000, -2000, -4000], sample_rate=16000, channels=2)
    pcm, sr = _wav_to_pcm_s16_mono(stereo_wav)
    assert sr == 16000
    mono_samples = array.array("h")
    mono_samples.frombytes(pcm)
    assert list(mono_samples) == [2000, -3000]

    started_recipes: list[str] = []
    captured: dict[str, Any] = {}

    stopped_ep = OmarchyModelEndpoint(
        recipe="omarchy-voice-best",
        kind="voice",
        endpoint="http://127.0.0.1:11435/v1",
        model_id="omarchy-voice-best",
        api_key="voice-token",
        running=False,
    )

    def fake_ensure(ep: OmarchyModelEndpoint) -> OmarchyModelEndpoint:
        started_recipes.append(ep.recipe)
        return OmarchyModelEndpoint(
            recipe=ep.recipe,
            kind=ep.kind,
            endpoint=ep.endpoint,
            model_id=ep.model_id,
            api_key=ep.api_key,
            running=True,
        )

    async def fake_post_bytes(
        url: str,
        body: bytes,
        *,
        content_type: str = "application/octet-stream",
        headers: dict[str, str] | None = None,
        timeout: float = 45.0,
    ) -> dict[str, Any]:
        captured["url"] = url
        captured["body"] = body
        captured["content_type"] = content_type
        captured["headers"] = headers or {}
        return {"text": " [BLANK_AUDIO] Switch to workspace 2 "}

    stt = OmarchyVoiceSTTProvider(
        endpoint=stopped_ep,
        http_post_bytes=fake_post_bytes,
        ensure_running_fn=fake_ensure,
    )
    text = await stt.transcribe(_make_wav([120, -120, 240, -240], sample_rate=16000, channels=1))
    assert text == "Switch to workspace 2"
    assert started_recipes == ["omarchy-voice-best"]
    assert captured["url"] == "http://127.0.0.1:11435/v1/audio/transcriptions?sample_rate=16000"
    assert captured["content_type"] == "application/octet-stream"
    assert captured["headers"]["Authorization"] == "Bearer voice-token"
    assert len(captured["body"]) == 8  # 4 int16 samples -> 8 raw PCM bytes (no WAV header)


def test_provider_auto_resolution_priority_and_stt_auto_privacy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_root, state_root = _isolate_env(tmp_path, monkeypatch)
    monkeypatch.setattr(factory_mod, "_cli_omarchy_status", lambda: None)
    monkeypatch.setattr(factory_mod, "is_ollama_reachable", lambda *_a, **_kw: False)

    # Default config now uses provider="auto"
    cfg = OmadiveConfig()
    assert cfg.provider.provider == "auto"

    # 1. Nothing configured -> crisp helpful RuntimeError
    with pytest.raises(RuntimeError, match="omadive setup --setup-omarchy"):
        resolve_auto_provider(cfg)

    # 2. Ollama reachable -> resolves to ollama
    monkeypatch.setattr(factory_mod, "is_ollama_reachable", lambda *_a, **_kw: True)
    prov, _detail = resolve_auto_provider(cfg)
    assert prov == "ollama"

    # 3. Cloud key beats Ollama
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    prov, _detail = resolve_auto_provider(cfg)
    assert prov == "openai"

    # Privacy check: local Ollama with OPENAI_API_KEY set must NOT auto-route audio to OpenAI cloud
    ollama_cfg = OmadiveConfig(provider=ProviderConfig(provider="ollama", stt_provider="auto"))
    ollama_llm = create_llm_provider(ollama_cfg)
    ollama_stt = create_stt_provider(ollama_cfg, llm_provider=ollama_llm)
    assert isinstance(ollama_stt, WhisperCliSTTProvider)

    # Whereas explicit OpenAI cloud without local voice/whisper model can use openai-whisper
    monkeypatch.setattr(factory_mod, "discover_whisper_model", lambda *_a, **_kw: None)
    openai_cfg = OmadiveConfig(provider=ProviderConfig(provider="openai", stt_provider="auto"))
    openai_llm = create_llm_provider(openai_cfg)
    openai_stt = create_stt_provider(openai_cfg, llm_provider=openai_llm)
    assert isinstance(openai_stt, OpenAIWhisperSTTProvider)

    # 4. Active Omarchy text + voice models beat cloud keys for zero-config local default
    local_state = state_root / "omarchy" / "agent-local"
    local_state.mkdir(parents=True)
    (local_state / "status.json").write_text(
        json.dumps(
            {
                "models": {
                    "inkling-2-mini": {
                        "kind": "text",
                        "unit": "active",
                        "endpoint": "http://127.0.0.1:11434/v1",
                        "model": "inkling-2-mini",
                    },
                    "omarchy-voice": {
                        "kind": "voice",
                        "unit": "active",
                        "endpoint": "http://127.0.0.1:11435/v1",
                    },
                }
            }
        ),
        encoding="utf-8",
    )
    prov, _detail = resolve_auto_provider(cfg)
    assert prov == "omarchy"
    llm = create_llm_provider(cfg)
    assert isinstance(llm, OpenAICompatibleProvider)
    assert llm.name == "omarchy"
    assert llm.model == "inkling-2-mini"

    stt = create_stt_provider(cfg, llm_provider=llm)
    assert isinstance(stt, OmarchyVoiceSTTProvider)

    # Doctor reports both auto-resolved AI provider and omarchy-voice STT as OK
    checks = {c.name: c for c in run_doctor(cfg)}
    assert checks["ai_provider"].status == "ok"
    assert "auto -> omarchy" in checks["ai_provider"].detail
    assert checks["local_stt"].status == "ok"
    assert "omarchy-voice" in checks["local_stt"].detail


@pytest.mark.asyncio
async def test_daemon_supports_auto_provider_and_exposes_resolved_metadata(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _cfg_root, state_root = _isolate_env(tmp_path, monkeypatch)
    local_state = state_root / "omarchy" / "agent-local"
    local_state.mkdir(parents=True)
    (local_state / "status.json").write_text(
        json.dumps(
            {
                "models": {
                    "qwen3-local": {
                        "kind": "text",
                        "unit": "active",
                        "endpoint": "http://127.0.0.1:11434/v1",
                        "model": "qwen3-local",
                    },
                    "voice-local": {
                        "kind": "voice",
                        "unit": "active",
                        "endpoint": "http://127.0.0.1:11435/v1",
                    },
                }
            }
        ),
        encoding="utf-8",
    )

    cfg = OmadiveConfig(socket_path=tmp_path / "omadive.sock")
    daemon = OmadiveDaemon(cfg, osd_runner=lambda *_a: None)
    snap = await daemon.set_provider("auto")
    assert snap["provider"] == "auto"
    assert snap["resolved_provider"] == "omarchy"
    assert snap["model"] == "qwen3-local"
    assert snap["resolved_stt"] == "omarchy-voice"
    assert daemon.config.provider.model == "auto"


def test_setup_install_bindings_and_setup_omarchy_flags(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import omadive.cli as cli_mod

    cfg_root, _state_root = _isolate_env(tmp_path, monkeypatch)
    monkeypatch.setenv("OMADIVE_SOCKET", str(tmp_path / "omadive.sock"))
    monkeypatch.setenv("HYPRLAND_INSTANCE_SIGNATURE", "test-sig")

    # Pre-existing user bindings must be preserved intact
    bindings_file = cfg_root / "hypr" / "bindings.lua"
    bindings_file.parent.mkdir(parents=True)
    bindings_file.write_text('o.bind("SUPER + Return", "Terminal", "omarchy-launch-terminal")\n', encoding="utf-8")

    # Test idempotent bindings installer directly
    path1, changed1 = _install_hyprland_bindings("/usr/bin/omadive", config_root=cfg_root, reload_hyprland=False)
    assert path1 == bindings_file
    assert changed1 is True
    content = bindings_file.read_text(encoding="utf-8")
    assert 'o.bind("SUPER + Return"' in content
    assert 'o.bind_hold("F9"' in content
    assert "ALT + SPACE" not in content
    assert "/usr/bin/omadive ptt-start --autostart" in content

    # Running a second time is a no-op
    _path2, changed2 = _install_hyprland_bindings("/usr/bin/omadive", config_root=cfg_root, reload_hyprland=False)
    assert changed2 is False

    # Test `omadive setup --setup-omarchy --install-bindings --skip-plugin --no-interactive`
    ran_cmds: list[list[str]] = []
    monkeypatch.setattr(factory_mod, "_cli_omarchy_status", lambda: None)
    monkeypatch.setattr(factory_mod, "is_ollama_reachable", lambda *_a, **_kw: False)
    monkeypatch.setattr(om_mod, "_cli_status_json", lambda: None)

    orig_which = cli_mod.shutil.which

    def fake_which(name: str) -> str | None:
        if name in {"omarchy", "hyprctl", "omadive"}:
            return f"/usr/bin/{name}"
        return orig_which(name)

    def fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        ran_cmds.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="", stderr="")

    monkeypatch.setattr(cli_mod.shutil, "which", fake_which)
    monkeypatch.setattr(cli_mod.subprocess, "run", fake_run)

    rc = cli_main(["setup", "--setup-omarchy", "--install-bindings", "--skip-plugin", "--no-interactive"])
    assert rc == 0
    _ = capsys.readouterr()
    assert ["/usr/bin/omarchy", "models", "use", "best", "text"] in ran_cmds
    assert ["/usr/bin/omarchy", "models", "use", "best", "voice"] in ran_cmds
    assert ["/usr/bin/hyprctl", "reload"] in ran_cmds
