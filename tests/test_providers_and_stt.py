"""Tests for multi-provider LLM adapters (OpenAI/Ollama/OpenRouter/Anthropic/Omarchy) and local whisper-cli STT."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from omadive.config import OmadiveConfig, ProviderConfig
from omadive.providers import factory as factory_mod
from omadive.providers.anthropic import AnthropicProvider
from omadive.providers.base import Message, ToolCall, ToolResponse
from omadive.providers.factory import (
    create_llm_provider,
    create_stt_provider,
    discover_omarchy_model_endpoint,
)
from omadive.providers.openai_compat import OpenAICompatibleProvider
from omadive.providers.stt import (
    OpenAIWhisperSTTProvider,
    WhisperCliSTTProvider,
    clean_whisper_transcript,
    discover_whisper_model,
)
from omadive.tools import create_default_registry


@pytest.mark.asyncio
async def test_openai_compatible_provider_parses_tool_calls_and_sends_tool_results() -> None:
    captured_requests: list[tuple[str, dict[str, Any], dict[str, str]]] = []

    async def fake_post(
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        captured_requests.append((url, payload, headers or {}))
        if len(captured_requests) == 1:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {
                                    "id": "call_1",
                                    "type": "function",
                                    "function": {
                                        "name": "set_theme",
                                        "arguments": json.dumps({"name": "Nord"}),
                                    },
                                }
                            ],
                        }
                    }
                ]
            }
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "Switched theme to Nord.",
                    }
                }
            ]
        }

    provider = OpenAICompatibleProvider(
        name="ollama",
        base_url="http://127.0.0.1:11434/v1",
        model="qwen2.5:7b",
        api_key="ollama",
        require_api_key=False,
        http_post=fake_post,
    )
    registry = create_default_registry()

    turn1 = await provider.generate(
        system_prompt="Control Omarchy.",
        messages=[Message(role="user", text="Switch theme to Nord")],
        tools=registry.list_specs(),
    )
    assert len(turn1.tool_calls) == 1
    assert turn1.tool_calls[0].name == "set_theme"
    assert turn1.tool_calls[0].arguments == {"name": "Nord"}
    assert captured_requests[0][0] == "http://127.0.0.1:11434/v1/chat/completions"

    turn2 = await provider.generate(
        system_prompt="Control Omarchy.",
        messages=[
            Message(role="user", text="Switch theme to Nord"),
            Message(role="assistant", tool_calls=turn1.tool_calls),
            Message(
                role="tool",
                tool_responses=[ToolResponse(call_id="call_1", name="set_theme", payload={"ok": True, "theme": "Nord"})],
            ),
        ],
        tools=registry.list_specs(),
    )
    assert turn2.text == "Switched theme to Nord."
    assert any(m["role"] == "tool" and m["tool_call_id"] == "call_1" for m in captured_requests[1][1]["messages"])


@pytest.mark.asyncio
async def test_anthropic_provider_converts_tools_and_parses_tool_use() -> None:
    captured: dict[str, Any] = {}

    async def fake_post(
        url: str,
        payload: dict[str, Any],
        *,
        headers: dict[str, str] | None = None,
        timeout: float = 60.0,
    ) -> dict[str, Any]:
        captured["url"] = url
        captured["payload"] = payload
        captured["headers"] = headers or {}
        return {
            "content": [
                {"type": "text", "text": "Toggling nightlight."},
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "toggle_nightlight",
                    "input": {},
                },
            ]
        }

    provider = AnthropicProvider(api_key="sk-ant-test", model="claude-sonnet-4-5", http_post=fake_post)
    registry = create_default_registry()

    turn = await provider.generate(
        system_prompt="Control Omarchy.",
        messages=[Message(role="user", text="Toggle nightlight")],
        tools=registry.list_specs(),
    )
    assert captured["url"] == "https://api.anthropic.com/v1/messages"
    assert captured["headers"]["x-api-key"] == "sk-ant-test"
    assert captured["headers"]["anthropic-version"] == "2023-06-01"
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].id == "toolu_01"
    assert turn.tool_calls[0].name == "toggle_nightlight"
    assert "nightlight" in turn.text.lower()


@pytest.mark.asyncio
async def test_whisper_cli_stt_transcribes_and_cleans_noise(tmp_path: Path) -> None:
    model_file = tmp_path / "ggml-base.bin"
    model_file.write_bytes(b"fake-ggml-model")
    captured_cmds: list[list[str]] = []

    async def fake_runner(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        captured_cmds.append(cmd)
        # Verify the temp WAV file exists during execution
        wav_arg = Path(cmd[cmd.index("-f") + 1])
        assert wav_arg.is_file()
        assert wav_arg.read_bytes() == b"RIFFfakewav"
        return 0, "  [BLANK_AUDIO] Open a terminal on workspace 2 (music)  ", ""

    stt = WhisperCliSTTProvider(
        whisper_bin="whisper-cli",
        model_path=str(model_file),
        initial_prompt="Omarchy, Hyprland, Everforest, Nord",
        threads=4,
        runner=fake_runner,
    )
    transcript = await stt.transcribe(b"RIFFfakewav", language="en")
    assert transcript == "Open a terminal on workspace 2"
    assert "-nt" in captured_cmds[0] and "-np" in captured_cmds[0]
    assert "-l" in captured_cmds[0] and "en" in captured_cmds[0]
    assert "--prompt" in captured_cmds[0]

    assert clean_whisper_transcript("[BLANK_AUDIO] (silence) ♪") == ""


def test_discover_whisper_model_in_xdg_data_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    models_dir = tmp_path / "omadive" / "models"
    models_dir.mkdir(parents=True)
    base_model = models_dir / "ggml-base.bin"
    base_model.write_bytes(b"base")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path))
    monkeypatch.delenv("OMADIVE_WHISPER_MODEL", raising=False)

    assert discover_whisper_model() == base_model

    # Larger/more accurate turbo model is preferred over base when both are present
    turbo_model = models_dir / "ggml-large-v3-turbo-q5_0.bin"
    turbo_model.write_bytes(b"turbo")
    assert discover_whisper_model() == turbo_model


@pytest.mark.asyncio
async def test_openai_whisper_stt_multipart_upload() -> None:
    captured: dict[str, Any] = {}

    async def fake_multipart(url: str, *, fields: dict[str, str], files: dict[str, Any], headers: dict[str, str] | None = None, **_kwargs: Any) -> dict[str, Any]:
        captured["url"] = url
        captured["fields"] = fields
        captured["files"] = files
        captured["headers"] = headers or {}
        return {"text": "Switch to workspace 3"}

    stt = OpenAIWhisperSTTProvider(api_key="sk-test", http_post_multipart=fake_multipart)
    text = await stt.transcribe(b"RIFFwav", language="en")
    assert text == "Switch to workspace 3"
    assert captured["url"] == "https://api.openai.com/v1/audio/transcriptions"
    assert captured["fields"]["model"] == "whisper-1"
    assert "file" in captured["files"]


def test_factory_auto_stt_and_omarchy_model_discovery(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Ignore any Omarchy models installed on the machine running the tests
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path))
    # Auto STT for ollama selects local whisper-cli and honors config.language when whisper_language is unset
    ollama_cfg = OmadiveConfig(
        language="de",
        provider=ProviderConfig(provider="ollama", model="qwen2.5:7b", stt_provider="auto"),
    )
    llm = create_llm_provider(ollama_cfg)
    with monkeypatch.context() as m:
        m.setattr(factory_mod, "_cli_omarchy_status", lambda: None)
        stt = create_stt_provider(ollama_cfg, llm_provider=llm)
    assert llm.name == "ollama"
    assert isinstance(stt, WhisperCliSTTProvider)
    assert stt.default_language is None

    # Auto STT for gemini stays native (None)
    gemini_cfg = OmadiveConfig(provider=ProviderConfig(provider="gemini", stt_provider="auto"))
    assert create_stt_provider(gemini_cfg) is None

    # Mock `omarchy models status --json` discovery
    monkeypatch.setattr(factory_mod.shutil, "which", lambda name: "/usr/bin/omarchy" if name == "omarchy" else None)
    monkeypatch.setattr(
        factory_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "last": "qwen3-local",
                    "models": {
                        "qwen3-local": {
                            "running": True,
                            "host": "127.0.0.1",
                            "port": 8080,
                            "model": "qwen3-30b-a3b",
                        }
                    },
                }
            ),
        ),
    )
    discovered = discover_omarchy_model_endpoint("auto")
    assert discovered == ("http://127.0.0.1:8080/v1", "qwen3-30b-a3b")

    omarchy_cfg = OmadiveConfig(provider=ProviderConfig(provider="omarchy", model="auto"))
    omarchy_llm = create_llm_provider(omarchy_cfg)
    assert omarchy_llm.name == "omarchy"
    assert isinstance(omarchy_llm, OpenAICompatibleProvider)
    assert omarchy_llm.base_url == "http://127.0.0.1:8080/v1"
    assert omarchy_llm.model == "qwen3-30b-a3b"

    # Inactive or non-text models (e.g. stopped music model) must be ignored
    monkeypatch.setattr(
        factory_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(
            returncode=0,
            stdout=json.dumps(
                {
                    "models": {
                        "ace-step-music": {
                            "kind": "music",
                            "unit": "inactive",
                            "sub_state": "dead",
                            "endpoint": "http://127.0.0.1:11435/v1",
                        },
                        "stopped-text": {
                            "kind": "text",
                            "unit": "inactive",
                            "sub_state": "dead",
                            "endpoint": "http://127.0.0.1:11436/v1",
                        },
                    }
                }
            ),
        ),
    )
    assert discover_omarchy_model_endpoint("auto") is None


def test_omarchy_provider_reads_local_agent_key_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    key_file = tmp_path / "omarchy" / "agent-local" / "key"
    key_file.parent.mkdir(parents=True)
    key_file.write_text("local-omarchy-token\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    monkeypatch.delenv("OMARCHY_MODELS_API_KEY", raising=False)
    monkeypatch.delenv("OMADIVE_OMARCHY_API_KEY", raising=False)

    cfg = OmadiveConfig(provider=ProviderConfig(provider="omarchy", model="auto"))
    assert cfg.resolve_api_key() == "local-omarchy-token"


@pytest.mark.asyncio
async def test_openai_compat_surfaces_malformed_tool_args_and_http200_errors() -> None:
    # 1. Malformed JSON arguments must set parse_error instead of silently becoming {}
    async def fake_bad_args(_url: str, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        return {
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_bad",
                                "type": "function",
                                "function": {
                                    "name": "close_window",
                                    "arguments": '{"query": "firefox',
                                },
                            }
                        ],
                    }
                }
            ]
        }

    prov = OpenAICompatibleProvider(name="ollama", base_url="http://127.0.0.1:11434/v1", model="qwen2.5:7b", require_api_key=False, http_post=fake_bad_args)
    turn = await prov.generate(system_prompt="test", messages=[Message(role="user", text="close")], tools=[])
    assert len(turn.tool_calls) == 1
    assert turn.tool_calls[0].parse_error is not None

    # 2. HTTP 200 payload containing {"error": ...} must raise instead of returning NOOP
    async def fake_openrouter_200_err(_url: str, _payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        return {"error": {"message": "No endpoints found that support tool use"}}

    prov_err = OpenAICompatibleProvider(name="openrouter", base_url="https://openrouter.ai/api/v1", model="test", api_key="sk-or", http_post=fake_openrouter_200_err)
    with pytest.raises(RuntimeError, match="No endpoints found"):
        await prov_err.generate(system_prompt="test", messages=[Message(role="user", text="hi")], tools=[])


def test_config_provider_default_model_and_api_key_isolation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from omadive.config import load_config

    monkeypatch.chdir(tmp_path)
    toml_path = tmp_path / "config.toml"
    toml_path.write_text('[provider]\nprovider = "ollama"\n', encoding="utf-8")
    monkeypatch.delenv("OMADIVE_PROVIDER", raising=False)
    monkeypatch.delenv("OMADIVE_MODEL", raising=False)

    cfg = load_config(toml_path)
    assert cfg.provider.provider == "ollama"
    assert cfg.provider.model == "qwen2.5:7b"

    # api_key_env must NOT leak when resolving an override provider (e.g. openai-whisper STT)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-secret")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    anth_cfg = OmadiveConfig(
        provider=ProviderConfig(provider="anthropic", api_key_env="ANTHROPIC_API_KEY", stt_provider="openai-whisper")
    )
    assert anth_cfg.resolve_api_key() == "sk-ant-secret"
    assert anth_cfg.resolve_api_key(provider_override="openai") is None

    # Custom stt_base_url (e.g. Groq / LAN server) must NOT receive OPENAI_API_KEY
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai-secret")
    monkeypatch.setenv("GROQ_API_KEY", "gsk-groq-secret")
    groq_cfg = OmadiveConfig(
        provider=ProviderConfig(
            provider="ollama",
            stt_provider="openai-whisper",
            stt_base_url="https://api.groq.com/openai/v1",
        )
    )
    stt_no_key = create_stt_provider(groq_cfg)
    assert isinstance(stt_no_key, OpenAIWhisperSTTProvider)
    assert stt_no_key.api_key is None

    groq_cfg_with_env = OmadiveConfig(
        provider=ProviderConfig(
            provider="ollama",
            stt_provider="openai-whisper",
            stt_base_url="https://api.groq.com/openai/v1",
            stt_api_key_env="GROQ_API_KEY",
        )
    )
    stt_groq = create_stt_provider(groq_cfg_with_env)
    assert isinstance(stt_groq, OpenAIWhisperSTTProvider)
    assert stt_groq.api_key == "gsk-groq-secret"
