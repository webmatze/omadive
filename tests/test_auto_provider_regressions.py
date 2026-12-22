"""Regression tests for `provider = "auto"` safety/ordering, Push-to-Talk races, and the bindings installer."""

from __future__ import annotations

import asyncio
import http.client
import json
import subprocess
import threading
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import replace
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import omadive.cli as cli_mod
import omadive.daemon as daemon_mod
from omadive.agent import DesktopAgent
from omadive.config import OmadiveConfig, ProviderConfig
from omadive.daemon import OmadiveDaemon, send_daemon_command
from omadive.doctor import run_doctor
from omadive.providers import factory as factory_mod
from omadive.providers import http as http_mod
from omadive.providers import omarchy_models as om_mod
from omadive.providers import openai_compat as openai_compat_mod
from omadive.providers import stt as stt_mod
from omadive.providers.factory import create_llm_provider, create_stt_provider, resolve_auto_provider
from omadive.providers.openai_compat import OmarchyModelProvider
from omadive.providers.realtime import create_realtime_session
from omadive.providers.stt import OmarchyVoiceSTTProvider, WhisperCliSTTProvider
from omadive.tools import ToolRegistry

LOCAL_URL = "http://127.0.0.1:11436/v1"
REAL_CLI_STATUS = om_mod._cli_status_json


class Env:
    def __init__(self, root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.cfg = root / "cfg"
        self.agent_cfg = self.cfg / "omarchy" / "agent-local"
        self.agent_state = root / "state" / "omarchy" / "agent-local"
        (self.agent_cfg / "remotes").mkdir(parents=True)
        self.agent_state.mkdir(parents=True)
        (self.agent_cfg / "key").write_text("local-secret\n", encoding="utf-8")
        self.reachable: set[str] = set()
        self.started: list[str] = []
        monkeypatch.setattr(factory_mod, "is_ollama_reachable", lambda url, **_kw: url in self.reachable)

        def fake_ensure(ep: Any, **_kw: Any) -> Any:
            self.started.append(ep.recipe)
            return ep

        monkeypatch.setattr(factory_mod, "ensure_omarchy_model_running", fake_ensure)

    def models(self, **models: dict[str, Any]) -> None:
        (self.agent_state / "status.json").write_text(json.dumps({"models": models}), encoding="utf-8")

    def remote(self, host: str, *, key: str | None) -> None:
        dns = f"{host}.tail1.ts.net"
        (self.agent_cfg / "remotes" / f"{host}.json").write_text(json.dumps({"dns": dns}), encoding="utf-8")
        if key:
            (self.agent_cfg / "remotes" / f"{host}.key").write_text(key, encoding="utf-8")
        info = {"kind": "text", "paired": True, "unit": "active", "host": host, "endpoint": f"https://{dns}/v1"}
        (self.agent_state / "network.json").write_text(
            json.dumps({"models": {f"{host}/m": info}}), encoding="utf-8"
        )


@pytest.fixture
def env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Env:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "cfg"))
    monkeypatch.setenv("XDG_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    for name in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENROUTER_API_KEY",
        "OMARCHY_MODELS_API_KEY",
        "OMADIVE_OMARCHY_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(factory_mod, "_cli_omarchy_status", lambda: None)
    monkeypatch.setattr(om_mod, "_cli_status_json", lambda: None)
    return Env(tmp_path, monkeypatch)


def _auto(**kwargs: Any) -> OmadiveConfig:
    return OmadiveConfig(provider=ProviderConfig(provider="auto", **kwargs))


def _model(kind: str = "text", **extra: Any) -> dict[str, Any]:
    return {"kind": kind, "unit": "inactive", "endpoint": LOCAL_URL, **extra}


@pytest.mark.parametrize("key", [None, "remote-secret"])
def test_remote_gateway_never_receives_local_key(env: Env, key: str | None) -> None:
    env.remote("gw", key=key)
    llm: Any = create_llm_provider(_auto())
    assert llm.base_url == "https://gw.tail1.ts.net/v1"
    assert llm.api_key == key


def test_auto_never_sends_a_key_to_custom_base_url(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    nas = "http://nas:11434/v1"
    env.models(local=_model(unit="active"))
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")

    # Reachable: used, but without the Omarchy or OpenAI key
    env.reachable.add(nas)
    llm: Any = create_llm_provider(_auto(base_url=nas, model="qwen3:8b"))
    assert (llm.name, llm.base_url, llm.model, llm.api_key) == ("ollama", nas, "qwen3:8b", "ollama")

    # Unreachable: other backends keep their own endpoints
    env.reachable.clear()
    llm = create_llm_provider(_auto(base_url=nas))
    assert (llm.name, llm.base_url) == ("omarchy", LOCAL_URL)
    env.models()
    llm = create_llm_provider(_auto(base_url=nas))
    assert (llm.name, llm.base_url) == ("openai", "https://api.openai.com/v1")

    live: Any = create_realtime_session(_auto(base_url=nas))
    assert live.base_url == "https://api.openai.com/v1"


def test_stopped_local_model_is_last_resort_and_must_be_startable(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.models(local=_model())
    llm = create_llm_provider(_auto())
    assert llm.name == "omarchy"
    assert env.started == ["local"]

    env.reachable.add(factory_mod.DEFAULT_OLLAMA_URL)
    assert resolve_auto_provider(_auto())[0] == "ollama"
    monkeypatch.setenv("OPENAI_API_KEY", "sk-openai")
    assert resolve_auto_provider(_auto())[0] == "openai"

    # A running model still beats cloud keys
    env.models(local=_model(unit="active"))
    assert resolve_auto_provider(_auto())[0] == "omarchy"


@pytest.mark.parametrize("broken", [{"fits": False}, {"unit": "failed"}, {"error": "boom"}])
def test_unstartable_local_model_is_skipped(env: Env, broken: dict[str, Any]) -> None:
    env.models(bad=_model(**broken))
    with pytest.raises(RuntimeError, match="'bad' was skipped"):
        resolve_auto_provider(_auto())
    env.models(bad=_model(**broken), good=_model(fits=True))
    assert "good" in resolve_auto_provider(_auto())[1]


def test_start_timeout_is_a_readable_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_run(cmd: list[str], **kwargs: Any) -> None:
        raise subprocess.TimeoutExpired(cmd, kwargs["timeout"])

    monkeypatch.setattr(om_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(om_mod.subprocess, "run", fake_run)
    ep = om_mod.OmarchyModelEndpoint("m", "text", LOCAL_URL, "m", running=False)
    with pytest.raises(RuntimeError, match="did not start within 5s"):
        om_mod.ensure_omarchy_model_running(ep, timeout=5)


def test_auto_stt_prefers_ready_whisper_over_stopped_voice(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = OmadiveConfig(provider=ProviderConfig(provider="ollama"))
    monkeypatch.setattr(factory_mod.shutil, "which", lambda name: f"/usr/bin/{name}")
    monkeypatch.setattr(factory_mod, "discover_whisper_model", lambda *_a: Path("/m.bin"))

    env.models(voice=_model("voice"))
    assert isinstance(create_stt_provider(cfg), WhisperCliSTTProvider)
    env.models(voice=_model("voice", unit="active"))
    assert isinstance(create_stt_provider(cfg), OmarchyVoiceSTTProvider)

    # Without a whisper model, a stopped voice model is used only if it can start
    monkeypatch.setattr(factory_mod, "discover_whisper_model", lambda *_a: None)
    env.models(voice=_model("voice"))
    assert isinstance(create_stt_provider(cfg), OmarchyVoiceSTTProvider)
    env.models(voice=_model("voice", fits=False))
    assert isinstance(create_stt_provider(cfg), WhisperCliSTTProvider)


def test_api_key_env_without_provider_still_means_gemini(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MY_KEY", "custom")
    cfg = _auto(api_key_env="MY_KEY")
    assert resolve_auto_provider(cfg)[0] == "gemini"
    assert cfg.resolve_api_key(provider_override="gemini") == "custom"
    assert cfg.resolve_api_key(provider_override="openai") is None


def test_pinned_model_is_only_sent_to_its_own_vendor(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "ak")
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    llm: Any = create_llm_provider(_auto(model="claude-opus-4"))
    assert (llm.name, llm.model) == ("anthropic", "claude-opus-4")

    # No key for the pinned vendor: use another one with its default model, and have doctor say so
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    cfg = _auto(model="claude-opus-4")
    llm = create_llm_provider(cfg)
    assert (llm.name, llm.model) == ("openai", "gpt-4.1-mini")
    check = next(c for c in run_doctor(cfg) if c.name == "ai_provider")
    assert check.status == "warn"
    assert "claude-opus-4" in check.detail


def test_unrecognised_pin_is_not_sent_to_a_cloud_vendor(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "gk")
    cfg = _auto(model="llama3.2")
    res = factory_mod.resolve_auto(cfg)
    assert (res.provider, res.ignored_model) == ("gemini", "llama3.2")
    assert res.model == factory_mod.DEFAULT_PROVIDER_MODELS["gemini"]
    check = next(c for c in run_doctor(cfg) if c.name == "ai_provider")
    assert check.status == "warn"

    # Naming an installed, startable Omarchy model selects it even though a cloud key exists
    env.models(local=_model(fits=True), other=_model())
    assert factory_mod.resolve_auto(_auto(model="local")).provider == "omarchy"
    assert factory_mod.resolve_auto(_auto()).provider == "gemini"


class SlowRecorder:
    """Recorder whose microphone takes a while to open."""

    instances: list[SlowRecorder] = []

    def __init__(self, _cfg: Any) -> None:
        self.is_recording = False
        self.gate = asyncio.Event()
        SlowRecorder.instances.append(self)

    async def start(self) -> None:
        await self.gate.wait()
        self.is_recording = True

    async def stop(self) -> Any:
        from omadive.audio.capture import PushToTalkClip

        self.is_recording = False
        return PushToTalkClip(wav_bytes=b"", duration_ms=0, peak_rms=0.0, discard_reason="too_short")

    async def cancel(self) -> None:
        self.is_recording = False


@pytest.fixture
def ptt_daemon(tmp_path: Path) -> OmadiveDaemon:
    SlowRecorder.instances = []
    daemon = OmadiveDaemon(
        OmadiveConfig(socket_path=tmp_path / "o.sock"),
        ptt_recorder_factory=SlowRecorder,
        osd_runner=lambda *_a: None,
    )
    daemon._preload_agent = lambda: None  # type: ignore[assignment,method-assign,return-value]
    daemon.active = True
    return daemon


@pytest.mark.asyncio
async def test_concurrent_ptt_starts_open_one_recorder(ptt_daemon: OmadiveDaemon) -> None:
    first = asyncio.create_task(ptt_daemon.ptt_start())
    second = asyncio.create_task(ptt_daemon.ptt_start())
    await asyncio.sleep(0)
    await asyncio.sleep(0)
    assert len(SlowRecorder.instances) == 1
    SlowRecorder.instances[0].gate.set()
    await asyncio.gather(first, second)
    assert ptt_daemon.state == "recording"


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["ptt_stop", "abort_current_action"])
async def test_release_while_microphone_opens_closes_it(ptt_daemon: OmadiveDaemon, action: str) -> None:
    pending = asyncio.create_task(ptt_daemon.ptt_start())
    await asyncio.sleep(0)
    await getattr(ptt_daemon, action)()
    recorder = SlowRecorder.instances[0]
    recorder.gate.set()
    result = await pending
    assert result["recording"] is False
    assert recorder.is_recording is False
    assert ptt_daemon._ptt_recorder is None
    assert ptt_daemon.state != "recording"


@pytest.mark.asyncio
async def test_ptt_autostart_only_arms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []

    async def fake_send(_sock: Path, payload: dict[str, Any], **_kw: Any) -> dict[str, Any]:
        sent.append(payload["cmd"])
        if len(sent) == 1:
            raise FileNotFoundError
        return {"ok": True}

    monkeypatch.setattr(cli_mod, "send_daemon_command", fake_send)
    monkeypatch.setattr(cli_mod, "_spawn_background_daemon", lambda _cfg: None)
    cfg = OmadiveConfig(socket_path=tmp_path / "o.sock")
    assert await cli_mod._cmd_socket_action(cfg, "ptt_start", autostart=True) == 0
    assert sent == ["ptt_start", "start"]


def test_bindings_installer_skips_conflicts_and_avoids_system_menu(
    env: Env,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("HYPRLAND_INSTANCE_SIGNATURE", raising=False)
    monkeypatch.setattr(cli_mod, "_cmd_doctor", lambda *_a, **_kw: 0)
    hypr = env.cfg / "hypr"
    hypr.mkdir()
    old = hypr / "hyprland.lua"
    old.write_text('-- hl.bind("F9", x)\nhl.bind("F9", hl.dsp.exec_cmd("omadive ptt-start"))\n', encoding="utf-8")
    args = ["setup", "--install-bindings", "--skip-plugin", "--no-interactive"]

    assert cli_mod.main(args) == 0
    err = capsys.readouterr().err
    assert "hyprland.lua:2:" in err
    assert "hyprland.lua:1:" not in err
    assert not (hypr / "bindings.lua").exists()

    old.unlink()
    assert cli_mod.main(args) == 0
    content = (hypr / "bindings.lua").read_text(encoding="utf-8")
    assert 'o.bind("SUPER + F9", "Omadive abort"' in content
    assert "escape" not in content.lower()
    # Omadive's own block is not a conflict on rerun
    assert cli_mod._find_binding_conflicts(env.cfg) == []

    # An older block is refreshed in place even when a conflict exists
    (hypr / "bindings.lua").write_text(content.replace("SUPER + F9", "SUPER + Escape"), encoding="utf-8")
    old.write_text('hl.bind("F9", hl.dsp.exec_cmd("omadive ptt-start"))\n', encoding="utf-8")
    assert cli_mod.main(args) == 0
    assert (hypr / "bindings.lua").read_text(encoding="utf-8") == content


class LoadGate:
    """Stands in for provider creation that blocks on a loading model, like `omarchy models start`."""

    def __init__(self, daemon: OmadiveDaemon) -> None:
        self.release = threading.Event()
        self.calls: list[str] = []
        self.error: Exception | None = None
        daemon._create_providers = self  # type: ignore[assignment,method-assign]

    def __call__(self, config: OmadiveConfig) -> tuple[Any, None]:
        self.calls.append(config.provider.provider)
        if config.provider.provider != "gemini":  # cloud providers are created instantly
            assert self.release.wait(10)
        if self.error is not None:
            raise self.error
        return SimpleNamespace(name=config.provider.provider, model="m", supports_native_audio=False), None


@pytest.fixture
def loading(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[OmadiveDaemon, LoadGate]]:
    monkeypatch.setattr(daemon_mod, "LOADING_NOTICE_SECONDS", 0.02)
    monkeypatch.setattr(daemon_mod, "START_REPLY_SECONDS", 0.1)
    SlowRecorder.instances = []
    daemon = OmadiveDaemon(
        OmadiveConfig(socket_path=tmp_path / "o.sock", provider=ProviderConfig(provider="omarchy")),
        ptt_recorder_factory=SlowRecorder,
        osd_runner=lambda *_a: None,
    )
    gate = LoadGate(daemon)
    yield daemon, gate
    gate.release.set()


async def _until(condition: Callable[[], bool]) -> None:
    async with asyncio.timeout(3):
        while not condition():
            await asyncio.sleep(0.01)


@pytest.mark.asyncio
async def test_daemon_answers_while_model_loads_then_arms(loading: tuple[OmadiveDaemon, LoadGate]) -> None:
    daemon, gate = loading
    sock = daemon.config.socket_path
    await daemon.start()
    try:
        started = await send_daemon_command(sock, {"cmd": "start"}, timeout=2)
        assert started["status"]["state"] == "thinking"
        assert started["status"]["detail"] == "Loading AI model..."
        status = await send_daemon_command(sock, {"cmd": "status"}, timeout=2)
        assert status["status"]["active"] is False
        await send_daemon_command(sock, {"cmd": "start"}, timeout=2)
        gate.release.set()
        await _until(lambda: daemon.active)
        assert daemon.state == "armed"
        assert gate.calls == ["omarchy"]
    finally:
        await daemon.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["toggle", "stop_listening", "abort_current_action"])
async def test_loading_can_be_cancelled_and_reused(loading: tuple[OmadiveDaemon, LoadGate], action: str) -> None:
    daemon, gate = loading
    await daemon.start_listening()
    await getattr(daemon, action)()
    assert (daemon.active, daemon.state) == (False, "off")

    gate.release.set()
    await _until(lambda: daemon._agent is not None)
    assert (daemon.active, daemon.state) == (False, "off")
    await daemon.start_listening()
    assert daemon.state == "armed"
    assert gate.calls == ["omarchy"]  # the finished load is reused


@pytest.mark.asyncio
async def test_failed_load_is_reported_and_retried(loading: tuple[OmadiveDaemon, LoadGate]) -> None:
    daemon, gate = loading
    gate.error = RuntimeError("no memory")
    await daemon.start_listening()
    gate.release.set()
    await _until(lambda: daemon.state == "error")
    assert daemon.last_error == "no memory"
    gate.error = None
    await daemon.start_listening()
    assert daemon.state == "armed"


@pytest.mark.asyncio
async def test_provider_switch_wins_over_slow_loads(loading: tuple[OmadiveDaemon, LoadGate]) -> None:
    daemon, gate = loading
    await daemon.start_listening()
    slow = asyncio.create_task(daemon.set_provider("ollama"))
    await _until(lambda: "ollama" in gate.calls)
    assert daemon.config.provider.provider == "omarchy"  # old settings stay until the switch succeeds

    snap = await asyncio.wait_for(daemon.set_provider("gemini"), timeout=2)
    assert snap["resolved_provider"] == "gemini"
    with pytest.raises(RuntimeError, match="cancelled"):
        await slow
    await _until(lambda: daemon.active)
    gate.release.set()
    await asyncio.sleep(0.1)
    assert daemon._agent is not None
    assert daemon._agent.llm.name == "gemini"
    assert daemon.config.provider.provider == "gemini"


@pytest.mark.asyncio
async def test_text_command_during_load_blocks_others_and_aborts(loading: tuple[OmadiveDaemon, LoadGate]) -> None:
    daemon, _gate = loading
    first = asyncio.create_task(daemon.run_text_command("hi"))
    await _until(lambda: daemon.state == "thinking")
    second = await daemon.run_text_command("again")
    assert "already in progress" in second["error"]
    await daemon.abort_current_action()
    assert (await first)["error"] == "Cancelled"


@pytest.mark.asyncio
async def test_slow_switch_replies_early_and_does_not_block_close(loading: tuple[OmadiveDaemon, LoadGate]) -> None:
    daemon, gate = loading
    await daemon.start()
    sock = daemon.config.socket_path
    # The reply comes before the load ends, so the bar menu stays usable
    reply = await send_daemon_command(sock, {"cmd": "set_provider", "provider": "ollama"}, timeout=2)
    assert reply["loading"] is True
    assert reply["status"]["detail"] == "Loading ollama model..."
    assert gate.calls == ["ollama"]
    await daemon.start_listening()
    await asyncio.wait_for(daemon.close(), timeout=2)


@pytest.mark.asyncio
async def test_timed_out_command_never_spawns_second_daemon(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_send(*_a: Any, **_kw: Any) -> dict[str, Any]:
        raise TimeoutError

    spawned: list[int] = []
    monkeypatch.setattr(cli_mod, "send_daemon_command", fake_send)
    monkeypatch.setattr(cli_mod, "_spawn_background_daemon", lambda _cfg: spawned.append(1))
    cfg = OmadiveConfig(socket_path=tmp_path / "o.sock")
    assert await cli_mod._cmd_socket_action(cfg, "toggle", autostart=True) == 1
    assert spawned == []


@pytest.mark.asyncio
async def test_command_expires_instead_of_running_after_a_long_load(
    loading: tuple[OmadiveDaemon, LoadGate],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    daemon, gate = loading
    monkeypatch.setattr(daemon_mod, "COMMAND_LOAD_WAIT_SECONDS", 0.05)
    ran: list[str] = []

    async def fake_run_text(_self: Any, text: str, **_kw: Any) -> Any:
        ran.append(text)

    monkeypatch.setattr(daemon_mod.DesktopAgent, "run_text", fake_run_text)
    result = await daemon.run_text_command("close window")
    assert "still loading" in result["error"]
    gate.release.set()
    await _until(lambda: daemon._agent is not None)
    await asyncio.sleep(0.05)
    assert ran == []


@pytest.mark.asyncio
async def test_voice_model_start_is_shared_and_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stt_mod, "COMMAND_LOAD_WAIT_SECONDS", 0.05)
    release = threading.Event()
    starts: list[str] = []

    def slow_start(ep: Any) -> Any:
        starts.append(ep.recipe)
        assert release.wait(10)
        return replace(ep, running=True)

    async def fake_post(*_a: Any, **_kw: Any) -> dict[str, Any]:
        return {"text": "hello"}

    stt = OmarchyVoiceSTTProvider(
        endpoint=om_mod.OmarchyModelEndpoint("v", "voice", LOCAL_URL, "v", running=False),
        http_post_bytes=fake_post,
        ensure_running_fn=slow_start,
    )
    for _ in range(2):
        with pytest.raises(RuntimeError, match="still loading"):
            await stt.transcribe(b"\x01\x00")
    release.set()
    assert await stt.transcribe(b"\x01\x00") == "hello"
    assert starts == ["v"]


# --- Chosen model wins, recovery after a model stopped, audit log -----------------------------------------------------


def test_chosen_omarchy_model_wins_over_running_ones(env: Env) -> None:
    env.models(running=_model(unit="active"), chosen=_model(unit="inactive"))
    env.remote("box", key="k")
    for provider in ("auto", "omarchy"):
        env.started.clear()
        cfg = OmadiveConfig(provider=ProviderConfig(provider=provider, model="chosen"))  # type: ignore[arg-type]
        assert create_llm_provider(cfg).model == "chosen"  # type: ignore[attr-defined]
        assert env.started == ["chosen"]
        cfg.provider.model = "box/m"
        assert create_llm_provider(cfg).model == "box/m"  # type: ignore[attr-defined]
        cfg.provider.model = "auto"
        assert create_llm_provider(cfg).model == "running"  # type: ignore[attr-defined]


def test_unavailable_choice_is_reported(env: Env) -> None:
    env.models(running=_model(unit="active"), chosen=_model(unit="inactive", fits=False))
    res = factory_mod.resolve_auto(_auto(model="chosen"))
    assert (res.model, res.ignored_model) == ("running", "chosen")
    assert "ignoring model 'chosen'" in res.detail
    cfg = OmadiveConfig(provider=ProviderConfig(provider="omarchy", model="missing"))
    check = next(c for c in run_doctor(cfg) if c.name == "ai_provider")
    assert check.status == "warn" and "missing" in check.hint
    cfg_auto = OmadiveConfig(provider=ProviderConfig(provider="omarchy", model="AUTO"))
    assert next(c for c in run_doctor(cfg_auto) if c.name == "ai_provider").status == "ok"


@pytest.mark.parametrize("kind", ["text", "voice"])
def test_start_never_returns_another_model(env: Env, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    env.models(running=_model(kind, unit="active"), chosen=_model(kind, unit="inactive"))
    if kind == "text":
        env.remote("box", key="k")
        network = env.agent_state / "network.json"
        data = json.loads(network.read_text(encoding="utf-8"))
        data["models"]["box/m"]["model"] = "chosen"
        network.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setattr(om_mod.shutil, "which", lambda name: f"/bin/{name}")
    monkeypatch.setattr(om_mod.subprocess, "run", lambda *a, **_kw: subprocess.CompletedProcess(a, 0, "", ""))
    ep = om_mod.OmarchyModelEndpoint("chosen", kind, LOCAL_URL, "chosen", running=False)
    with pytest.raises(RuntimeError, match="did not become active"):
        om_mod.ensure_omarchy_model_running(ep)


def test_recovery_never_moves_to_another_machine(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    env.remote("box", key="k")
    network = env.agent_state / "network.json"
    data = json.loads(network.read_text(encoding="utf-8"))
    data["models"]["box/m"]["model"] = "m"  # same model_id as the local model
    network.write_text(json.dumps(data), encoding="utf-8")

    # Removed locally: must never fall back to the paired Tailnet machine
    env.models()
    with pytest.raises(RuntimeError, match="no longer available"):
        om_mod.recover_omarchy_endpoint(om_mod.OmarchyModelEndpoint("m", "text", LOCAL_URL, "m"))

    # Stopped locally: must restart the local model rather than failing or moving to the remote one
    env.models(m=_model(unit="inactive"))
    restarted: list[tuple[str, bool]] = []

    def fake_ensure(ep: om_mod.OmarchyModelEndpoint, **_kw: Any) -> om_mod.OmarchyModelEndpoint:
        restarted.append((ep.recipe, ep.remote))
        return replace(ep, running=True)

    monkeypatch.setattr(om_mod, "ensure_omarchy_model_running", fake_ensure)
    recovered = om_mod.recover_omarchy_endpoint(om_mod.OmarchyModelEndpoint("m", "text", LOCAL_URL, "m"))
    assert (recovered.recipe, recovered.remote, recovered.running) == ("m", False, True)
    assert restarted == [("m", False)]


class ModelServer:
    """Real HTTP server standing in for an Omarchy model; `omarchy models start` brings it up on a new port."""

    def __init__(self, env: Env, monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
        self.env, self.kind = env, kind
        self.starts: list[list[str]] = []
        self.auth: list[str | None] = []
        self.httpd: ThreadingHTTPServer | None = None
        monkeypatch.setattr(om_mod.shutil, "which", lambda name: f"/bin/{name}" if name == "omarchy" else None)
        monkeypatch.setattr(om_mod.subprocess, "run", self._omarchy)
        monkeypatch.setattr(om_mod, "_cli_status_json", REAL_CLI_STATUS)
        self.up()

    def _status(self) -> dict[str, Any]:
        unit = "active" if self.httpd else "inactive"
        return {"models": {"m": {"kind": self.kind, "unit": unit, "endpoint": self.url}}}

    def _omarchy(self, cmd: list[str], **_kw: Any) -> Any:
        if cmd[2] == "start":
            self.starts.append(cmd[3:])
            self.up()
        return subprocess.CompletedProcess(cmd, 0, json.dumps(self._status()), "")

    def up(self) -> None:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                outer.auth.append(self.headers["Authorization"])
                body = json.dumps({"text": "hi", "choices": [{"message": {"content": "hi"}}]}).encode()
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_a: Any) -> None: ...

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}/v1"
        threading.Thread(target=self.httpd.serve_forever, args=(0.01,), daemon=True).start()
        self.env.models(**self._status()["models"])

    def down(self) -> None:
        """Stop serving but leave status.json claiming it runs, like right after a crash."""
        if self.httpd is None:
            return
        self.httpd.shutdown()
        self.httpd.server_close()
        self.httpd = None


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "voice"])
async def test_stopped_model_is_restarted_without_daemon_restart(
    env: Env, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    server = ModelServer(env, monkeypatch, kind)
    if kind == "text":
        llm = create_llm_provider(_auto())

        async def ask() -> str:
            return (await llm.generate(system_prompt="", messages=[], tools=[])).text
    else:
        stt = create_stt_provider(OmadiveConfig(provider=ProviderConfig(stt_provider="omarchy-voice")))
        assert stt is not None

        async def ask() -> str:
            return await stt.transcribe(b"\x01\x00")

    try:
        assert await ask() == "hi"
        for _ in range(2):
            server.down()
            assert await ask() == "hi"
        assert await ask() == "hi"
        assert server.starts == [["m"], ["m"]]
        assert set(server.auth) == {"Bearer local-secret"}
    finally:
        server.down()


@pytest.mark.asyncio
async def test_failed_recovery_is_retried_and_never_changes_model(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    server = ModelServer(env, monkeypatch, "text")
    llm = create_llm_provider(_auto())
    server.down()
    other = {"models": {"other": _model(unit="active")}}
    monkeypatch.setattr(om_mod, "_cli_status_json", lambda: other)
    for _ in range(2):
        with pytest.raises(RuntimeError, match="no longer available"):
            await llm.generate(system_prompt="", messages=[], tools=[])
    monkeypatch.setattr(om_mod, "_cli_status_json", REAL_CLI_STATUS)
    try:
        assert (await llm.generate(system_prompt="", messages=[], tools=[])).text == "hi"
    finally:
        server.down()


@pytest.mark.asyncio
async def test_audit_log_names_the_backend_that_ran(env: Env, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    server = ModelServer(env, monkeypatch, "text")
    cfg = _auto()
    cfg.safety.audit_log_path = tmp_path / "audit.jsonl"
    agent = DesktopAgent(config=cfg, registry=ToolRegistry(), llm_provider=create_llm_provider(cfg))
    try:
        await agent.run_text("tell me something nice")
    finally:
        server.down()
    entry = json.loads(cfg.safety.audit_log_path.read_text(encoding="utf-8").splitlines()[-1])
    assert (entry["provider"], entry["model"]) == ("omarchy", "m")


@pytest.mark.asyncio
async def test_switch_to_omarchy_does_not_pin_the_found_model(env: Env) -> None:
    env.models(first=_model(unit="active"))
    daemon = OmadiveDaemon(_auto(), osd_runner=lambda *_a: None)
    assert (await daemon.set_provider("omarchy"))["model"] == "first"
    env.models(first=_model(unit="inactive"), second=_model(unit="active"))
    assert (await daemon.set_provider("omarchy"))["model"] == "second"


@pytest.mark.asyncio
@pytest.mark.parametrize("kind", ["text", "voice"])
async def test_slow_background_recovery_is_not_repeated_after_timeout(
    monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    release = threading.Event()
    recovered_calls: list[str] = []
    old_ep = om_mod.OmarchyModelEndpoint("m", kind, LOCAL_URL, "m", running=True)
    new_ep = om_mod.OmarchyModelEndpoint("m", kind, "http://127.0.0.1:11437/v1", "m", running=True)

    def slow_recover(ep: om_mod.OmarchyModelEndpoint) -> om_mod.OmarchyModelEndpoint:
        recovered_calls.append(ep.endpoint)
        assert release.wait(timeout=5.0)
        return new_ep

    if kind == "text":
        monkeypatch.setattr(openai_compat_mod, "COMMAND_LOAD_WAIT_SECONDS", 0.05)

        async def fake_post(url: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
            if url.startswith(LOCAL_URL):
                raise http_mod.ProviderConnectionError("down")
            return {"choices": [{"message": {"content": "ok"}}]}

        llm = OmarchyModelProvider(endpoint=old_ep, recover_fn=slow_recover, http_post=fake_post)

        async def ask() -> str:
            return (await llm.generate(system_prompt="", messages=[], tools=[])).text

        task_attr = "_recover_task"
        holder: Any = llm
    else:
        monkeypatch.setattr(stt_mod, "COMMAND_LOAD_WAIT_SECONDS", 0.05)

        async def fake_post_bytes(url: str, *_a: Any, **_kw: Any) -> dict[str, Any]:
            if url.startswith(LOCAL_URL):
                raise http_mod.ProviderConnectionError("down")
            return {"text": "ok"}

        stt = OmarchyVoiceSTTProvider(endpoint=old_ep, recover_fn=slow_recover, http_post_bytes=fake_post_bytes)

        async def ask() -> str:
            return await stt.transcribe(b"\x01\x00")

        task_attr = "_resolve_task"
        holder = stt

    with pytest.raises(RuntimeError, match="still loading"):
        await ask()
    # Let the background recovery finish while no caller is awaiting it
    release.set()
    await getattr(holder, task_attr)
    assert await ask() == "ok"
    assert recovered_calls == [LOCAL_URL]


def test_incomplete_read_is_treated_as_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BrokenResp:
        def __enter__(self) -> _BrokenResp:
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def read(self) -> bytes:
            raise http.client.IncompleteRead(b'{"choi')

    monkeypatch.setattr(urllib.request, "urlopen", lambda *_a, **_kw: _BrokenResp())
    with pytest.raises(http_mod.ProviderConnectionError):
        http_mod._sync_request("http://127.0.0.1:11436/v1/chat/completions")


def test_resolve_auto_caches_cli_status_probe(env: Env, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def fake_cli() -> dict[str, Any] | None:
        nonlocal calls
        calls += 1
        return None

    monkeypatch.setattr(factory_mod, "_cli_omarchy_status", fake_cli)
    with pytest.raises(RuntimeError, match="No AI provider"):
        factory_mod.resolve_auto(_auto(model="missing-model"))
    assert calls == 1
