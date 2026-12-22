"""System and environment diagnostics (`omadive doctor`) for Omarchy / Hyprland / Wayland."""

from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

from omadive.config import OmadiveConfig
from omadive.motor import resolve_motor_endpoint
from omadive.providers.factory import (
    discover_auto_voice_model,
    discover_omarchy_model_endpoint,
    resolve_auto,
)
from omadive.providers.omarchy_models import discover_omarchy_text_model, discover_omarchy_voice_model
from omadive.providers.stt import discover_sherpa_model, discover_whisper_model
from omadive.wayland_pointer import probe_screencopy_support, probe_virtual_pointer_support


@dataclass(slots=True)
class DiagnosticCheck:
    """Single health check result emitted by `omadive doctor`."""

    name: str
    status: Literal["ok", "warn", "fail"]
    detail: str
    hint: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _detect_model_mismatch(provider: str, model: str) -> str | None:
    """Flag obvious provider/model mismatches (e.g. legacy OMADIVE_MODEL=gemini-* with provider=ollama)."""
    p = provider.lower()
    m = model.strip().lower()
    if not m or m == "auto":
        return None
    if p in {"ollama", "openai", "anthropic"} and m.startswith("gemini-"):
        return f"Model '{model}' looks like a Gemini model, but provider is '{provider}'."
    if p == "gemini" and m.startswith(("gpt-", "o1-", "o3-", "o4-", "claude-")):
        return f"Model '{model}' does not match provider 'gemini'."
    if p == "anthropic" and m.startswith(("gpt-", "o1-", "o3-", "o4-", "gemini-")):
        return f"Model '{model}' does not match provider 'anthropic'."
    if p == "openai" and m.startswith(("claude-", "gemini-")):
        return f"Model '{model}' does not match provider 'openai'."
    return None


def _run_quick(cmd: list[str], *, timeout: float = 3.0) -> tuple[int, str, str]:
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except FileNotFoundError:
        return 127, "", f"Not found: {cmd[0]}"
    except subprocess.TimeoutExpired:
        return 124, "", f"Timed out: {' '.join(cmd)}"


def run_doctor(config: OmadiveConfig) -> list[DiagnosticCheck]:
    """Run non-destructive environment checks for Omadive on Omarchy / Hyprland."""
    checks: list[DiagnosticCheck] = []

    # 1. Hyprland session & IPC
    hyprctl = shutil.which("hyprctl")
    hypr_sig = os.environ.get("HYPRLAND_INSTANCE_SIGNATURE")
    if not hyprctl:
        checks.append(
            DiagnosticCheck(
                name="hyprland",
                status="fail",
                detail="hyprctl not found on PATH",
                hint="Omadive requires Hyprland (included in Omarchy Linux).",
            )
        )
    elif not hypr_sig:
        checks.append(
            DiagnosticCheck(
                name="hyprland",
                status="warn",
                detail=f"hyprctl found ({hyprctl}), but HYPRLAND_INSTANCE_SIGNATURE is not set in this shell",
                hint="Run inside your active Hyprland desktop session.",
            )
        )
    else:
        rc, out, err = _run_quick([hyprctl, "-j", "activeworkspace"])
        if rc == 0 and out:
            checks.append(DiagnosticCheck(name="hyprland", status="ok", detail="Hyprland IPC responsive"))
        else:
            checks.append(
                DiagnosticCheck(
                    name="hyprland",
                    status="warn",
                    detail=f"hyprctl IPC returned exit {rc}: {err or out}",
                    hint="Verify Hyprland session socket access.",
                )
            )

    # 2. PipeWire / Audio capture
    backend_bin = config.audio.backend
    cap_path = shutil.which(backend_bin)
    if cap_path:
        audio_detail = f"{backend_bin} available ({cap_path})"
        if pactl := shutil.which("pactl"):
            rc, out, _ = _run_quick([pactl, "list", "short", "sources"])
            if rc == 0 and out:
                src_count = len([ln for ln in out.splitlines() if ln.strip()])
                audio_detail += f", {src_count} source(s) detected"
        checks.append(DiagnosticCheck(name="audio_capture", status="ok", detail=audio_detail))
    else:
        checks.append(
            DiagnosticCheck(
                name="audio_capture",
                status="fail",
                detail=f"Configured audio backend '{backend_bin}' not found",
                hint="Install pipewire/pipewire-pulse or switch audio.backend in config.toml.",
            )
        )

    # Resolve effective LLM provider once so STT and provider checks stay aligned
    configured_prov = config.provider.provider.lower()
    auto_resolved_prov: str | None = None
    auto_resolved_detail: str = ""
    auto_resolve_error: str = ""
    auto_ignored_model: str | None = None
    if configured_prov == "auto":
        try:
            auto_res = resolve_auto(config)
            auto_resolved_prov, auto_resolved_detail = auto_res.provider, auto_res.detail
            auto_ignored_model = auto_res.ignored_model
        except Exception as exc:
            auto_resolve_error = str(exc)
    effective_prov = auto_resolved_prov or configured_prov

    # 3. Local offline STT (Omarchy voice server, whisper-cli, or optional sherpa-onnx / faster-whisper)
    stt_pref = config.provider.stt_provider.lower()
    if stt_pref == "omarchy-voice":
        voice_ep = discover_omarchy_voice_model(include_stopped=True)
        if voice_ep:
            where = f"tailnet:{voice_ep.host}" if voice_ep.remote else ("active" if voice_ep.running else "auto-start")
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail=f"omarchy-voice ready ({voice_ep.recipe}, {where} @ {voice_ep.endpoint})",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="fail",
                    detail="stt_provider='omarchy-voice' configured, but no Omarchy voice model is set up",
                    hint="Run `omarchy voice setup` (or `omadive setup --setup-omarchy`).",
                )
            )
    elif stt_pref in {"sherpa-onnx", "sensevoice"}:
        has_sherpa = importlib.util.find_spec("sherpa_onnx") is not None
        sherpa_model = discover_sherpa_model(config.provider.sherpa_model_dir)
        if has_sherpa and sherpa_model:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail=f"sherpa-onnx ready with model {sherpa_model[0]}",
                )
            )
        elif not has_sherpa:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="fail",
                    detail="stt_provider='sherpa-onnx' configured, but package 'sherpa_onnx' is not installed",
                    hint="Install with `uv pip install sherpa-onnx` (or switch to `whisper-cli`).",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="fail",
                    detail="sherpa-onnx installed, but no SenseVoice model.onnx + tokens.txt found",
                    hint="Place SenseVoice model files under ~/.local/share/omadive/models/ or set OMADIVE_SHERPA_MODEL.",
                )
            )
    elif stt_pref == "faster-whisper":
        has_fw = importlib.util.find_spec("faster_whisper") is not None
        if has_fw:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail=f"faster-whisper ready (model={config.provider.faster_whisper_model}, compute={config.provider.faster_whisper_compute_type})",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="fail",
                    detail="stt_provider='faster-whisper' configured, but package 'faster_whisper' is not installed",
                    hint="Install with `uv pip install faster-whisper` (or switch to `whisper-cli`).",
                )
            )
    else:
        whisper_path = shutil.which(config.provider.whisper_bin)
        whisper_model = discover_whisper_model(config.provider.whisper_model)
        voice_ep = (
            discover_auto_voice_model(whisper_ready=bool(whisper_path and whisper_model))
            if stt_pref == "auto"
            else None
        )
        needs_local_stt = stt_pref in {"whisper-cli", "whisper-local"} or (
            stt_pref == "auto" and effective_prov not in {"gemini", "auto"}
        )
        if stt_pref == "auto" and effective_prov == "gemini":
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail="Gemini native multimodal audio (no separate STT required)",
                )
            )
        elif voice_ep is not None:
            where = f"tailnet:{voice_ep.host}" if voice_ep.remote else ("active" if voice_ep.running else "auto-start")
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail=f"omarchy-voice ready ({voice_ep.recipe}, {where} @ {voice_ep.endpoint})",
                )
            )
        elif whisper_path and whisper_model:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail=f"{config.provider.whisper_bin} ready with model {whisper_model}",
                )
            )
        elif stt_pref == "auto" and effective_prov == "openai" and config.resolve_api_key(provider_override="openai"):
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="ok",
                    detail="openai-whisper ready (using OPENAI_API_KEY)",
                )
            )
        elif whisper_path:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="fail" if needs_local_stt else "warn",
                    detail=f"{config.provider.whisper_bin} installed ({whisper_path}), but no local voice/whisper model found",
                    hint=(
                        "Run `omarchy voice setup` (recommended on Omarchy) or "
                        "`omadive setup --download-whisper base`."
                    ),
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="local_stt",
                    status="fail" if needs_local_stt else "warn",
                    detail="No Omarchy voice model or local whisper-cli found",
                    hint="Run `omarchy voice setup` (or `omadive setup --setup-omarchy`) or use Gemini native audio.",
                )
            )

    # 3b. Neural VAD & offline wake word readiness
    vad_parts: list[str] = []
    vad_status: Literal["ok", "warn", "fail"] = "ok"
    vad_hints: list[str] = []
    if config.audio.vad_backend == "silero":
        has_silero = importlib.util.find_spec("silero_vad") is not None and importlib.util.find_spec("torch") is not None
        if has_silero:
            vad_parts.append(f"VAD=silero (threshold={config.audio.vad_threshold})")
        else:
            vad_status = "fail"
            vad_parts.append("VAD=silero missing optional deps (silero-vad + torch)")
            vad_hints.append("Install with `uv pip install silero-vad torch` or set audio.vad_backend='rms'.")
    else:
        vad_parts.append("VAD=rms (built-in)")

    if config.audio.wake_word_enabled:
        has_oww = importlib.util.find_spec("openwakeword") is not None and importlib.util.find_spec("numpy") is not None
        if has_oww:
            missing_models = [
                m
                for m in config.audio.wake_word_models
                if ("/" in m or m.endswith((".onnx", ".tflite"))) and not Path(m).expanduser().is_file()
            ]
            if missing_models:
                vad_status = "fail"
                vad_parts.append(f"wake-word model file(s) not found: {', '.join(missing_models)}")
                vad_hints.append(
                    "Verify audio.wake_word_models paths or use a built-in openWakeWord model name like 'hey_jarvis'."
                )
            else:
                models_desc = ",".join(config.audio.wake_word_models) or "hey_jarvis"
                vad_parts.append(
                    f"wake-word=openWakeWord (models={models_desc}, threshold={config.audio.wake_word_threshold})"
                )
        else:
            vad_status = "fail"
            vad_parts.append("wake-word=enabled but missing optional deps (openwakeword + numpy)")
            vad_hints.append("Install with `uv pip install openwakeword numpy` or set audio.wake_word_enabled=false.")
    else:
        vad_parts.append("wake-word=off")

    checks.append(
        DiagnosticCheck(
            name="vad_and_wake_word",
            status=vad_status,
            detail=", ".join(vad_parts),
            hint=" ".join(vad_hints),
        )
    )

    # 4. Wayland & desktop helper binaries
    helpers = ["wtype", "wl-copy", "wl-paste", "wpctl", "playerctl", "notify-send", "grim"]
    present = [h for h in helpers if shutil.which(h)]
    missing = [h for h in helpers if not shutil.which(h)]
    if not missing:
        checks.append(
            DiagnosticCheck(
                name="wayland_tools",
                status="ok",
                detail=f"All helpers present ({', '.join(present)})",
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="wayland_tools",
                status="warn",
                detail=f"Missing optional helpers: {', '.join(missing)}",
                hint="Install missing Wayland utilities for full keyboard/clipboard/media/vision support.",
            )
        )

    # 5. Wayland virtual pointer (zwlr_virtual_pointer_v1) & AT-SPI accessibility
    vp_ok, vp_detail = probe_virtual_pointer_support()
    if vp_ok:
        checks.append(DiagnosticCheck(name="wayland_pointer", status="ok", detail=vp_detail))
    elif ydotool := shutil.which("ydotool"):
        checks.append(
            DiagnosticCheck(
                name="wayland_pointer",
                status="warn",
                detail=f"{vp_detail}; ydotool fallback present ({ydotool})",
                hint="Run inside Hyprland for native zwlr_virtual_pointer_v1 support.",
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="wayland_pointer",
                status="warn",
                detail=vp_detail,
                hint="Native pointer control requires Hyprland/wlroots Wayland session (or ydotool fallback).",
            )
        )

    sys_py = "/usr/bin/python3" if Path("/usr/bin/python3").is_file() else shutil.which("python3")
    if sys_py:
        rc, _, _ = _run_quick([sys_py, "-c", "import gi; gi.require_version('Atspi', '2.0'); from gi.repository import Atspi"])
        if rc == 0:
            checks.append(
                DiagnosticCheck(
                    name="at_spi",
                    status="ok",
                    detail="AT-SPI 2.0 accessibility bindings available",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="at_spi",
                    status="warn",
                    detail="AT-SPI 2.0 Python GI bindings not available (grim vision fallback still works)",
                    hint="Install at-spi2-core and python-gobject for semantic UI tree perception.",
                )
            )

    # 5b. Live vision-motor worker & screencopy readiness
    sc_ok, sc_detail = probe_screencopy_support()
    has_grim = shutil.which("grim") is not None
    if not config.motor.endpoint:
        cap_desc = f"{sc_detail}; grim={'ok' if has_grim else 'missing'}"
        checks.append(
            DiagnosticCheck(
                name="vision_motor",
                status="ok",
                detail=f"Not configured (optional); capture: {cap_desc}",
            )
        )
    else:
        try:
            ep, transport, model_hint = resolve_motor_endpoint(config.motor)
            if not has_grim:
                checks.append(
                    DiagnosticCheck(
                        name="vision_motor",
                        status="fail",
                        detail=f"Motor worker configured ({transport}: {ep}), but `grim` is missing for live frame capture",
                        hint="Install `grim` for Wayland zwlr_screencopy_v1 frame capture.",
                    )
                )
            else:
                cap_tag = "zwlr_screencopy_v1+grim" if sc_ok else "grim"
                checks.append(
                    DiagnosticCheck(
                        name="vision_motor",
                        status="ok",
                        detail=f"{transport} worker configured ({ep}, model={model_hint}, capture={cap_tag}, fps={config.motor.target_fps})",
                    )
                )
        except Exception as exc:
            checks.append(
                DiagnosticCheck(
                    name="vision_motor",
                    status="fail",
                    detail=str(exc),
                    hint=(
                        "Set [motor] endpoint = 'ws://127.0.0.1:8766/ws' (or 'http://.../mcp' / 'auto' for omarchy models) "
                        "or clear OMADIVE_MOTOR_ENDPOINT."
                    ),
                )
            )

    # 6. Omarchy CLI, plugin, and local models
    omarchy_bin = shutil.which("omarchy")
    if omarchy_bin:
        xdg = os.environ.get("XDG_CONFIG_HOME")
        plugin_dir = (Path(xdg) if xdg else Path.home() / ".config") / "omarchy" / "plugins" / "webmatze.omadive"
        plugin_state = "installed" if plugin_dir.exists() or plugin_dir.is_symlink() else "not linked"
        detail = f"omarchy CLI ready, top-bar plugin {plugin_state}"
        checks.append(
            DiagnosticCheck(
                name="omarchy_integration",
                status="ok" if plugin_state == "installed" else "warn",
                detail=detail,
                hint="" if plugin_state == "installed" else "Run: omadive install-plugin --enable",
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="omarchy_integration",
                status="warn",
                detail="omarchy CLI not found on PATH",
                hint="Omarchy-specific tools (themes, toggles, OSD) require Omarchy Linux.",
            )
        )

    # 6. Active AI provider readiness
    prov = configured_prov
    mismatch = _detect_model_mismatch(prov, config.provider.model)
    if prov == "auto":
        if auto_resolved_prov:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="warn" if auto_ignored_model else "ok",
                    detail=f"auto -> {auto_resolved_detail}",
                    hint=(
                        f"Set provider explicitly for model '{auto_ignored_model}', or unset the model / OMADIVE_MODEL."
                        if auto_ignored_model
                        else ""
                    ),
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="fail",
                    detail="No AI provider detected automatically",
                    hint=(
                        auto_resolve_error
                        or "Run `omadive setup --setup-omarchy` (local via omarchy models) "
                        "or set GEMINI_API_KEY / OPENAI_API_KEY in ~/.config/omadive/.env."
                    ),
                )
            )
    elif prov in {"gemini", "openai", "anthropic", "openrouter"}:
        key = config.resolve_api_key()
        if not key:
            env_hint = {
                "gemini": "GEMINI_API_KEY",
                "openai": "OPENAI_API_KEY",
                "anthropic": "ANTHROPIC_API_KEY",
                "openrouter": "OPENROUTER_API_KEY",
            }[prov]
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="fail",
                    detail=f"{prov} selected, but {env_hint} is not set",
                    hint=f"Set {env_hint} in ~/.config/omadive/.env or switch to a local provider (ollama / omarchy).",
                )
            )
        elif mismatch:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="warn",
                    detail=mismatch,
                    hint="Unset OMADIVE_MODEL in .env or set a model matching this provider.",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="ok",
                    detail=f"{prov} ({config.provider.model}) configured with API key",
                )
            )
    elif prov == "ollama":
        ollama_bin = shutil.which("ollama")
        base_url = config.provider.base_url or "http://127.0.0.1:11434/v1"
        if mismatch:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="warn",
                    detail=mismatch,
                    hint="Unset OMADIVE_MODEL in .env or set an Ollama model (e.g. qwen2.5:7b).",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="ok" if ollama_bin else "warn",
                    detail=f"ollama ({config.provider.model}) -> {base_url}",
                    hint="" if ollama_bin else "Ensure your Ollama or OpenAI-compatible server is running.",
                )
            )
    elif prov == "omarchy":
        om_ep = discover_omarchy_text_model(config.provider.model, include_stopped=True)
        discovered = (om_ep.endpoint, om_ep.model_id) if om_ep else discover_omarchy_model_endpoint(config.provider.model)
        if om_ep:
            where = f"tailnet:{om_ep.host}" if om_ep.remote else ("active" if om_ep.running else "auto-start")
            model_name = config.provider.model.strip()
            ignored = model_name.lower() not in {"", "auto"} and model_name not in {om_ep.recipe, om_ep.model_id}
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="warn" if ignored else "ok",
                    detail=f"omarchy models ({where}): {om_ep.model_id} @ {om_ep.endpoint}",
                    hint=(
                        f"Model '{config.provider.model}' is not set up in `omarchy models`; using this one instead."
                        if ignored
                        else ""
                    ),
                )
            )
        elif discovered:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="ok",
                    detail=f"omarchy models active: {discovered[1]} @ {discovered[0]}",
                )
            )
        else:
            checks.append(
                DiagnosticCheck(
                    name="ai_provider",
                    status="warn",
                    detail="No text model detected via `omarchy models`",
                    hint="Set up a local model with: omarchy models use best text (or omadive setup --setup-omarchy)",
                )
            )

    # 7. Daemon socket
    if config.socket_path.exists():
        checks.append(
            DiagnosticCheck(
                name="daemon",
                status="ok",
                detail=f"Daemon socket present at {config.socket_path}",
            )
        )
    else:
        checks.append(
            DiagnosticCheck(
                name="daemon",
                status="warn",
                detail=f"Daemon not running ({config.socket_path} absent)",
                hint="Click the Omadive top-bar icon or run: omadive daemon",
            )
        )

    return checks


def format_doctor_report(checks: list[DiagnosticCheck]) -> str:
    """Render a clean human-readable diagnostics report."""
    icons = {"ok": "[OK]  ", "warn": "[WARN]", "fail": "[FAIL]"}
    lines = ["Omadive Doctor — Environment & Readiness Check", ""]
    for c in checks:
        lines.append(f"{icons[c.status]} {c.name:20s} {c.detail}")
        if c.hint:
            lines.append(f"       {'':20s} -> {c.hint}")
    ok_n = sum(1 for c in checks if c.status == "ok")
    warn_n = sum(1 for c in checks if c.status == "warn")
    fail_n = sum(1 for c in checks if c.status == "fail")
    lines.append("")
    lines.append(f"Summary: {ok_n} ok, {warn_n} warning(s), {fail_n} failure(s)")
    return "\n".join(lines)


def doctor_to_json(checks: list[DiagnosticCheck]) -> str:
    return json.dumps(
        {
            "ok": all(c.status != "fail" for c in checks),
            "checks": [c.to_dict() for c in checks],
        },
        ensure_ascii=False,
        indent=2,
    )
