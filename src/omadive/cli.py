"""Command-line interface for Omadive (daemon, voice toggle, local confirmations, doctor, MCP server, plugin installer)."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from omadive import __version__
from omadive.agent import ConfirmationRequest, DesktopAgent
from omadive.audio.capture import stream_pipewire_utterances
from omadive.audit import AuditLogger, read_audit_history
from omadive.config import STT_PROVIDERS, OmadiveConfig, load_config
from omadive.daemon import OmadiveDaemon, send_daemon_command, watch_daemon_status
from omadive.doctor import doctor_to_json, format_doctor_report, run_doctor
from omadive.providers.factory import create_llm_provider, create_stt_provider
from omadive.tools import create_default_registry
from omadive.tools.pointer import set_preview_only_mode


def _plugin_source_dir() -> Path:
    # Editable repo layout: <repo>/plugin/omadive
    repo_candidate = Path(__file__).resolve().parents[2] / "plugin" / "omadive"
    if repo_candidate.is_dir():
        return repo_candidate
    # System/AUR packaged layout
    system_candidate = Path("/usr/share/omadive/plugin/omadive")
    if system_candidate.is_dir():
        return system_candidate
    raise FileNotFoundError(
        f"Could not locate Omarchy plugin directory at {repo_candidate} or {system_candidate}"
    )


def _spawn_background_daemon(config: OmadiveConfig) -> None:
    """Start `omadive daemon` detached in the background so bar clicks work seamlessly."""
    exe = shutil.which("omadive")
    cmd = [exe, "daemon"] if exe else [sys.executable, "-m", "omadive.cli", "daemon"]
    subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )
    deadline = time.monotonic() + 4.0
    while time.monotonic() < deadline:
        if config.socket_path.exists():
            time.sleep(0.1)
            return
        time.sleep(0.1)


async def _terminal_confirm(req: ConfirmationRequest) -> bool:
    """Interactive terminal approval prompt for destructive commands in standalone CLI mode."""
    if not (sys.stdin.isatty() and sys.stderr.isatty()):
        return False
    args_str = json.dumps(req.arguments, ensure_ascii=False) if req.arguments else "{}"
    prompt = f"\n[Safety Gate] Confirm {req.tool}({args_str})? [y/N]: "

    def _ask() -> str:
        print(prompt, file=sys.stderr, end="", flush=True)
        return input()

    try:
        answer = await asyncio.to_thread(_ask)
    except (EOFError, KeyboardInterrupt):
        return False
    return answer.strip().lower() in {"y", "yes"}


async def _cmd_daemon(config: OmadiveConfig) -> int:
    daemon = OmadiveDaemon(config)
    await daemon.serve_forever()
    return 0


async def _cmd_socket_action(
    config: OmadiveConfig,
    cmd: str,
    *,
    autostart: bool = False,
    extra: dict[str, Any] | None = None,
) -> int:
    payload: dict[str, Any] = {"cmd": cmd, **(extra or {})}
    try:
        res = await send_daemon_command(config.socket_path, payload)
    except (FileNotFoundError, ConnectionRefusedError, OSError):
        if autostart and cmd in {"toggle", "start", "ptt_start"}:
            _spawn_background_daemon(config)
            if cmd == "ptt_start":
                await send_daemon_command(config.socket_path, {"cmd": "start"})
                res = await send_daemon_command(config.socket_path, payload)
            else:
                res = await send_daemon_command(config.socket_path, {"cmd": "start"})
        elif cmd in {"ptt_start", "ptt_stop", "abort"}:
            # Silently ignore PTT / abort hotkey events when daemon is not running
            return 0
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "Omadive daemon is not running. Start it with: omadive daemon",
                        "status": {"active": False, "state": "stopped", "detail": "Daemon not running"},
                    },
                    ensure_ascii=False,
                )
            )
            return 1
    print(json.dumps(res, ensure_ascii=False))
    return 0 if res.get("ok", False) else 1


async def _cmd_status(config: OmadiveConfig, *, watch: bool, as_json: bool) -> int:
    if watch:
        async for snap in watch_daemon_status(config.socket_path):
            print(json.dumps(snap, ensure_ascii=False), flush=True)
        return 0

    try:
        res = await send_daemon_command(config.socket_path, {"cmd": "status"})
        snap = res.get("status", res)
    except (FileNotFoundError, ConnectionRefusedError, OSError):
        snap = {"active": False, "state": "stopped", "detail": "Daemon not running"}

    if as_json:
        print(json.dumps(snap, ensure_ascii=False))
    else:
        print(f"State:    {snap.get('state')}")
        print(f"Active:   {snap.get('active')}")
        if snap.get("provider"):
            print(f"Provider: {snap.get('provider')}/{snap.get('model')} (stt: {snap.get('stt_provider', 'auto')})")
        print(f"Detail:   {snap.get('detail')}")
        if pending := snap.get("pending_confirmation"):
            print(f"Confirm:  {pending.get('tool')} ({pending.get('id')}) -> run 'omadive confirm' or 'omadive reject'")
        if snap.get("last_reply"):
            print(f"Reply:    {snap.get('last_reply')}")
        if snap.get("last_action"):
            print(f"Action:   {snap.get('last_action')}")
        if snap.get("last_error"):
            print(f"Error:    {snap.get('last_error')}")
    return 0


async def _cmd_run(
    config: OmadiveConfig,
    text: str,
    *,
    via_daemon: bool,
    preview_only: bool = False,
) -> int:
    if via_daemon:
        payload_req: dict[str, Any] = {"cmd": "text", "text": text}
        if config.safety.mode == "dry-run":
            payload_req["dry_run"] = True
        if preview_only:
            payload_req["preview_only"] = True
        client_timeout = max(
            60.0,
            float(config.safety.confirm_timeout_seconds) + float(config.provider.timeout_seconds) * 2.0,
        )
        try:
            res = await send_daemon_command(config.socket_path, payload_req, timeout=client_timeout)
        except TimeoutError:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": (
                            f"Timed out after {int(client_timeout)}s waiting for daemon response "
                            "(the daemon may still be completing or awaiting confirmation; check 'omadive status' or run 'omadive abort')."
                        ),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 1
        except (FileNotFoundError, ConnectionRefusedError, OSError):
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "Omadive daemon is not running. Start it with: omadive daemon",
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 1
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok", False) else 1

    registry = create_default_registry()
    llm = create_llm_provider(config)
    stt = create_stt_provider(config, llm_provider=llm)
    agent = DesktopAgent(
        config=config,
        registry=registry,
        llm_provider=llm,
        stt_provider=stt,
        on_confirm=_terminal_confirm,
    )
    result = await agent.run_text(text)
    payload: dict[str, Any] = {
        "ok": result.ok,
        "reply": result.reply,
        "actions": result.actions,
        "error": result.error,
        "noop": result.noop,
    }
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0 if result.ok else 1


async def _cmd_listen_once(config: OmadiveConfig) -> int:
    registry = create_default_registry()
    llm = create_llm_provider(config)
    stt = create_stt_provider(config, llm_provider=llm)
    agent = DesktopAgent(
        config=config,
        registry=registry,
        llm_provider=llm,
        stt_provider=stt,
        on_confirm=_terminal_confirm,
    )

    print("Listening (speak your command now)...", file=sys.stderr, flush=True)
    try:
        async for event in stream_pipewire_utterances(config.audio):
            if event.kind == "wake_word":
                print(
                    f"Wake word detected ({event.wake_word or 'wake word'})...",
                    file=sys.stderr,
                    flush=True,
                )
            elif event.kind == "wake_timeout":
                print("Wake window expired, waiting...", file=sys.stderr, flush=True)
            elif event.kind == "speech_start":
                print("Speech detected...", file=sys.stderr, flush=True)
            elif event.kind == "utterance":
                print(f"Recorded audio ({event.duration_ms} ms), processing...", file=sys.stderr, flush=True)
                result = await agent.run_audio(event.wav_bytes)
                print(
                    json.dumps(
                        {
                            "ok": result.ok,
                            "transcript": result.transcript,
                            "reply": result.reply,
                            "actions": result.actions,
                            "error": result.error,
                            "noop": result.noop,
                        },
                        ensure_ascii=False,
                        indent=2,
                    )
                )
                return 0 if result.ok else 1
    except RuntimeError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_doctor(config: OmadiveConfig, *, as_json: bool) -> int:
    checks = run_doctor(config)
    if as_json:
        print(doctor_to_json(checks))
    else:
        print(format_doctor_report(checks))
    return 0 if all(c.status != "fail" for c in checks) else 1


def _cmd_history(config: OmadiveConfig, *, limit: int, as_json: bool) -> int:
    entries = read_audit_history(config.safety.audit_log_path, limit=limit)
    if as_json:
        print(json.dumps(entries, ensure_ascii=False, indent=2))
        return 0
    if not entries:
        print(f"No audit history recorded yet at {config.safety.audit_log_path}")
        return 0
    for e in entries:
        ts = e.get("ts", "")
        status = "OK" if e.get("ok") else "ERR"
        tools = ", ".join(str(a.get("tool")) for a in (e.get("actions") or []) if a.get("tool")) or "none"
        print(f"[{ts}] {status:3s} ({e.get('provider')}/{e.get('model')}) {e.get('command')} -> [{tools}]")
    return 0


def _cmd_audio_sources() -> int:
    if pactl := shutil.which("pactl"):
        res = subprocess.run([pactl, "list", "short", "sources"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            print("Available audio sources (pactl):")
            print(res.stdout.strip())
            return 0
    if wpctl := shutil.which("wpctl"):
        res = subprocess.run([wpctl, "status"], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            print(res.stdout.strip())
            return 0
    print("Neither pactl nor wpctl could list active audio sources.", file=sys.stderr)
    return 1


def _cmd_tools() -> int:
    registry = create_default_registry()
    for spec in registry.list_specs():
        print(f"- {spec.name} [{spec.category}/{spec.risk.value}]: {spec.description}")
    return 0


def _cmd_install_plugin(*, enable: bool, copy: bool) -> int:
    src = _plugin_source_dir()
    manifest = json.loads((src / "manifest.json").read_text(encoding="utf-8"))
    plugin_id = str(manifest.get("id") or "webmatze.omadive")

    xdg = os.environ.get("XDG_CONFIG_HOME")
    config_root = Path(xdg) if xdg else Path.home() / ".config"
    target = config_root / "omarchy" / "plugins" / plugin_id
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.is_symlink() or target.exists():
        if target.is_symlink() or target.is_file():
            target.unlink()
        else:
            shutil.rmtree(target)

    if copy:
        shutil.copytree(src, target)
        print(f"Copied Omarchy plugin '{plugin_id}' to {target}")
    else:
        target.symlink_to(src)
        print(f"Linked Omarchy plugin '{plugin_id}': {target} -> {src}")

    if enable:
        if omarchy_shell := shutil.which("omarchy-shell"):
            subprocess.run([omarchy_shell, "shell", "rescanPlugins"], check=False)
            time.sleep(0.5)
        omarchy_bin = shutil.which("omarchy")
        if not omarchy_bin:
            print("Warning: 'omarchy' CLI not found on PATH; enable plugin manually.", file=sys.stderr)
            return 0
        subprocess.run([omarchy_bin, "plugin", "enable", plugin_id], check=False)
        subprocess.run([omarchy_bin, "bar", "put", plugin_id, "--section", "right"], check=False)
    return 0


_WHISPER_MODEL_URLS: dict[str, tuple[str, str]] = {
    "base": (
        "ggml-base.bin",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-base.bin",
    ),
    "turbo": (
        "ggml-large-v3-turbo-q5_0.bin",
        "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-large-v3-turbo-q5_0.bin",
    ),
}


def _render_systemd_service(omadive_bin: str) -> str:
    """Render a systemd user unit pointing at the resolved omadive executable."""
    return (
        "[Unit]\n"
        "Description=Omadive Voice Control Daemon for Omarchy (Hyprland)\n"
        "PartOf=graphical-session.target\n"
        "After=graphical-session.target pipewire.service\n"
        "\n"
        "[Service]\n"
        "Type=simple\n"
        f"ExecStart={omadive_bin} daemon\n"
        "Restart=on-failure\n"
        "RestartSec=2\n"
        "EnvironmentFile=-%h/.config/omadive/.env\n"
        "\n"
        "[Install]\n"
        "WantedBy=graphical-session.target\n"
    )


def _cmd_setup(
    config: OmadiveConfig,
    *,
    skip_plugin: bool = False,
    copy_plugin: bool = False,
    install_service: bool = False,
    download_whisper: str | None = None,
) -> int:
    """Guided setup helper for Omarchy: plugin install, optional systemd/whisper setup, Hyprland binds, and doctor."""
    print("=== Omadive Setup for Omarchy ===\n")

    omadive_bin = shutil.which("omadive") or "%h/.local/bin/omadive"

    # 1. Ensure ~/.config/omadive exists
    xdg_cfg = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config"))
    omadive_cfg_dir = xdg_cfg / "omadive"
    omadive_cfg_dir.mkdir(parents=True, exist_ok=True)
    env_file = omadive_cfg_dir / ".env"
    if not env_file.exists():
        env_file.write_text(
            "# Omadive environment configuration\n"
            "# OMADIVE_PROVIDER=gemini\n"
            "# GEMINI_API_KEY=\n"
            "# OMADIVE_STT_PROVIDER=auto\n"
            "# OMADIVE_MODE=ptt\n",
            encoding="utf-8",
        )
        os.chmod(env_file, 0o600)
        print(f"Created starter env file: {env_file} (0600)")

    # 2. Install & enable Omarchy bar widget plugin (preserve existing valid install, e.g. from `omarchy plugin add`)
    if not skip_plugin:
        existing_plugin = xdg_cfg / "omarchy" / "plugins" / "webmatze.omadive"
        if existing_plugin.exists():
            print(f"Omarchy plugin already installed: {existing_plugin} (keeping existing install)")
        else:
            try:
                _cmd_install_plugin(enable=True, copy=copy_plugin)
            except Exception as exc:
                print(f"Warning: could not install Omarchy plugin automatically: {exc}", file=sys.stderr)

    # 3. Optional systemd user service (generated with resolved binary path so wheel/AUR/uv installs all work)
    if install_service:
        systemd_dir = xdg_cfg / "systemd" / "user"
        systemd_dir.mkdir(parents=True, exist_ok=True)
        target_unit = systemd_dir / "omadive.service"
        target_unit.write_text(_render_systemd_service(omadive_bin), encoding="utf-8")
        print(f"Installed systemd user service: {target_unit} (ExecStart={omadive_bin} daemon)")
        if systemctl := shutil.which("systemctl"):
            subprocess.run([systemctl, "--user", "daemon-reload"], check=False)
            subprocess.run([systemctl, "--user", "enable", "--now", "omadive.service"], check=False)

    # 4. Optional local whisper.cpp model download (atomic .part write to prevent corrupt models on interruption)
    if download_whisper:
        filename, url = _WHISPER_MODEL_URLS[download_whisper]
        xdg_data = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
        models_dir = xdg_data / "omadive" / "models"
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / filename
        if dest.is_file():
            print(f"Whisper model already present: {dest}")
        elif curl := shutil.which("curl"):
            part = dest.with_suffix(dest.suffix + ".part")
            print(f"Downloading {filename} to {dest} ...")
            try:
                rc = subprocess.run([curl, "-fL", url, "-o", str(part)], check=False).returncode
                if rc == 0 and part.is_file() and part.stat().st_size > 0:
                    part.replace(dest)
                    print(f"Saved Whisper model: {dest}")
                else:
                    print(f"Warning: failed to download {url} (exit {rc})", file=sys.stderr)
            finally:
                if part.exists():
                    part.unlink(missing_ok=True)
        else:
            print(f"curl not found; download manually from {url} to {dest}", file=sys.stderr)

    # 5. Print ready-to-paste Hyprland Lua Push-to-Talk bindings
    bind_bin = shutil.which("omadive") or "omadive"
    print("\n--- Add Push-to-Talk binds to ~/.config/hypr/hyprland.lua ---")
    print(f'hl.bind("F9", hl.dsp.exec_cmd("{bind_bin} ptt-start"))')
    print(f'hl.bind("F9", hl.dsp.exec_cmd("{bind_bin} ptt-stop"), {{ release = true }})')
    print(f'hl.bind("ALT + SPACE", hl.dsp.exec_cmd("{bind_bin} ptt-start"))')
    print(f'hl.bind("ALT + SPACE", hl.dsp.exec_cmd("{bind_bin} ptt-stop"), {{ release = true }})')
    print(f'hl.bind("SUPER + Escape", hl.dsp.exec_cmd("{bind_bin} abort"))')
    print("-------------------------------------------------------------\n")

    # 6. Print readiness doctor report (do not fail `setup` if user has not added an API key yet)
    _cmd_doctor(config, as_json=False)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omadive",
        description="Voice-controlled desktop assistant and MCP server for Omarchy (Hyprland/Wayland).",
    )
    parser.add_argument("--version", action="version", version=f"omadive {__version__}")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    parser.add_argument("--dry-run", action="store_true", help="Plan actions without mutating the desktop")
    parser.add_argument(
        "--show",
        action="store_true",
        help="Visual preview mode: highlight pointer targets on the overlay without clicking or dragging",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("daemon", help="Run the Omadive background voice & IPC daemon")

    p_toggle = sub.add_parser("toggle", help="Toggle voice control on/off")
    p_toggle.add_argument("--autostart", action="store_true", help="Start daemon automatically if not running")

    p_start = sub.add_parser("start", help="Start listening for voice commands")
    p_start.add_argument("--autostart", action="store_true", help="Start daemon automatically if not running")

    sub.add_parser("stop", help="Stop listening for voice commands")
    sub.add_parser("cancel", help="Immediately abort active voice action and stop listening")
    sub.add_parser("abort", help="Emergency kill-switch: cancel active run/confirmation while keeping Omadive armed")

    p_confirm = sub.add_parser("confirm", help="Approve a pending destructive action in the daemon")
    p_confirm.add_argument("id", nargs="?", default=None, help="Optional confirmation ID")

    p_reject = sub.add_parser("reject", help="Reject a pending destructive action in the daemon")
    p_reject.add_argument("id", nargs="?", default=None, help="Optional confirmation ID")

    p_ptt_start = sub.add_parser("ptt-start", help="Start Push-to-Talk recording (bind to key press)")
    p_ptt_start.add_argument(
        "--force",
        action="store_true",
        help="Record even if Omadive is not currently toggled ON in the bar",
    )
    p_ptt_start.add_argument(
        "--autostart",
        action="store_true",
        help="Start daemon automatically if not running",
    )

    sub.add_parser("ptt-stop", help="Stop Push-to-Talk recording and execute command (bind to key release)")

    p_mode = sub.add_parser(
        "mode",
        help="Switch live activation mode between 'ptt' (Push-to-Talk), 'vad' (always-on), or 'live' (streaming)",
    )
    p_mode.add_argument("value", choices=["ptt", "vad", "live"], help="Activation mode")

    p_tts = sub.add_parser("tts", help="Toggle or set optional spoken replies via `omarchy voice say`")
    p_tts.add_argument("state", nargs="?", default="toggle", choices=["on", "off", "toggle"], help="TTS state")
    p_tts.add_argument("--voice", default=None, help="Optional Omarchy voice name (e.g. woman, man)")

    p_prov = sub.add_parser("provider", help="Hot-swap the running daemon's AI provider/model without restarting")
    p_prov.add_argument(
        "name",
        choices=["gemini", "openai", "anthropic", "openrouter", "ollama", "omarchy"],
        help="Target LLM provider",
    )
    p_prov.add_argument("--model", default=None, help="Optional model name override")
    p_prov.add_argument(
        "--stt",
        choices=list(STT_PROVIDERS),
        default=None,
        help="Optional STT provider override",
    )
    p_prov.add_argument("--base-url", default=None, help="Optional OpenAI-compatible/Anthropic base URL")

    p_status = sub.add_parser("status", help="Show daemon status (or stream JSON updates with --watch)")
    p_status.add_argument("--json", action="store_true", help="Output status as JSON")
    p_status.add_argument("--watch", action="store_true", help="Continuously stream JSON-lines status updates")

    p_run = sub.add_parser("run", help="Run a single natural-language desktop command")
    p_run.add_argument("text", help="Command text (e.g. 'Open a terminal on workspace 2')")
    p_run.add_argument("--daemon", action="store_true", help="Send the command through the running daemon")

    p_listen = sub.add_parser("listen-once", help="Record one spoken command from PipeWire and execute it")
    p_listen.add_argument(
        "--silence-ms",
        type=int,
        default=None,
        help="Silence duration (ms) before ending recording (default: 1600)",
    )
    p_listen.add_argument(
        "--threshold",
        type=int,
        default=None,
        help="Speech onset RMS threshold (default: 300)",
    )

    p_doctor = sub.add_parser("doctor", help="Check Hyprland, PipeWire, whisper-cli, Omarchy, and provider readiness")
    p_doctor.add_argument("--json", action="store_true", help="Output diagnostics as JSON")

    p_hist = sub.add_parser("history", help="Show recent auditable desktop command history")
    p_hist.add_argument("-n", "--limit", type=int, default=20, help="Number of recent entries (default: 20)")
    p_hist.add_argument("--json", action="store_true", help="Output history as JSON")

    p_mcp = sub.add_parser("mcp", help="Run the Omadive MCP server exposing all desktop tools")
    p_mcp.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="stdio",
        help="MCP transport mode (default: stdio)",
    )
    p_mcp.add_argument("--host", default="127.0.0.1", help="HTTP bind host (for --transport http)")
    p_mcp.add_argument("--port", type=int, default=8765, help="HTTP port (for --transport http)")
    p_mcp.add_argument("--path", default="/mcp", help="HTTP endpoint path (default: /mcp)")
    p_mcp.add_argument(
        "--auth-token-file",
        default=None,
        help="Path to a 0600 file containing the Bearer auth token for --transport http (alternative to OMADIVE_MCP_AUTH_TOKEN)",
    )
    p_mcp.add_argument(
        "--http-scope",
        choices=["read", "control"],
        default="read",
        help=(
            "Authorization scope for HTTP MCP clients: 'read' (default; read-only inspection including "
            "capture_screen and get_clipboard) or 'control' (desktop actions including open_app, "
            "type_text, press_keys, and pointer input; destructive/confirm_tools still require --allow-destructive)"
        ),
    )
    p_mcp.add_argument(
        "--tls-certfile",
        default=None,
        help="Path to TLS certificate PEM file (required when --host is non-loopback)",
    )
    p_mcp.add_argument(
        "--tls-keyfile",
        default=None,
        help="Path to TLS private key PEM file (0600, required when --host is non-loopback)",
    )
    p_mcp.add_argument(
        "--allowed-host",
        action="append",
        default=[],
        help="Explicitly allow an additional Host header for loopback --transport http (e.g. behind a local reverse proxy)",
    )
    p_mcp.add_argument(
        "--allow-destructive",
        action="store_true",
        help="Allow destructive tools (e.g. close_window) over MCP without local confirmation",
    )

    sub.add_parser("tools", help="List all registered desktop tools")
    sub.add_parser("audio-sources", help="List available PipeWire / PulseAudio microphone input sources")

    p_install = sub.add_parser("install-plugin", help="Install the Omarchy top-bar widget plugin")
    p_install.add_argument("--enable", action="store_true", help="Run 'omarchy plugin enable omadive'")
    p_install.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")

    p_setup = sub.add_parser("setup", help="One-command setup: Omarchy plugin, optional whisper model & systemd, Hyprland binds, and doctor")
    p_setup.add_argument("--skip-plugin", action="store_true", help="Skip installing/enabling the Omarchy bar plugin")
    p_setup.add_argument("--copy-plugin", action="store_true", help="Copy plugin files instead of symlinking")
    p_setup.add_argument("--install-service", action="store_true", help="Install and enable systemd user unit")
    p_setup.add_argument(
        "--download-whisper",
        choices=["base", "turbo"],
        default=None,
        help="Download a local whisper.cpp GGML model (base ~140MB or turbo ~574MB)",
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.dry_run:
        config.safety.mode = "dry-run"
    if args.show:
        set_preview_only_mode(True)

    if args.command == "tools":
        return _cmd_tools()
    if args.command == "audio-sources":
        return _cmd_audio_sources()
    if args.command == "doctor":
        return _cmd_doctor(config, as_json=args.json)
    if args.command == "history":
        return _cmd_history(config, limit=args.limit, as_json=args.json)
    if args.command == "install-plugin":
        return _cmd_install_plugin(enable=args.enable, copy=args.copy)
    if args.command == "setup":
        return _cmd_setup(
            config,
            skip_plugin=args.skip_plugin,
            copy_plugin=args.copy_plugin,
            install_service=args.install_service,
            download_whisper=args.download_whisper,
        )
    if args.command == "daemon":
        return asyncio.run(_cmd_daemon(config))
    if args.command in {"toggle", "start"}:
        return asyncio.run(_cmd_socket_action(config, args.command, autostart=args.autostart))
    if args.command in {"stop", "cancel", "abort"}:
        return asyncio.run(_cmd_socket_action(config, args.command, autostart=False))
    if args.command in {"confirm", "reject"}:
        extra = {"id": args.id} if args.id else {}
        return asyncio.run(_cmd_socket_action(config, args.command, autostart=False, extra=extra))
    if args.command == "ptt-start":
        return asyncio.run(
            _cmd_socket_action(
                config,
                "ptt_start",
                autostart=args.autostart,
                extra={"force": args.force},
            )
        )
    if args.command == "ptt-stop":
        return asyncio.run(_cmd_socket_action(config, "ptt_stop", autostart=False))
    if args.command == "mode":
        return asyncio.run(_cmd_socket_action(config, "set_mode", extra={"mode": args.value}))
    if args.command == "tts":
        extra_tts: dict[str, Any] = {}
        if args.state == "on":
            extra_tts["enabled"] = True
        elif args.state == "off":
            extra_tts["enabled"] = False
        if args.voice is not None:
            extra_tts["voice"] = args.voice
        return asyncio.run(_cmd_socket_action(config, "set_tts", extra=extra_tts))
    if args.command == "provider":
        extra: dict[str, Any] = {"provider": args.name}
        if args.model is not None:
            extra["model"] = args.model
        if args.stt is not None:
            extra["stt_provider"] = args.stt
        if args.base_url is not None:
            extra["base_url"] = args.base_url
        return asyncio.run(_cmd_socket_action(config, "set_provider", extra=extra))
    if args.command == "status":
        return asyncio.run(_cmd_status(config, watch=args.watch, as_json=args.json))
    if args.command == "run":
        return asyncio.run(_cmd_run(config, args.text, via_daemon=args.daemon, preview_only=args.show))
    if args.command == "listen-once":
        if args.silence_ms is not None:
            config.audio.silence_ms = args.silence_ms
        if args.threshold is not None:
            config.audio.speech_threshold = args.threshold
        return asyncio.run(_cmd_listen_once(config))
    if args.command == "mcp":
        try:
            from omadive.mcp_server import (
                load_auth_token,
                run_mcp_http,
                run_mcp_stdio,
                validate_http_listener_security,
            )
        except ImportError as exc:
            print(
                "Error: `omadive mcp` requires the 'mcp' package "
                "(install `mcp` / `python-mcp` to enable the MCP server).",
                file=sys.stderr,
            )
            raise SystemExit(1) from exc
        from omadive.tools.coding import set_default_coding_agent
        from omadive.tools.motor import set_default_motor_config

        set_default_coding_agent(config.safety.coding_agent)
        set_default_motor_config(config.motor)
        dry_run = config.safety.mode == "dry-run"
        allow_destructive = bool(args.allow_destructive) or config.safety.mode == "permissive"
        blocked_tools: set[str] = set()
        if not allow_destructive:
            blocked_tools.update(config.safety.confirm_tools)
            if config.safety.confirm_pointer:
                blocked_tools.update({"click_at", "drag_mouse", "run_vision_motor"})
        audit_logger = AuditLogger(
            config.safety.audit_log_path,
            enabled=config.safety.audit_log,
            max_bytes=config.safety.audit_max_bytes,
            backup_count=config.safety.audit_backup_count,
        )
        if args.transport == "http":
            if args.http_scope == "read" and args.allow_destructive:
                print(
                    "Error: --allow-destructive cannot be combined with --http-scope read; pass --http-scope control.",
                    file=sys.stderr,
                )
                return 2
            # Over HTTP, destructive tools and confirm_tools require explicit --allow-destructive (never inherited from config)
            http_allow_destructive = bool(args.allow_destructive) and args.http_scope == "control"
            http_blocked_tools: set[str] = set()
            if not http_allow_destructive:
                http_blocked_tools.update(config.safety.confirm_tools)
                if config.safety.confirm_pointer:
                    http_blocked_tools.update({"click_at", "drag_mouse", "run_vision_motor"})
            try:
                auth_token = load_auth_token(auth_token_file=args.auth_token_file)
                tls_certfile, tls_keyfile = validate_http_listener_security(
                    host=args.host,
                    tls_certfile=args.tls_certfile,
                    tls_keyfile=args.tls_keyfile,
                )
            except ValueError as exc:
                print(f"Error: {exc}", file=sys.stderr)
                return 2
            asyncio.run(
                run_mcp_http(
                    auth_token=auth_token,
                    http_scope=args.http_scope,
                    host=args.host,
                    port=args.port,
                    path=args.path,
                    tls_certfile=tls_certfile,
                    tls_keyfile=tls_keyfile,
                    allowed_hosts=set(args.allowed_host or ()),
                    dry_run=dry_run,
                    allow_destructive=http_allow_destructive,
                    blocked_tools=http_blocked_tools,
                    audit_logger=audit_logger,
                )
            )
        else:
            asyncio.run(
                run_mcp_stdio(
                    dry_run=dry_run,
                    allow_destructive=allow_destructive,
                    blocked_tools=blocked_tools,
                    audit_logger=audit_logger,
                )
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
