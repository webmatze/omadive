"""Command-line interface for Omadive (daemon, voice toggle, MCP server, CLI runner, plugin installer)."""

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
from omadive.agent import DesktopAgent
from omadive.audio.capture import stream_pipewire_utterances
from omadive.config import OmadiveConfig, load_config
from omadive.daemon import OmadiveDaemon, send_daemon_command, watch_daemon_status
from omadive.mcp_server import run_mcp_http, run_mcp_stdio
from omadive.providers.factory import create_llm_provider, create_stt_provider
from omadive.tools import create_default_registry


def _plugin_source_dir() -> Path:
    # Editable repo layout: <repo>/plugin/omadive
    repo_candidate = Path(__file__).resolve().parents[2] / "plugin" / "omadive"
    if repo_candidate.is_dir():
        return repo_candidate
    raise FileNotFoundError(f"Could not locate Omarchy plugin directory at {repo_candidate}")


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
        elif cmd in {"ptt_start", "ptt_stop"}:
            # Silently ignore PTT key events when the daemon is not running
            return 0
        else:
            print(
                json.dumps(
                    {
                        "ok": False,
                        "error": "Omadive daemon is not running. Start it with: omadive daemon",
                        "status": {"active": False, "state": "stopped", "detail": "Daemon läuft nicht"},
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
        snap = {"active": False, "state": "stopped", "detail": "Daemon läuft nicht"}

    if as_json:
        print(json.dumps(snap, ensure_ascii=False))
    else:
        print(f"State:   {snap.get('state')}")
        print(f"Active:  {snap.get('active')}")
        print(f"Detail:  {snap.get('detail')}")
        if snap.get("last_reply"):
            print(f"Reply:   {snap.get('last_reply')}")
        if snap.get("last_action"):
            print(f"Action:  {snap.get('last_action')}")
        if snap.get("last_error"):
            print(f"Error:   {snap.get('last_error')}")
    return 0


async def _cmd_run(config: OmadiveConfig, text: str, *, via_daemon: bool) -> int:
    if via_daemon:
        res = await send_daemon_command(config.socket_path, {"cmd": "text", "text": text}, timeout=60.0)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0 if res.get("ok", False) else 1

    registry = create_default_registry()
    llm = create_llm_provider(config)
    stt = create_stt_provider(config)
    agent = DesktopAgent(config=config, registry=registry, llm_provider=llm, stt_provider=stt)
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
    stt = create_stt_provider(config)
    agent = DesktopAgent(config=config, registry=registry, llm_provider=llm, stt_provider=stt)

    print("Höre zu (sprich jetzt deinen Befehl)...", file=sys.stderr, flush=True)
    try:
        async for event in stream_pipewire_utterances(config.audio):
            if event.kind == "speech_start":
                print("Sprache erkannt...", file=sys.stderr, flush=True)
            elif event.kind == "utterance":
                print(f"Audio aufgenommen ({event.duration_ms} ms), verarbeite...", file=sys.stderr, flush=True)
                result = await agent.run_audio(event.wav_bytes)
                print(
                    json.dumps(
                        {
                            "ok": result.ok,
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
        print(f"Fehler: {exc}", file=sys.stderr)
        return 1
    return 0


def _cmd_audio_sources() -> int:
    if pactl := shutil.which("pactl"):
        res = subprocess.run([pactl, "list", "short", "sources"], capture_output=True, text=True, check=False)
        if res.returncode == 0 and res.stdout.strip():
            print("Verfügbare Audio-Quellen (pactl):")
            print(res.stdout.strip())
            return 0
    if wpctl := shutil.which("wpctl"):
        res = subprocess.run([wpctl, "status"], capture_output=True, text=True, check=False)
        if res.returncode == 0:
            print(res.stdout.strip())
            return 0
    print("Weder pactl noch wpctl konnte aktive Audio-Quellen ermitteln.", file=sys.stderr)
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omadive",
        description="Voice-controlled desktop assistant and MCP server for Omarchy (Hyprland/Wayland).",
    )
    parser.add_argument("--version", action="version", version=f"omadive {__version__}")
    parser.add_argument("--config", type=Path, default=None, help="Path to config.toml")
    parser.add_argument("--dry-run", action="store_true", help="Plan actions without mutating the desktop")

    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("daemon", help="Run the Omadive background voice & IPC daemon")

    p_toggle = sub.add_parser("toggle", help="Toggle voice control on/off")
    p_toggle.add_argument("--autostart", action="store_true", help="Start daemon automatically if not running")

    p_start = sub.add_parser("start", help="Start listening for voice commands")
    p_start.add_argument("--autostart", action="store_true", help="Start daemon automatically if not running")

    sub.add_parser("stop", help="Stop listening for voice commands")
    sub.add_parser("cancel", help="Immediately abort active voice action and stop listening")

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

    p_mode = sub.add_parser("mode", help="Switch live activation mode between 'ptt' (Push-to-Talk) and 'vad' (always-on)")
    p_mode.add_argument("value", choices=["ptt", "vad"], help="Activation mode")

    p_status = sub.add_parser("status", help="Show daemon status (or stream JSON updates with --watch)")
    p_status.add_argument("--json", action="store_true", help="Output status as JSON")
    p_status.add_argument("--watch", action="store_true", help="Continuously stream JSON-lines status updates")

    p_run = sub.add_parser("run", help="Run a single natural-language desktop command")
    p_run.add_argument("text", help="Command text (e.g. 'Öffne ein Terminal auf Workspace 2')")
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

    sub.add_parser("tools", help="List all registered desktop tools")
    sub.add_parser("audio-sources", help="List available PipeWire / PulseAudio microphone input sources")

    p_install = sub.add_parser("install-plugin", help="Install the Omarchy top-bar widget plugin")
    p_install.add_argument("--enable", action="store_true", help="Run 'omarchy plugin enable omadive'")
    p_install.add_argument("--copy", action="store_true", help="Copy files instead of symlinking")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    config = load_config(args.config)
    if args.dry_run:
        config.safety.mode = "dry-run"

    if args.command == "tools":
        return _cmd_tools()
    if args.command == "audio-sources":
        return _cmd_audio_sources()
    if args.command == "install-plugin":
        return _cmd_install_plugin(enable=args.enable, copy=args.copy)
    if args.command == "daemon":
        return asyncio.run(_cmd_daemon(config))
    if args.command in {"toggle", "start"}:
        return asyncio.run(_cmd_socket_action(config, args.command, autostart=args.autostart))
    if args.command in {"stop", "cancel"}:
        return asyncio.run(_cmd_socket_action(config, args.command, autostart=False))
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
    if args.command == "status":
        return asyncio.run(_cmd_status(config, watch=args.watch, as_json=args.json))
    if args.command == "run":
        return asyncio.run(_cmd_run(config, args.text, via_daemon=args.daemon))
    if args.command == "listen-once":
        if args.silence_ms is not None:
            config.audio.silence_ms = args.silence_ms
        if args.threshold is not None:
            config.audio.speech_threshold = args.threshold
        return asyncio.run(_cmd_listen_once(config))
    if args.command == "mcp":
        dry_run = config.safety.mode == "dry-run"
        allow_destructive = config.safety.allow_close_window or config.safety.mode == "permissive"
        if args.transport == "http":
            asyncio.run(
                run_mcp_http(
                    host=args.host,
                    port=args.port,
                    path=args.path,
                    dry_run=dry_run,
                    allow_destructive=allow_destructive,
                )
            )
        else:
            asyncio.run(
                run_mcp_stdio(
                    dry_run=dry_run,
                    allow_destructive=allow_destructive,
                )
            )
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
