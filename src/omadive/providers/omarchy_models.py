"""Discovery and lifecycle helpers for Omarchy local & paired-Tailnet models (`omarchy models`)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import subprocess
import threading
import urllib.parse
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

_T = TypeVar("_T")

# `omarchy models start` returns once the model is healthy and enforces its own limit (12 min, 20 for paired
# machines); this is only a backstop slightly above it.
MODEL_START_TIMEOUT_SECONDS = 1230.0
# A command waits at most this long for a loading model, so it never runs long after it was given (and after
# `omadive run --daemon` stopped waiting). The load itself continues.
COMMAND_LOAD_WAIT_SECONDS = 45.0


async def run_in_daemon_thread(func: Callable[..., _T], *args: Any) -> _T:
    """Like `asyncio.to_thread`, but an unfinished call (a long model load) never blocks process shutdown."""
    loop = asyncio.get_running_loop()
    future: asyncio.Future[_T] = loop.create_future()

    def _deliver(setter: Callable[[Any], None], value: Any) -> None:
        if not future.done():
            setter(value)

    def _worker() -> None:
        setter: Callable[[Any], None]
        value: Any
        try:
            setter, value = future.set_result, func(*args)
        except Exception as exc:
            setter, value = future.set_exception, exc
        with contextlib.suppress(RuntimeError):  # event loop already closed
            loop.call_soon_threadsafe(_deliver, setter, value)

    threading.Thread(target=_worker, name="omadive-blocking-call", daemon=True).start()
    return await future


@dataclass(frozen=True)
class OmarchyModelEndpoint:
    """Resolved `omarchy models` endpoint for either a text LLM or voice STT/TTS server."""

    recipe: str
    kind: str
    endpoint: str  # Normalized OpenAI-compatible base URL ending in `/v1`
    model_id: str
    api_key: str | None = None
    running: bool = True
    remote: bool = False
    host: str = ""


def local_ai_state_dir() -> Path:
    """Matches `omarchy-local-ai`'s state directory (`~/.local/state/omarchy/agent-local`)."""
    xdg_state = os.environ.get("XDG_STATE_HOME")
    base = Path(xdg_state) if xdg_state else Path.home() / ".local" / "state"
    return base / "omarchy" / "agent-local"


def local_ai_config_dir() -> Path:
    """Matches `omarchy-local-ai`'s config directory (`~/.config/omarchy/agent-local`)."""
    xdg_cfg = os.environ.get("XDG_CONFIG_HOME")
    base = Path(xdg_cfg) if xdg_cfg else Path.home() / ".config"
    return base / "omarchy" / "agent-local"


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _load_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _normalize_v1_url(raw_url: str) -> str:
    base_url = raw_url.strip().rstrip("/")
    if not base_url.endswith("/v1"):
        base_url = f"{base_url}/v1"
    return base_url


def _is_safe_local_endpoint(url: str) -> bool:
    """Allow only loopback HTTP endpoints for local omarchy-local-ai services."""
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    return (
        parsed.scheme == "http"
        and parsed.hostname in ("127.0.0.1", "localhost", "::1")
        and parsed.port is not None
    )


def _is_verified_remote_endpoint(url: str, host: str, config_dir: Path) -> bool:
    """Verify a paired Tailnet remote endpoint is HTTPS and matches its saved pairing record's DNS name."""
    if not host or "/" in host or "\\" in host or host in (".", ".."):
        return False
    record = _load_json(config_dir / "remotes" / f"{host}.json")
    if not record:
        return False
    expected_dns = str(record.get("dns") or "").strip().lower().rstrip(".")
    if not expected_dns:
        return False
    try:
        parsed = urllib.parse.urlsplit(url)
    except ValueError:
        return False
    actual_host = (parsed.hostname or "").strip().lower().rstrip(".")
    return parsed.scheme == "https" and actual_host == expected_dns


def _is_model_running(info: dict[str, Any]) -> bool:
    if info.get("running") is True:
        return True
    if str(info.get("state", "")).lower() == "running":
        return True
    if str(info.get("unit", "")).lower() == "active":
        return True
    if str(info.get("sub_state", "")).lower() == "running":
        return True
    return False


def _is_startable(info: dict[str, Any]) -> bool:
    """False when Omarchy already reports that a stopped model can't run (doesn't fit, failed, or errored)."""
    return (
        info.get("fits") is not False
        and str(info.get("unit") or "").strip().lower() != "failed"
        and not info.get("error")
    )


def _is_router_recipe(recipe: str, info: dict[str, Any]) -> bool:
    kind = str(info.get("kind") or "").strip().lower()
    return kind == "voice-router" or "voice-router" in recipe.lower()


def _is_text_model(recipe: str, info: dict[str, Any]) -> bool:
    if _is_router_recipe(recipe, info):
        return False
    kind = info.get("kind")
    if not kind:
        return True
    return str(kind).strip().lower() in {"text", "chat", "llm"}


def _is_voice_model(info: dict[str, Any]) -> bool:
    return str(info.get("kind") or "").strip().lower() == "voice"


def _extract_endpoint_url(info: dict[str, Any]) -> str | None:
    raw_url = info.get("base_url") or info.get("endpoint") or info.get("url")
    if isinstance(raw_url, str) and raw_url.strip():
        return _normalize_v1_url(raw_url)
    if port := info.get("port"):
        host = str(info.get("host") or "127.0.0.1")
        return f"http://{host}:{port}/v1"
    return None


def _cli_status_json() -> dict[str, Any] | None:
    omarchy_bin = shutil.which("omarchy")
    if not omarchy_bin:
        return None
    try:
        proc = subprocess.run(
            [omarchy_bin, "models", "status", "--json"],
            capture_output=True,
            text=True,
            timeout=4.0,
            check=False,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        parsed = json.loads(proc.stdout)
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def _load_local_status(
    *,
    status_data: dict[str, Any] | None = None,
    cli_loader: Callable[[], dict[str, Any] | None] | None = None,
) -> dict[str, Any] | None:
    if status_data is not None:
        return status_data
    state_status = _load_json(local_ai_state_dir() / "status.json")
    if state_status and isinstance(state_status.get("models"), dict) and state_status["models"]:
        return state_status
    loader = cli_loader or _cli_status_json
    cli_status = loader()
    if cli_status is not None:
        return cli_status
    return state_status


def _read_local_api_key(config_dir: Path) -> str | None:
    for env_name in ("OMARCHY_MODELS_API_KEY", "OMADIVE_OMARCHY_API_KEY"):
        val = os.environ.get(env_name)
        if val and val.strip():
            return val.strip()
    key = _read_text(config_dir / "key")
    return key or None


def discover_omarchy_text_model(
    preferred_model: str | None = None,
    *,
    include_stopped: bool = False,
    startable_only: bool = False,
    exact: bool = False,
    status_data: dict[str, Any] | None = None,
    network_data: dict[str, Any] | None = None,
    cli_loader: Callable[[], dict[str, Any] | None] | None = None,
) -> OmarchyModelEndpoint | None:
    """Locate an `omarchy models` text LLM (local active, verified Tailnet active, or optional stopped local).

    A `preferred_model` (recipe or model id) wins over any other model, running or not. If it isn't available, any
    other model is returned, or None with `exact=True`.
    """
    state_dir = local_ai_state_dir()
    config_dir = local_ai_config_dir()
    local_key = _read_local_api_key(config_dir)

    data = _load_local_status(status_data=status_data, cli_loader=cli_loader)
    local_active: dict[str, OmarchyModelEndpoint] = {}
    local_stopped: dict[str, OmarchyModelEndpoint] = {}
    last_recipe = data.get("last") if isinstance(data, dict) else None

    models = data.get("models") if isinstance(data, dict) else None
    if isinstance(models, dict):
        for raw_name, info in models.items():
            recipe = str(raw_name)
            if not isinstance(info, dict) or not _is_text_model(recipe, info):
                continue
            unit = str(info.get("unit") or "").strip().lower()
            if unit in {"installing", "removing"}:
                continue
            url = _extract_endpoint_url(info)
            if not url or not _is_safe_local_endpoint(url):
                continue
            running = _is_model_running(info)
            if startable_only and not running and not _is_startable(info):
                continue
            model_id = str(info.get("model") or info.get("id") or recipe)
            ep = OmarchyModelEndpoint(
                recipe=recipe,
                kind="text",
                endpoint=url,
                model_id=model_id,
                api_key=local_key,
                running=running,
                remote=False,
            )
            if running:
                local_active[recipe] = ep
            else:
                local_stopped[recipe] = ep

    pref = (preferred_model or "").strip()
    has_pref = bool(pref and pref.lower() != "auto")

    net = network_data if network_data is not None else _load_json(state_dir / "network.json")
    net_models = net.get("models") if isinstance(net, dict) else None
    remote_active: dict[str, OmarchyModelEndpoint] = {}
    if isinstance(net_models, dict):
        for raw_id, info in net_models.items():
            full_id = str(raw_id)
            if not isinstance(info, dict) or not _is_text_model(full_id, info):
                continue
            if not info.get("paired") or info.get("offline") or not _is_model_running(info):
                continue
            host = str(info.get("host") or "").strip()
            url = _extract_endpoint_url(info)
            if not url or not _is_verified_remote_endpoint(url, host, config_dir):
                continue
            remote_key = _read_text(config_dir / "remotes" / f"{host}.key") or None
            model_id = str(info.get("model") or info.get("id") or full_id)
            remote_active[full_id] = OmarchyModelEndpoint(
                recipe=full_id,
                kind="text",
                endpoint=url,
                model_id=model_id,
                api_key=remote_key,
                running=True,
                remote=True,
                host=host,
            )

    if has_pref or exact:
        candidates = [*local_active.values(), *remote_active.values()]
        if include_stopped:
            candidates += local_stopped.values()
        for match in (lambda ep: ep.recipe == pref, lambda ep: ep.model_id == pref):
            for ep in candidates:
                if match(ep):
                    return ep
        if exact:
            return None

    # 1. Running local text model
    if local_active:
        if isinstance(last_recipe, str) and last_recipe in local_active:
            return local_active[last_recipe]
        return next(iter(local_active.values()))

    # 2. Active verified paired Tailnet text model
    if remote_active:
        return next(iter(remote_active.values()))

    # 3. Installed-but-stopped local text model (can be auto-started via `omarchy models start <recipe>`)
    if include_stopped and local_stopped:
        if isinstance(last_recipe, str) and last_recipe in local_stopped:
            return local_stopped[last_recipe]
        return next(iter(local_stopped.values()))

    return None


def discover_omarchy_voice_model(
    *,
    only_recipe: str | None = None,
    include_stopped: bool = True,
    startable_only: bool = False,
    status_data: dict[str, Any] | None = None,
    network_data: dict[str, Any] | None = None,
    cli_loader: Callable[[], dict[str, Any] | None] | None = None,
) -> OmarchyModelEndpoint | None:
    """Locate an `omarchy models` voice model (`kind == 'voice'`) for STT/TTS.

    Priority matches `omarchy-voice`:
    1. Active local loopback voice model
    2. Active verified paired Tailnet HTTPS voice model
    3. Installed-but-stopped local voice model (when `include_stopped=True`)
    """
    state_dir = local_ai_state_dir()
    config_dir = local_ai_config_dir()
    local_key = _read_local_api_key(config_dir)

    local_active: list[OmarchyModelEndpoint] = []
    local_stopped: list[OmarchyModelEndpoint] = []

    data = _load_local_status(status_data=status_data, cli_loader=cli_loader)
    models = data.get("models") if isinstance(data, dict) else None
    if isinstance(models, dict):
        for raw_name, info in models.items():
            recipe = str(raw_name)
            if not isinstance(info, dict) or not _is_voice_model(info) or only_recipe not in (None, recipe):
                continue
            unit = str(info.get("unit") or "").strip().lower()
            if unit in {"installing", "removing"}:
                continue
            url = _extract_endpoint_url(info)
            if not url or not _is_safe_local_endpoint(url):
                continue
            running = _is_model_running(info)
            if startable_only and not running and not _is_startable(info):
                continue
            ep = OmarchyModelEndpoint(
                recipe=recipe,
                kind="voice",
                endpoint=url,
                model_id=str(info.get("model") or info.get("id") or recipe),
                api_key=local_key,
                running=running,
                remote=False,
            )
            if running:
                local_active.append(ep)
            else:
                local_stopped.append(ep)

    if local_active:
        return local_active[0]

    net = network_data if network_data is not None else _load_json(state_dir / "network.json")
    net_models = net.get("models") if isinstance(net, dict) else None
    if isinstance(net_models, dict):
        for raw_id, info in net_models.items():
            full_id = str(raw_id)
            if not isinstance(info, dict) or not _is_voice_model(info) or only_recipe not in (None, full_id):
                continue
            if not info.get("paired") or info.get("offline") or not _is_model_running(info):
                continue
            host = str(info.get("host") or "").strip()
            url = _extract_endpoint_url(info)
            if not url or not _is_verified_remote_endpoint(url, host, config_dir):
                continue
            remote_key = _read_text(config_dir / "remotes" / f"{host}.key") or None
            return OmarchyModelEndpoint(
                recipe=full_id,
                kind="voice",
                endpoint=url,
                model_id=str(info.get("model") or info.get("id") or full_id),
                api_key=remote_key,
                running=True,
                remote=True,
                host=host,
            )

    if include_stopped and local_stopped:
        return local_stopped[0]
    return None


def ensure_omarchy_model_running(
    ep: OmarchyModelEndpoint,
    *,
    timeout: float = MODEL_START_TIMEOUT_SECONDS,
) -> OmarchyModelEndpoint:
    """Ensure a discovered `omarchy models` endpoint is active, starting a stopped local unit on demand."""
    if ep.running:
        return ep
    if ep.remote:
        raise RuntimeError(f"Remote Omarchy {ep.kind} model '{ep.recipe}' is not active.")

    if models_bin := (shutil.which("omarchy-models") or shutil.which("omarchy-local-ai")):
        cmd = [models_bin, "start", ep.recipe]
    elif omarchy_bin := shutil.which("omarchy"):
        cmd = [omarchy_bin, "models", "start", ep.recipe]
    else:
        raise RuntimeError(
            f"Omarchy {ep.kind} model '{ep.recipe}' is stopped and `omarchy` / `omarchy-models` is not on PATH."
        )

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(
            f"Omarchy {ep.kind} model '{ep.recipe}' did not start within {timeout:.0f}s."
        ) from exc
    if proc.returncode != 0:
        msg_lines = (proc.stderr or proc.stdout).strip().splitlines()
        detail = msg_lines[-1] if msg_lines else f"exit {proc.returncode}"
        raise RuntimeError(f"Failed to start Omarchy {ep.kind} model '{ep.recipe}': {detail}")

    status = _cli_status_json()
    refreshed = (
        discover_omarchy_voice_model(only_recipe=ep.recipe, include_stopped=False, status_data=status, network_data={})
        if ep.kind == "voice"
        else discover_omarchy_text_model(
            ep.recipe, include_stopped=False, exact=True, status_data=status, network_data={}
        )
    )
    if refreshed is None or not refreshed.running or refreshed.remote or refreshed.recipe != ep.recipe:
        raise RuntimeError(f"Omarchy {ep.kind} model '{ep.recipe}' did not become active after start.")
    return refreshed


def recover_omarchy_endpoint(ep: OmarchyModelEndpoint) -> OmarchyModelEndpoint:
    """Blocking: find a model again after its server went away, restarting it when it is local and stopped.

    Only ever returns the same model, so a command never silently moves to another model or machine.
    """
    # Ask Omarchy directly for local models: status.json may not have caught up with a crash yet.
    # Isolate local vs remote discovery so a same-named model on another machine never shadows or replaces it.
    status: dict[str, Any] | None = {} if ep.remote else _cli_status_json()
    network: dict[str, Any] | None = None if ep.remote else {}
    found = (
        discover_omarchy_voice_model(only_recipe=ep.recipe, status_data=status, network_data=network)
        if ep.kind == "voice"
        else discover_omarchy_text_model(
            ep.recipe, include_stopped=True, exact=True, status_data=status, network_data=network
        )
    )
    if found is None or (found.remote, found.host, found.recipe) != (ep.remote, ep.host, ep.recipe):
        raise RuntimeError(
            f"Omarchy {ep.kind} model '{ep.recipe}' is no longer available. "
            "Start it again, or pick another one with `omadive provider auto`."
        )
    return ensure_omarchy_model_running(found)


def is_ollama_reachable(base_url: str = "http://127.0.0.1:11434/v1", *, timeout: float = 0.35) -> bool:
    """Quick non-intrusive TCP probe to check whether a local Ollama server is listening."""
    try:
        parsed = urllib.parse.urlsplit(base_url)
    except ValueError:
        return False
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False
