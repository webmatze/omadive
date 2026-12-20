"""End-to-end MCP protocol tests using in-memory client/server streams."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import ssl
import subprocess
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import httpx2
import pytest
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.shared.memory import create_client_server_memory_streams

from omadive.audit import AuditLogger, read_audit_history
from omadive.cli import build_parser, main as cli_main
from omadive.config import OmadiveConfig, SafetyConfig
from omadive.mcp_server import (
    MCP_HTTP_AUTH_TOKEN_ENV,
    create_mcp_http_app,
    create_mcp_server,
    is_loopback_host,
    load_auth_token,
    validate_http_listener_security,
)
from omadive.tools import ToolRisk, create_default_registry
from omadive.tools import hyprland as hypr_mod

TEST_BEARER_TOKEN = "omadive-test-token-0123456789abcdef0123456789abcdef"


@contextlib.asynccontextmanager
async def _serve_asgi_app(
    app: Any,
    *,
    host: str = "127.0.0.1",
    ssl_certfile: str | None = None,
    ssl_keyfile: str | None = None,
) -> AsyncIterator[str]:
    """Bind an ephemeral loopback socket race-free and serve *app* with a bounded startup wait."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, 0))
    sock.listen(16)
    port = sock.getsockname()[1]

    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="error",
        ssl_certfile=ssl_certfile,
        ssl_keyfile=ssl_keyfile,
    )
    server = uvicorn.Server(config)
    server_task = asyncio.create_task(server.serve(sockets=[sock]))
    deadline = time.monotonic() + 5.0
    try:
        while not server.started:
            if server_task.done():
                exc = server_task.exception()
                raise RuntimeError(f"uvicorn server exited before startup: {exc!r}")
            if time.monotonic() > deadline:
                raise TimeoutError("Timed out waiting for uvicorn test server to start.")
            await asyncio.sleep(0.02)
        scheme = "https" if ssl_certfile else "http"
        yield f"{scheme}://{host}:{port}/mcp"
    finally:
        server.should_exit = True
        with contextlib.suppress(asyncio.TimeoutError):
            await asyncio.wait_for(server_task, timeout=5.0)
        sock.close()


async def _call_asgi_http(
    app: Any,
    *,
    method: str = "POST",
    path: str = "/mcp",
    headers: list[tuple[bytes, bytes]] | None = None,
    body: bytes = b"{}",
) -> tuple[int, dict[str, str], bytes]:
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": method,
        "scheme": "http",
        "path": path,
        "raw_path": path.encode("ascii"),
        "query_string": b"",
        "headers": list(headers or ()),
        "client": ("127.0.0.1", 55555),
        "server": ("127.0.0.1", 8765),
    }
    received = False
    status_code = 0
    resp_headers: dict[str, str] = {}
    chunks: list[bytes] = []

    async def receive() -> dict[str, Any]:
        nonlocal received
        if not received:
            received = True
            return {"type": "http.request", "body": body, "more_body": False}
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        nonlocal status_code
        if message["type"] == "http.response.start":
            status_code = int(message["status"])
            for k, v in message.get("headers") or ():
                resp_headers[k.decode("latin-1").lower()] = v.decode("latin-1")
        elif message["type"] == "http.response.body":
            chunks.append(bytes(message.get("body") or b""))

    await app(scope, receive, send)
    return status_code, resp_headers, b"".join(chunks)


def test_mcp_http_app_builds_cleanly() -> None:
    app = create_mcp_http_app(path="/mcp", auth_token=TEST_BEARER_TOKEN)
    assert any(getattr(r, "path", None) == "/mcp" for r in app.routes)


def test_mcp_http_requires_strong_token_and_tls_for_non_loopback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Weak, low-entropy, non-ASCII, or whitespace tokens fail closed
    with pytest.raises(ValueError, match="printable-ASCII Bearer auth token"):
        create_mcp_http_app(auth_token="too-short")
    with pytest.raises(ValueError, match="printable-ASCII Bearer auth token"):
        create_mcp_http_app(auth_token="a" * 32)
    with pytest.raises(ValueError, match="printable-ASCII Bearer auth token"):
        create_mcp_http_app(auth_token="ä" + "0123456789abcdef0123456789abcdef")
    with pytest.raises(ValueError, match="printable-ASCII Bearer auth token"):
        create_mcp_http_app(auth_token="0123456789abcdef0123456789abcdef bad")

    # Token file permissions check (must be owner-only 0600)
    token_file = tmp_path / "mcp.token"
    token_file.write_text(TEST_BEARER_TOKEN + "\n", encoding="utf-8")
    os.chmod(token_file, 0o644)
    with pytest.raises(ValueError, match="group/world-accessible"):
        load_auth_token(auth_token_file=token_file)
    os.chmod(token_file, 0o600)
    assert load_auth_token(auth_token_file=token_file) == TEST_BEARER_TOKEN

    # Env var loading
    monkeypatch.setenv(MCP_HTTP_AUTH_TOKEN_ENV, TEST_BEARER_TOKEN)
    assert load_auth_token() == TEST_BEARER_TOKEN

    # Loopback host detection
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("127.0.0.2")
    assert is_loopback_host("::1")
    assert is_loopback_host("[::1]")
    assert is_loopback_host("localhost")
    assert not is_loopback_host("0.0.0.0")
    assert not is_loopback_host("::")
    assert not is_loopback_host("192.168.1.50")
    assert not is_loopback_host("100.64.0.1")

    # Loopback works without TLS; non-loopback fails closed without TLS
    assert validate_http_listener_security(host="127.0.0.1") == (None, None)
    for remote_host in ("0.0.0.0", "::", "192.168.1.50", "tailnet.example"):
        with pytest.raises(ValueError, match="Refusing to bind non-loopback"):
            validate_http_listener_security(host=remote_host)

    # Partial TLS args and loose private key perms fail closed
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    cert.write_text("dummy-cert", encoding="utf-8")
    key.write_text("dummy-key", encoding="utf-8")
    os.chmod(key, 0o644)
    with pytest.raises(ValueError, match="provided together"):
        validate_http_listener_security(host="0.0.0.0", tls_certfile=cert)
    with pytest.raises(ValueError, match="group/world-accessible"):
        validate_http_listener_security(host="0.0.0.0", tls_certfile=cert, tls_keyfile=key)

    # Non-loopback with cert + 0600 key succeeds
    os.chmod(key, 0o600)
    assert validate_http_listener_security(
        host="0.0.0.0",
        tls_certfile=cert,
        tls_keyfile=key,
    ) == (str(cert), str(key))

    # Read scope cannot be combined with --allow-destructive
    with pytest.raises(ValueError, match="--allow-destructive"):
        create_mcp_http_app(
            auth_token=TEST_BEARER_TOKEN,
            http_scope="read",
            allow_destructive=True,
        )


@pytest.mark.asyncio
async def test_mcp_http_asgi_auth_origin_host_and_audit_gates(tmp_path: Path) -> None:
    audit_path = tmp_path / "auth_audit.jsonl"
    audit_logger = AuditLogger(audit_path, enabled=True)
    app = create_mcp_http_app(
        path="/mcp",
        auth_token=TEST_BEARER_TOKEN,
        host="127.0.0.2",
        allowed_hosts={"mcp.local"},
        audit_logger=audit_logger,
    )

    # 1. Missing Authorization header -> 401 with WWW-Authenticate
    status, headers, body = await _call_asgi_http(
        app,
        headers=[(b"host", b"127.0.0.2:8765")],
    )
    assert status == 401
    assert "bearer" in headers.get("www-authenticate", "").lower()
    assert json.loads(body)["error"] == "authentication_required"

    # 2. Non-Bearer Authorization header -> 401
    status, _, _ = await _call_asgi_http(
        app,
        headers=[
            (b"host", b"127.0.0.1:8765"),
            (b"authorization", b"Basic dXNlcjpwYXNz"),
        ],
    )
    assert status == 401

    # 3. Wrong Bearer token -> 401 with WWW-Authenticate (RFC 6750)
    bad_token = "wrong-token-0123456789abcdef0123456789abcdef"
    status, headers, body = await _call_asgi_http(
        app,
        headers=[
            (b"host", b"127.0.0.1:8765"),
            (b"authorization", f"Bearer {bad_token}".encode("ascii")),
        ],
    )
    assert status == 401
    assert 'error="invalid_token"' in headers.get("www-authenticate", "")
    assert json.loads(body)["error"] == "invalid_token"

    # 4. Any Origin header (including same-origin) rejected even with valid Bearer token -> 403
    for origin in (b"https://evil.example", b"http://127.0.0.2:8765"):
        status, _, body = await _call_asgi_http(
            app,
            headers=[
                (b"host", b"127.0.0.2:8765"),
                (b"origin", origin),
                (b"authorization", f"Bearer {TEST_BEARER_TOKEN}".encode("ascii")),
            ],
        )
        assert status == 403
        assert json.loads(body)["error"] == "forbidden_origin"

    # 5. DNS-rebinding Host header rejected even with valid Bearer token -> 403
    status, _, body = await _call_asgi_http(
        app,
        headers=[
            (b"host", b"evil-rebind.example:8765"),
            (b"authorization", f"Bearer {TEST_BEARER_TOKEN}".encode("ascii")),
        ],
    )
    assert status == 403
    assert json.loads(body)["error"] == "forbidden_host"

    # 6. Explicit --allowed-host passes the Host gate (and gets 401 without token, not 403)
    status, _, body = await _call_asgi_http(
        app,
        headers=[(b"host", b"mcp.local:8765")],
    )
    assert status == 401
    assert json.loads(body)["error"] == "authentication_required"

    # 7. Non-loopback app skips loopback Host restriction (401 without token, not 403)
    remote_app = create_mcp_http_app(
        path="/mcp",
        auth_token=TEST_BEARER_TOKEN,
        host="0.0.0.0",
    )
    status, _, body = await _call_asgi_http(
        remote_app,
        headers=[(b"host", b"desktop.tailnet.ts.net:8765")],
    )
    assert status == 401
    assert json.loads(body)["error"] == "authentication_required"

    # 8. Auth rejections are recorded in the audit log without leaking presented tokens
    entries = read_audit_history(audit_path, limit=20)
    assert len(entries) >= 6
    assert all(e["source"] == "mcp_http_auth" and e["ok"] is False for e in entries)
    raw_audit = audit_path.read_text(encoding="utf-8")
    assert bad_token not in raw_audit
    assert TEST_BEARER_TOKEN not in raw_audit


def test_mcp_cli_defaults_to_stdio_and_fails_closed_for_insecure_http(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    parser = build_parser()
    parsed = parser.parse_args(["mcp"])
    assert parsed.transport == "stdio"
    assert parsed.http_scope == "read"

    # Missing token for HTTP transport returns exit code 2
    monkeypatch.delenv(MCP_HTTP_AUTH_TOKEN_ENV, raising=False)
    rc = cli_main(["mcp", "--transport", "http"])
    assert rc == 2
    assert "printable-ASCII Bearer auth token" in capsys.readouterr().err

    # Non-loopback without TLS returns exit code 2 even with valid token
    monkeypatch.setenv(MCP_HTTP_AUTH_TOKEN_ENV, TEST_BEARER_TOKEN)
    rc = cli_main(["mcp", "--transport", "http", "--host", "0.0.0.0"])
    assert rc == 2
    assert "Refusing to bind non-loopback" in capsys.readouterr().err

    # safety.mode = "permissive" does NOT grant allow_destructive over HTTP without --allow-destructive
    captured: dict[str, Any] = {}

    async def fake_run_mcp_http(**kwargs: Any) -> None:
        captured.update(kwargs)

    permissive_cfg = OmadiveConfig(safety=SafetyConfig(mode="permissive", confirm_tools=["type_text"]))
    monkeypatch.setattr("omadive.cli.load_config", lambda *_a, **_kw: permissive_cfg)
    monkeypatch.setattr("omadive.mcp_server.run_mcp_http", fake_run_mcp_http)

    rc = cli_main(["mcp", "--transport", "http", "--http-scope", "control"])
    assert rc == 0
    assert captured["allow_destructive"] is False
    assert "type_text" in captured["blocked_tools"]

    captured.clear()
    rc = cli_main(["mcp", "--transport", "http", "--http-scope", "control", "--allow-destructive"])
    assert rc == 0
    assert captured["allow_destructive"] is True
    assert captured["blocked_tools"] == set()


@pytest.mark.asyncio
async def test_mcp_http_end_to_end_authenticated_scope_enforcement(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[list[str]] = []

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        dispatched.append(cmd)
        if cmd[:2] == ["hyprctl", "-j"]:
            if cmd[2] == "workspaces":
                return 0, json.dumps([{"id": 1, "name": "1", "monitor": "DP-1", "windows": 1}]), ""
            if cmd[2] == "activeworkspace":
                return 0, json.dumps({"id": 1, "name": "1"}), ""
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    registry = create_default_registry()
    app = create_mcp_http_app(
        registry,
        auth_token=TEST_BEARER_TOKEN,
        http_scope="read",
        host="127.0.0.1",
        path="/mcp",
    )

    async with _serve_asgi_app(app) as url:
        # Unauthenticated HTTP client is blocked with 401 before touching MCP
        async with create_mcp_http_client() as raw_client:
            unauth = await raw_client.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
            assert unauth.status_code == 401
            assert not dispatched

        # Authenticated read-only client sees ONLY READ tools and cannot run mutations
        async with create_mcp_http_client(
            headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"}
        ) as authed_http:
            async with streamable_http_client(url, http_client=authed_http) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    tools_res = await session.list_tools()
                    listed_names = {t.name for t in tools_res.tools}
                    expected_read_names = {
                        spec.name for spec in registry.list_specs() if spec.risk == ToolRisk.READ
                    }
                    assert listed_names == expected_read_names
                    assert "switch_workspace" not in listed_names

                    # Read tool succeeds
                    ws_res = await session.call_tool("list_workspaces", {})
                    assert not ws_res.is_error
                    assert ws_res.structured_content is not None
                    assert ws_res.structured_content["ok"] is True

                    # Unknown tool reports unknown (not masked as authorization error)
                    unk_res = await session.call_tool("definitely_nonexistent_tool", {})
                    assert unk_res.is_error
                    assert unk_res.structured_content is not None
                    assert "unknown tool" in unk_res.structured_content["error"].lower()

                    # Mutating tool is rejected by scope authorization and never dispatches hyprctl
                    before_count = len(dispatched)
                    mut_res = await session.call_tool("switch_workspace", {"target": "2"})
                    assert mut_res.is_error
                    assert mut_res.structured_content is not None
                    assert "not authorized" in mut_res.structured_content["error"].lower()
                    assert len(dispatched) == before_count


@pytest.mark.asyncio
async def test_mcp_http_control_scope_and_destructive_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[list[str]] = []

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        dispatched.append(cmd)
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    # 1. control without allow_destructive: allows ACTION, rejects DESTRUCTIVE with accurate hint
    app_control = create_mcp_http_app(
        create_default_registry(),
        auth_token=TEST_BEARER_TOKEN,
        http_scope="control",
        host="127.0.0.1",
        path="/mcp",
    )
    async with _serve_asgi_app(app_control) as url:
        async with create_mcp_http_client(
            headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"}
        ) as authed_http:
            async with streamable_http_client(url, http_client=authed_http) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    ok_res = await session.call_tool("switch_workspace", {"target": "3"})
                    assert not ok_res.is_error
                    assert ["hyprctl", "dispatch", 'hl.dsp.focus({ workspace = "3" })'] in dispatched

                    dest_res = await session.call_tool("close_window", {})
                    assert dest_res.is_error
                    assert dest_res.structured_content is not None
                    err = dest_res.structured_content["error"]
                    assert "not authorized" in err.lower()
                    assert "--allow-destructive" in err

    # 2. control WITH allow_destructive=True: allows DESTRUCTIVE
    app_destructive = create_mcp_http_app(
        create_default_registry(),
        auth_token=TEST_BEARER_TOKEN,
        http_scope="control",
        allow_destructive=True,
        host="127.0.0.1",
        path="/mcp",
    )
    async with _serve_asgi_app(app_destructive) as url:
        async with create_mcp_http_client(
            headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"}
        ) as authed_http:
            async with streamable_http_client(url, http_client=authed_http) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    dest_ok = await session.call_tool("close_window", {})
                    assert not dest_ok.is_error
                    assert ["hyprctl", "dispatch", "hl.dsp.window.close()"] in dispatched


@pytest.mark.asyncio
@pytest.mark.skipif(shutil.which("openssl") is None, reason="openssl CLI not installed")
async def test_mcp_http_real_tls_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cert_path = tmp_path / "server.crt"
    key_path = tmp_path / "server.key"
    subprocess.run(
        [
            "openssl",
            "req",
            "-x509",
            "-newkey",
            "rsa:2048",
            "-nodes",
            "-keyout",
            str(key_path),
            "-out",
            str(cert_path),
            "-days",
            "1",
            "-subj",
            "/CN=127.0.0.1",
            "-addext",
            "subjectAltName=IP:127.0.0.1",
        ],
        check=True,
        capture_output=True,
    )
    os.chmod(key_path, 0o600)

    # Confirm non-loopback validation accepts the real cert/key pair
    assert validate_http_listener_security(
        host="0.0.0.0",
        tls_certfile=cert_path,
        tls_keyfile=key_path,
    ) == (str(cert_path), str(key_path))

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        if cmd[:2] == ["hyprctl", "-j"] and cmd[2] == "workspaces":
            return 0, json.dumps([{"id": 1, "name": "1", "monitor": "DP-1", "windows": 0}]), ""
        if cmd[:2] == ["hyprctl", "-j"] and cmd[2] == "activeworkspace":
            return 0, json.dumps({"id": 1, "name": "1"}), ""
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    app = create_mcp_http_app(
        create_default_registry(),
        auth_token=TEST_BEARER_TOKEN,
        http_scope="read",
        host="127.0.0.1",
        path="/mcp",
    )
    ssl_ctx = ssl.create_default_context(cafile=str(cert_path))

    async with _serve_asgi_app(
        app,
        host="127.0.0.1",
        ssl_certfile=str(cert_path),
        ssl_keyfile=str(key_path),
    ) as url:
        assert url.startswith("https://")
        async with httpx2.AsyncClient(verify=ssl_ctx) as raw_https:
            unauth = await raw_https.post(url, json={"jsonrpc": "2.0", "id": 1, "method": "initialize"})
            assert unauth.status_code == 401

        async with httpx2.AsyncClient(
            headers={"Authorization": f"Bearer {TEST_BEARER_TOKEN}"},
            verify=ssl_ctx,
        ) as authed_https:
            async with streamable_http_client(url, http_client=authed_https) as streams:
                read_stream, write_stream = streams[0], streams[1]
                async with ClientSession(read_stream, write_stream) as session:
                    await session.initialize()
                    ws_res = await session.call_tool("list_workspaces", {})
                    assert not ws_res.is_error
                    assert ws_res.structured_content is not None
                    assert ws_res.structured_content["ok"] is True


@pytest.mark.asyncio
async def test_mcp_server_end_to_end_tools_and_resources(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[list[str]] = []

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        dispatched.append(cmd)
        if cmd[:2] == ["hyprctl", "-j"]:
            if cmd[2] == "workspaces":
                return 0, json.dumps([{"id": 1, "name": "1", "monitor": "DP-1", "windows": 2}]), ""
            if cmd[2] == "activeworkspace":
                return 0, json.dumps({"id": 1, "name": "1"}), ""
            if cmd[2] == "clients":
                return 0, json.dumps([]), ""
            if cmd[2] == "monitors":
                return 0, json.dumps([]), ""
            if cmd[2] == "activewindow":
                return 0, json.dumps({}), ""
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    audit_path = tmp_path / "mcp_history.jsonl"
    audit_logger = AuditLogger(audit_path, enabled=True)
    registry = create_default_registry()
    server = create_mcp_server(
        registry,
        blocked_tools={"type_text"},
        audit_logger=audit_logger,
    )

    async with create_client_server_memory_streams() as (client_streams, server_streams):
        client_read, client_write = client_streams
        server_read, server_write = server_streams

        server_task = asyncio.create_task(
            server.run(server_read, server_write, server.create_initialization_options())
        )
        try:
            async with ClientSession(client_read, client_write) as session:
                init_res = await session.initialize()
                assert init_res.server_info.name == "omadive"

                # 1. Every registered tool is exposed via MCP
                tools_res = await session.list_tools()
                tool_names = {t.name for t in tools_res.tools}
                assert tool_names == set(registry.names())
                assert "move_window_to_workspace" in tool_names
                assert "resize_window" in tool_names

                # 2. Tool invocation executes through ToolRegistry and is audited
                call_res = await session.call_tool("switch_workspace", {"target": "4"})
                assert not call_res.is_error
                assert call_res.structured_content is not None
                assert call_res.structured_content["ok"] is True
                assert ["hyprctl", "dispatch", 'hl.dsp.focus({ workspace = "4" })'] in dispatched

                # 3. Destructive tools and confirm_tools are blocked over MCP by default
                dest_res = await session.call_tool("close_window", {})
                assert dest_res.is_error
                assert dest_res.structured_content is not None
                assert "blocked" in dest_res.structured_content["error"].lower()

                blocked_res = await session.call_tool("type_text", {"text": "super-secret-password"})
                assert blocked_res.is_error
                assert blocked_res.structured_content is not None
                assert "confirm_tools" in blocked_res.structured_content["error"]

                entries = read_audit_history(audit_path, limit=10)
                assert len(entries) == 3
                assert entries[0]["source"] == "mcp"
                assert entries[0]["actions"][0]["tool"] == "switch_workspace"
                assert entries[1]["ok"] is False
                # Sensitive input arguments must be redacted in audit history
                assert "super-secret-password" not in entries[2]["command"]
                assert "<redacted:" in entries[2]["command"]

                # 4. Resources list & live read work over MCP
                resources_res = await session.list_resources()
                uris = {str(r.uri) for r in resources_res.resources}
                assert "omadive://state/desktop" in uris
                assert "omadive://state/workspaces" in uris

                read_res = await session.read_resource("omadive://state/workspaces")
                parsed = json.loads(read_res.contents[0].text)
                assert parsed["active_workspace_id"] == 1
        finally:
            server_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await server_task
