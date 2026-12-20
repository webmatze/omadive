"""End-to-end MCP protocol tests using in-memory client/server streams."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import socket
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from mcp.client.session import ClientSession
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client
from mcp.shared.memory import create_client_server_memory_streams

from omadive.audit import AuditLogger, read_audit_history
from omadive.cli import build_parser, main as cli_main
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
    # Weak or missing tokens fail closed
    with pytest.raises(ValueError, match="strong Bearer auth token"):
        create_mcp_http_app(auth_token="too-short")
    with pytest.raises(ValueError, match="strong Bearer auth token"):
        create_mcp_http_app(auth_token="a" * 32 + " bad-space")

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

    # Partial TLS args fail closed
    cert = tmp_path / "cert.pem"
    key = tmp_path / "key.pem"
    cert.write_text("dummy-cert", encoding="utf-8")
    key.write_text("dummy-key", encoding="utf-8")
    with pytest.raises(ValueError, match="provided together"):
        validate_http_listener_security(host="0.0.0.0", tls_certfile=cert)

    # Non-loopback with cert + key succeeds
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
async def test_mcp_http_asgi_auth_origin_and_host_gates() -> None:
    app = create_mcp_http_app(
        path="/mcp",
        auth_token=TEST_BEARER_TOKEN,
        host="127.0.0.1",
    )

    # 1. Missing Authorization header -> 401 with WWW-Authenticate
    status, headers, body = await _call_asgi_http(
        app,
        headers=[(b"host", b"127.0.0.1:8765")],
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

    # 3. Wrong Bearer token -> 403
    status, _, body = await _call_asgi_http(
        app,
        headers=[
            (b"host", b"127.0.0.1:8765"),
            (b"authorization", b"Bearer wrong-token-0123456789abcdef0123456789abcdef"),
        ],
    )
    assert status == 403
    assert json.loads(body)["error"] == "invalid_token"

    # 4. Cross-origin request rejected even with valid Bearer token -> 403
    status, _, body = await _call_asgi_http(
        app,
        headers=[
            (b"host", b"127.0.0.1:8765"),
            (b"origin", b"https://evil.example"),
            (b"authorization", f"Bearer {TEST_BEARER_TOKEN}".encode("utf-8")),
        ],
    )
    assert status == 403
    assert json.loads(body)["error"] == "forbidden_origin"

    # 5. DNS-rebinding Host header rejected even with valid Bearer token -> 403
    status, _, body = await _call_asgi_http(
        app,
        headers=[
            (b"host", b"evil-rebind.example:8765"),
            (b"authorization", f"Bearer {TEST_BEARER_TOKEN}".encode("utf-8")),
        ],
    )
    assert status == 403
    assert json.loads(body)["error"] == "forbidden_host"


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
    assert "strong Bearer auth token" in capsys.readouterr().err

    # Non-loopback without TLS returns exit code 2 even with valid token
    monkeypatch.setenv(MCP_HTTP_AUTH_TOKEN_ENV, TEST_BEARER_TOKEN)
    rc = cli_main(["mcp", "--transport", "http", "--host", "0.0.0.0"])
    assert rc == 2
    assert "Refusing to bind non-loopback" in capsys.readouterr().err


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

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    registry = create_default_registry()
    app = create_mcp_http_app(
        registry,
        auth_token=TEST_BEARER_TOKEN,
        http_scope="read",
        host="127.0.0.1",
        path="/mcp",
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    server_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)

    try:
        url = f"http://127.0.0.1:{port}/mcp"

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

                    # Mutating tool is rejected by scope authorization and never dispatches hyprctl
                    before_count = len(dispatched)
                    mut_res = await session.call_tool("switch_workspace", {"target": "2"})
                    assert mut_res.is_error
                    assert mut_res.structured_content is not None
                    assert "not authorized" in mut_res.structured_content["error"].lower()
                    assert len(dispatched) == before_count
    finally:
        server.should_exit = True
        await server_task


@pytest.mark.asyncio
async def test_mcp_http_control_scope_allows_safe_mutations_but_blocks_destructive(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dispatched: list[list[str]] = []

    async def fake_run(cmd: list[str], **_kwargs: Any) -> tuple[int, str, str]:
        dispatched.append(cmd)
        return 0, "ok", ""

    monkeypatch.setattr(hypr_mod, "run_subprocess", fake_run)

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    app = create_mcp_http_app(
        create_default_registry(),
        auth_token=TEST_BEARER_TOKEN,
        http_scope="control",
        host="127.0.0.1",
        path="/mcp",
    )
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    server_task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)

    try:
        url = f"http://127.0.0.1:{port}/mcp"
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

                    # Destructive tools remain denied unless explicitly opted in
                    dest_res = await session.call_tool("close_window", {})
                    assert dest_res.is_error
                    assert dest_res.structured_content is not None
                    assert "not authorized" in dest_res.structured_content["error"].lower()
    finally:
        server.should_exit = True
        await server_task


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
