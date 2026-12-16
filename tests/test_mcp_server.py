"""End-to-end MCP protocol tests using in-memory client/server streams."""

from __future__ import annotations

import asyncio
import contextlib
import json
from pathlib import Path
from typing import Any

import pytest
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

from omadive.audit import AuditLogger, read_audit_history
from omadive.mcp_server import create_mcp_http_app, create_mcp_server
from omadive.tools import create_default_registry
from omadive.tools import hyprland as hypr_mod


def test_mcp_http_app_builds_cleanly() -> None:
    app = create_mcp_http_app(path="/mcp")
    assert any(getattr(r, "path", None) == "/mcp" for r in app.routes)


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
