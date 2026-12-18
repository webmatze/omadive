"""MCP (Model Context Protocol) server exposing all Omadive desktop tools & state resources.

Supports both:
- stdio transport (`omadive mcp`) for Claude Code, Gemini CLI, Antigravity, Cursor, etc.
- streamable-http transport (`omadive mcp --transport http --port 8765`) for local/remote HTTP clients.
"""

from __future__ import annotations

import base64
import contextlib
import json
import time
from collections.abc import AsyncIterator
from typing import Any

import mcp.types as types
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.routing import Mount
from starlette.types import Receive, Scope, Send

from omadive import __version__
from omadive.audit import AuditLogger
from omadive.tools import ToolRegistry, ToolRisk, create_default_registry

RESOURCES: list[tuple[str, str, str, str]] = [
    (
        "omadive://state/desktop",
        "desktop_state",
        "Full live Hyprland desktop snapshot (active window, open windows, workspaces, monitors).",
        "get_desktop_state",
    ),
    (
        "omadive://state/windows",
        "open_windows",
        "All currently open Hyprland windows.",
        "list_windows",
    ),
    (
        "omadive://state/workspaces",
        "workspaces",
        "All Hyprland workspaces and the active workspace.",
        "list_workspaces",
    ),
]


def _tool_annotations(risk: ToolRisk) -> types.ToolAnnotations:
    return types.ToolAnnotations(
        readOnlyHint=(risk == ToolRisk.READ),
        destructiveHint=(risk == ToolRisk.DESTRUCTIVE),
        openWorldHint=False,
    )


_REDACTED_ARG_TOOLS: dict[str, set[str]] = {
    "type_text": {"text"},
    "set_clipboard": {"text"},
}


def _redact_audit_args(tool_name: str, args: dict[str, Any]) -> dict[str, Any]:
    sensitive_keys = _REDACTED_ARG_TOOLS.get(tool_name)
    if not sensitive_keys:
        return args
    redacted: dict[str, Any] = {}
    for k, v in args.items():
        if k in sensitive_keys and isinstance(v, str):
            redacted[k] = f"<redacted: {len(v)} chars>"
        else:
            redacted[k] = v
    return redacted


def create_mcp_server(
    registry: ToolRegistry | None = None,
    *,
    dry_run: bool = False,
    allow_destructive: bool = False,
    blocked_tools: set[str] | None = None,
    audit_logger: AuditLogger | None = None,
) -> Server[Any]:
    """Build an MCP Server dynamically backed by the canonical ToolRegistry."""
    reg = registry or create_default_registry()
    blocked_set = set(blocked_tools or ())

    async def handle_list_tools(
        _ctx: Any,
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListToolsResult:
        mcp_tools = [
            types.Tool(
                name=spec.name,
                description=spec.description,
                input_schema=spec.parameters,
                annotations=_tool_annotations(spec.risk),
            )
            for spec in reg.list_specs()
        ]
        return types.ListToolsResult(tools=mcp_tools)

    async def handle_call_tool(
        _ctx: Any,
        params: types.CallToolRequestParams,
    ) -> types.CallToolResult:
        started = time.monotonic()
        args = dict(params.arguments or {})
        res_image_bytes: bytes | None = None
        res_image_mime = "image/jpeg"
        if params.name in blocked_set and not dry_run:
            payload: dict[str, Any] = {
                "ok": False,
                "tool": params.name,
                "error": (
                    f"Tool '{params.name}' is blocked over MCP by safety.confirm_tools policy. "
                    "Pass --allow-destructive or set safety.mode = 'permissive' to allow it."
                ),
            }
            res_ok = False
            res_error: str | None = payload["error"]
        else:
            res = await reg.execute(
                params.name,
                args,
                dry_run=dry_run,
                allow_destructive=allow_destructive,
            )
            payload = res.to_dict()
            res_ok = res.ok
            res_error = res.error
            res_image_bytes = res.image_bytes
            res_image_mime = res.image_mime_type
        if audit_logger is not None:
            safe_args = _redact_audit_args(params.name, args)
            audit_logger.record(
                source="mcp",
                provider="mcp",
                model="client",
                command=f"{params.name}({json.dumps(safe_args, ensure_ascii=False)})",
                actions=[payload],
                ok=res_ok,
                error=res_error,
                duration_ms=int((time.monotonic() - started) * 1000),
            )
        content_items: list[Any] = [
            types.TextContent(
                type="text",
                text=json.dumps(payload, ensure_ascii=False, indent=2),
            )
        ]
        if res_image_bytes:
            content_items.append(
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(res_image_bytes).decode("ascii"),
                    mimeType=res_image_mime,
                )
            )
        return types.CallToolResult(
            content=content_items,
            structured_content=payload,
            is_error=not res_ok,
        )

    async def handle_list_resources(
        _ctx: Any,
        _params: types.PaginatedRequestParams | None,
    ) -> types.ListResourcesResult:
        return types.ListResourcesResult(
            resources=[
                types.Resource(
                    uri=uri,
                    name=name,
                    description=desc,
                    mime_type="application/json",
                )
                for uri, name, desc, _ in RESOURCES
            ]
        )

    async def handle_read_resource(
        _ctx: Any,
        params: types.ReadResourceRequestParams,
    ) -> types.ReadResourceResult:
        uri = str(params.uri)
        tool_map = {res_uri: tool_name for res_uri, _, _, tool_name in RESOURCES}
        tool_name = tool_map.get(uri)
        if not tool_name:
            raise ValueError(f"Unknown Omadive resource URI: {uri}")
        res = await reg.execute(tool_name)
        text = json.dumps(res.result if res.ok else res.to_dict(), ensure_ascii=False, indent=2)
        return types.ReadResourceResult(
            contents=[
                types.TextResourceContents(
                    uri=uri,
                    mime_type="application/json",
                    text=text,
                )
            ]
        )

    return Server(
        "omadive",
        version=__version__,
        instructions=(
            "Omadive provides live desktop and window management tools for Omarchy (Hyprland/Wayland), "
            "including launching apps, switching workspaces, moving/resizing/focusing windows, typing text, "
            "shortcuts, clipboard, audio volume, and media controls."
        ),
        on_list_tools=handle_list_tools,
        on_call_tool=handle_call_tool,
        on_list_resources=handle_list_resources,
        on_read_resource=handle_read_resource,
    )


async def run_mcp_stdio(
    registry: ToolRegistry | None = None,
    *,
    dry_run: bool = False,
    allow_destructive: bool = False,
    blocked_tools: set[str] | None = None,
    audit_logger: AuditLogger | None = None,
) -> None:
    """Run the Omadive MCP server over standard input/output (stdio)."""
    server = create_mcp_server(
        registry,
        dry_run=dry_run,
        allow_destructive=allow_destructive,
        blocked_tools=blocked_tools,
        audit_logger=audit_logger,
    )
    async with stdio_server() as (read_stream, write_stream):
        await server.run(
            read_stream,
            write_stream,
            server.create_initialization_options(),
        )


def create_mcp_http_app(
    registry: ToolRegistry | None = None,
    *,
    dry_run: bool = False,
    allow_destructive: bool = False,
    blocked_tools: set[str] | None = None,
    audit_logger: AuditLogger | None = None,
    path: str = "/mcp",
) -> Starlette:
    """Create a Starlette ASGI app exposing the MCP server via Streamable HTTP."""
    server = create_mcp_server(
        registry,
        dry_run=dry_run,
        allow_destructive=allow_destructive,
        blocked_tools=blocked_tools,
        audit_logger=audit_logger,
    )
    session_manager = StreamableHTTPSessionManager(app=server, stateless=True)

    async def handle_streamable_http(scope: Scope, receive: Receive, send: Send) -> None:
        await session_manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with session_manager.run():
            yield

    return Starlette(
        routes=[Mount(path, app=handle_streamable_http)],
        lifespan=lifespan,
    )


async def run_mcp_http(
    registry: ToolRegistry | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
    path: str = "/mcp",
    dry_run: bool = False,
    allow_destructive: bool = False,
    blocked_tools: set[str] | None = None,
    audit_logger: AuditLogger | None = None,
) -> None:
    """Serve the Omadive MCP server over Streamable HTTP using uvicorn."""
    app = create_mcp_http_app(
        registry,
        dry_run=dry_run,
        allow_destructive=allow_destructive,
        blocked_tools=blocked_tools,
        audit_logger=audit_logger,
        path=path,
    )
    config = uvicorn.Config(app, host=host, port=port, log_level="info")
    uv_server = uvicorn.Server(config)
    await uv_server.serve()
