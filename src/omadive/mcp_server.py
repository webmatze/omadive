"""MCP (Model Context Protocol) server exposing all Omadive desktop tools & state resources.

Supports both:
- stdio transport (`omadive mcp`, default) for Claude Code, Gemini CLI, Antigravity, Cursor, etc.
- Authenticated Streamable HTTP transport (`omadive mcp --transport http`) requiring a Bearer token,
  explicit authorization scope (`read` by default, or `control`), Host/Origin rejection, and TLS
  for any non-loopback listener.
"""

from __future__ import annotations

import base64
import contextlib
import hmac
import ipaddress
import json
import os
import stat
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any, Literal

import mcp.types as types
import uvicorn
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from mcp.server.streamable_http_manager import StreamableHTTPSessionManager
from starlette.applications import Starlette
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Mount
from starlette.types import ASGIApp, Receive, Scope, Send

from omadive import __version__
from omadive.audit import AuditLogger
from omadive.tools import ToolRegistry, ToolRisk, create_default_registry

MCP_HTTP_AUTH_TOKEN_ENV = "OMADIVE_MCP_AUTH_TOKEN"
MIN_AUTH_TOKEN_LENGTH = 32
MIN_AUTH_TOKEN_UNIQUE_CHARS = 8
MCPHttpScope = Literal["read", "control"]
VALID_HTTP_SCOPES = frozenset({"read", "control"})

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
    allowed_risks: set[ToolRisk] | None = None,
    audit_logger: AuditLogger | None = None,
) -> Server[Any]:
    """Build an MCP Server dynamically backed by the canonical ToolRegistry."""
    reg = registry or create_default_registry()
    blocked_set = set(blocked_tools or ())
    authorized_risks = set(allowed_risks) if allowed_risks is not None else None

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
            if authorized_risks is None or spec.risk in authorized_risks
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
        spec = reg.get(params.name)
        if spec is None:
            payload: dict[str, Any] = {
                "ok": False,
                "tool": params.name,
                "error": f"Unknown tool '{params.name}'.",
            }
            res_ok = False
            res_error: str | None = payload["error"]
        elif authorized_risks is not None and spec.risk not in authorized_risks:
            if spec.risk == ToolRisk.DESTRUCTIVE:
                scope_hint = "Pass --http-scope control --allow-destructive to authorize destructive tools."
            else:
                scope_hint = "Start with --http-scope control to authorize desktop actions."
            payload = {
                "ok": False,
                "tool": params.name,
                "error": f"Tool '{params.name}' is not authorized for the active MCP scope. {scope_hint}",
            }
            res_ok = False
            res_error = payload["error"]
        elif params.name in blocked_set and not dry_run:
            payload = {
                "ok": False,
                "tool": params.name,
                "error": (
                    f"Tool '{params.name}' is blocked over MCP by safety.confirm_tools policy. "
                    "Pass --allow-destructive (with --http-scope control for HTTP) "
                    "or set safety.mode = 'permissive' (stdio only) to allow it."
                ),
            }
            res_ok = False
            res_error = payload["error"]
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


def is_loopback_host(host: str) -> bool:
    """Return True strictly when *host* resolves syntactically to a loopback address."""
    cleaned = (host or "").strip().lower()
    if not cleaned:
        return False
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if cleaned == "localhost":
        return True
    try:
        return ipaddress.ip_address(cleaned).is_loopback
    except ValueError:
        return False


def validate_auth_token(token: str | None) -> str:
    """Validate that an MCP HTTP Bearer auth token is present, printable ASCII, and non-trivial."""
    cleaned = (token or "").strip()
    if (
        len(cleaned) < MIN_AUTH_TOKEN_LENGTH
        or not cleaned.isascii()
        or any(ord(ch) < 0x21 or ord(ch) > 0x7E for ch in cleaned)
        or len(set(cleaned)) < MIN_AUTH_TOKEN_UNIQUE_CHARS
    ):
        raise ValueError(
            f"MCP HTTP transport requires a strong printable-ASCII Bearer auth token "
            f"(>= {MIN_AUTH_TOKEN_LENGTH} chars, >= {MIN_AUTH_TOKEN_UNIQUE_CHARS} distinct characters, "
            f"no whitespace) via {MCP_HTTP_AUTH_TOKEN_ENV} or --auth-token-file. "
            "Example: export OMADIVE_MCP_AUTH_TOKEN=$(openssl rand -hex 32)"
        )
    return cleaned


def _check_private_file_permissions(file_path: Path, label: str) -> None:
    if os.name != "posix":
        return
    st = file_path.stat()
    if st.st_uid != os.getuid():
        raise ValueError(
            f"{label} '{file_path}' must be owned by the current user (uid {os.getuid()}, found {st.st_uid})."
        )
    mode = stat.S_IMODE(st.st_mode)
    if mode & 0o077:
        raise ValueError(
            f"{label} '{file_path}' must not be group/world-accessible "
            f"(found mode {oct(mode)}; run `chmod 600 {file_path}`)."
        )


def load_auth_token(
    *,
    auth_token: str | None = None,
    auth_token_file: str | Path | None = None,
) -> str:
    """Load and validate the Bearer auth token from an explicit value, 0600 file, or env var."""
    if auth_token is not None:
        return validate_auth_token(auth_token)
    if auth_token_file is not None:
        token_path = Path(auth_token_file).expanduser()
        if not token_path.is_file():
            raise ValueError(f"MCP auth token file does not exist: {token_path}")
        _check_private_file_permissions(token_path, "MCP auth token file")
        return validate_auth_token(token_path.read_text(encoding="utf-8"))
    return validate_auth_token(os.environ.get(MCP_HTTP_AUTH_TOKEN_ENV))


def validate_http_listener_security(
    *,
    host: str,
    tls_certfile: str | Path | None = None,
    tls_keyfile: str | Path | None = None,
) -> tuple[str | None, str | None]:
    """Enforce protected TLS transport for any non-loopback MCP HTTP listener."""
    cleaned_host = (host or "").strip()
    if not cleaned_host:
        raise ValueError("MCP HTTP host must be non-empty.")

    has_cert = tls_certfile is not None and str(tls_certfile).strip() != ""
    has_key = tls_keyfile is not None and str(tls_keyfile).strip() != ""
    if has_cert != has_key:
        raise ValueError("Both --tls-certfile and --tls-keyfile must be provided together.")

    if not is_loopback_host(cleaned_host) and not (has_cert and has_key):
        raise ValueError(
            f"Refusing to bind non-loopback MCP HTTP host '{cleaned_host}' over plaintext HTTP. "
            "Provide both --tls-certfile and --tls-keyfile to require TLS, "
            "or keep stdio / loopback transport."
        )

    if not (has_cert and has_key):
        return None, None

    cert_path = Path(str(tls_certfile)).expanduser()
    key_path = Path(str(tls_keyfile)).expanduser()
    if not cert_path.is_file():
        raise ValueError(f"TLS certificate file not found: {cert_path}")
    if not key_path.is_file():
        raise ValueError(f"TLS private key file not found: {key_path}")
    _check_private_file_permissions(key_path, "TLS private key file")
    return str(cert_path), str(key_path)


def _extract_header(scope: Scope, target_name: bytes) -> str | None:
    for name, value in scope.get("headers") or ():
        if name.lower() == target_name:
            return value.decode("latin-1").strip()
    return None


def _parse_host_header(host_header: str) -> str | None:
    cleaned = host_header.strip().lower()
    if not cleaned or any(ch.isspace() for ch in cleaned):
        return None
    if cleaned.startswith("["):
        end = cleaned.find("]")
        if end == -1:
            return None
        return cleaned[1:end]
    return cleaned.split(":", 1)[0]


class _MCPHttpAuthMiddleware:
    """Fail-closed ASGI authentication, Host/Origin defense, and scope middleware for Streamable HTTP."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        expected_token: str,
        http_scope: MCPHttpScope,
        loopback_only_hosts: bool,
        allowed_hosts: set[str],
        audit_logger: AuditLogger | None = None,
    ) -> None:
        self.app = app
        self._expected_token_bytes = expected_token.encode("ascii")
        self._http_scope = http_scope
        self._loopback_only_hosts = loopback_only_hosts
        self._allowed_hosts = {
            parsed
            for raw in allowed_hosts
            if (parsed := _parse_host_header(raw)) is not None
        }
        self._audit_logger = audit_logger

    def _audit_rejection(self, scope: Scope, *, reason: str, status_code: int) -> None:
        if self._audit_logger is None:
            return
        method = str(scope.get("method") or "UNKNOWN")
        path = str(scope.get("path") or "")
        client = scope.get("client")
        client_host = client[0] if isinstance(client, (list, tuple)) and client else "unknown"
        self._audit_logger.record(
            source="mcp_http_auth",
            provider="mcp",
            model="http_middleware",
            command=f"{method} {path} from {client_host}",
            actions=[{"ok": False, "status": status_code, "error": reason}],
            ok=False,
            error=reason,
            duration_ms=0,
        )

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # 1. DNS-rebinding defense for loopback listeners (allows any loopback host + explicit --allowed-host)
        if self._loopback_only_hosts:
            raw_host = _extract_header(scope, b"host")
            parsed_host = _parse_host_header(raw_host) if raw_host else None
            if parsed_host is None or (
                not is_loopback_host(parsed_host) and parsed_host not in self._allowed_hosts
            ):
                self._audit_rejection(scope, reason="forbidden_host", status_code=403)
                resp = JSONResponse(
                    {"error": "forbidden_host", "detail": "Host header not permitted for loopback MCP server."},
                    status_code=403,
                )
                await resp(scope, receive, send)
                return

        # 2. Browser Origin defense (rejects all requests carrying a browser Origin header; no CORS)
        if _extract_header(scope, b"origin") is not None:
            self._audit_rejection(scope, reason="forbidden_origin", status_code=403)
            resp = JSONResponse(
                {"error": "forbidden_origin", "detail": "Browser Origin requests are not permitted."},
                status_code=403,
            )
            await resp(scope, receive, send)
            return

        # 3. Mandatory constant-time Bearer token authentication (RFC 6750 -> 401 on missing/invalid)
        auth_header = _extract_header(scope, b"authorization")
        if not auth_header:
            self._audit_rejection(scope, reason="authentication_required", status_code=401)
            resp = JSONResponse(
                {"error": "authentication_required", "detail": "Bearer authentication is required."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="omadive-mcp"'},
            )
            await resp(scope, receive, send)
            return

        parts = auth_header.split(None, 1)
        if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip():
            self._audit_rejection(scope, reason="authentication_required", status_code=401)
            resp = JSONResponse(
                {"error": "authentication_required", "detail": "Expected Authorization: Bearer <token>."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="omadive-mcp"'},
            )
            await resp(scope, receive, send)
            return

        presented = parts[1].strip()
        try:
            presented_bytes = presented.encode("ascii")
        except UnicodeEncodeError:
            presented_bytes = b""
        if not hmac.compare_digest(presented_bytes, self._expected_token_bytes):
            self._audit_rejection(scope, reason="invalid_token", status_code=401)
            resp = JSONResponse(
                {"error": "invalid_token", "detail": "Invalid Bearer token."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="omadive-mcp", error="invalid_token"'},
            )
            await resp(scope, receive, send)
            return

        # 4. Record authenticated principal & authorized scope before forwarding to MCP session manager
        scope["omadive_auth"] = {
            "authenticated": True,
            "scope": self._http_scope,
        }
        await self.app(scope, receive, send)


def _allowed_risks_for_http_scope(http_scope: MCPHttpScope, *, allow_destructive: bool) -> set[ToolRisk]:
    if http_scope not in VALID_HTTP_SCOPES:
        raise ValueError(f"Unsupported MCP HTTP scope '{http_scope}'. Expected one of: read, control.")
    if http_scope == "read":
        if allow_destructive:
            raise ValueError("--allow-destructive cannot be combined with --http-scope read; pass --http-scope control.")
        return {ToolRisk.READ}
    risks = {ToolRisk.READ, ToolRisk.ACTION}
    if allow_destructive:
        risks.add(ToolRisk.DESTRUCTIVE)
    return risks


def create_mcp_http_app(
    registry: ToolRegistry | None = None,
    *,
    auth_token: str,
    http_scope: MCPHttpScope = "read",
    host: str = "127.0.0.1",
    allowed_hosts: set[str] | None = None,
    dry_run: bool = False,
    allow_destructive: bool = False,
    blocked_tools: set[str] | None = None,
    audit_logger: AuditLogger | None = None,
    path: str = "/mcp",
) -> Starlette:
    """Create an authenticated, scope-authorized Starlette ASGI app for Streamable HTTP MCP."""
    validated_token = validate_auth_token(auth_token)
    allowed_risks = _allowed_risks_for_http_scope(http_scope, allow_destructive=allow_destructive)
    server = create_mcp_server(
        registry,
        dry_run=dry_run,
        allow_destructive=allow_destructive,
        blocked_tools=blocked_tools,
        allowed_risks=allowed_risks,
        audit_logger=audit_logger,
    )
    session_manager = StreamableHTTPSessionManager(app=server, stateless=True)

    async def handle_streamable_http(scope: Scope, receive: Receive, send: Send) -> None:
        # Defense-in-depth: fail closed unless auth middleware verified both principal and scope
        auth_ctx = scope.get("omadive_auth")
        if not isinstance(auth_ctx, dict) or auth_ctx.get("authenticated") is not True:
            resp = JSONResponse(
                {"error": "authentication_required", "detail": "Authenticated MCP principal required."},
                status_code=401,
                headers={"WWW-Authenticate": 'Bearer realm="omadive-mcp"'},
            )
            await resp(scope, receive, send)
            return
        if auth_ctx.get("scope") != http_scope:
            resp = JSONResponse(
                {"error": "insufficient_scope", "detail": "Authenticated MCP principal scope mismatch."},
                status_code=403,
            )
            await resp(scope, receive, send)
            return
        await session_manager.handle_request(scope, receive, send)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        async with session_manager.run():
            yield

    return Starlette(
        routes=[Mount(path, app=handle_streamable_http)],
        middleware=[
            Middleware(
                _MCPHttpAuthMiddleware,
                expected_token=validated_token,
                http_scope=http_scope,
                loopback_only_hosts=is_loopback_host(host),
                allowed_hosts=set(allowed_hosts or ()),
                audit_logger=audit_logger,
            )
        ],
        lifespan=lifespan,
    )


async def run_mcp_http(
    registry: ToolRegistry | None = None,
    *,
    auth_token: str,
    http_scope: MCPHttpScope = "read",
    host: str = "127.0.0.1",
    port: int = 8765,
    path: str = "/mcp",
    tls_certfile: str | Path | None = None,
    tls_keyfile: str | Path | None = None,
    allowed_hosts: set[str] | None = None,
    dry_run: bool = False,
    allow_destructive: bool = False,
    blocked_tools: set[str] | None = None,
    audit_logger: AuditLogger | None = None,
) -> None:
    """Serve the Omadive MCP server over authenticated Streamable HTTP (TLS required if non-loopback)."""
    certfile, keyfile = validate_http_listener_security(
        host=host,
        tls_certfile=tls_certfile,
        tls_keyfile=tls_keyfile,
    )
    app = create_mcp_http_app(
        registry,
        auth_token=auth_token,
        http_scope=http_scope,
        host=host,
        allowed_hosts=allowed_hosts,
        dry_run=dry_run,
        allow_destructive=allow_destructive,
        blocked_tools=blocked_tools,
        audit_logger=audit_logger,
        path=path,
    )
    config = uvicorn.Config(
        app,
        host=host,
        port=port,
        log_level="info",
        ssl_certfile=certfile,
        ssl_keyfile=keyfile,
    )
    uv_server = uvicorn.Server(config)
    await uv_server.serve()
