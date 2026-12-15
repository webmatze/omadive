"""Canonical tool registry shared by the voice agent and the MCP server."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any


class ToolRisk(StrEnum):
    """Execution risk classification for safety policies and dry-run mode."""

    READ = "read"
    ACTION = "action"
    DESTRUCTIVE = "destructive"


ToolHandler = Callable[..., Awaitable[dict[str, Any]]]


@dataclass(slots=True)
class ToolSpec:
    """Metadata and JSON Schema definition for a desktop control tool."""

    name: str
    description: str
    parameters: dict[str, Any]
    handler: ToolHandler
    risk: ToolRisk = ToolRisk.ACTION
    category: str = "general"


@dataclass(slots=True)
class ToolResult:
    """Normalized result returned by every tool invocation."""

    ok: bool
    tool: str
    result: dict[str, Any] = field(default_factory=dict)
    error: str | None = None
    dry_run: bool = False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "ok": self.ok,
            "tool": self.tool,
        }
        if self.dry_run:
            payload["dry_run"] = True
        if self.result:
            payload["result"] = self.result
        if self.error:
            payload["error"] = self.error
        return payload


async def run_subprocess(
    cmd: list[str],
    *,
    input_bytes: bytes | None = None,
    timeout: float = 10.0,
) -> tuple[int, str, str]:
    """Run an external command asynchronously and return (returncode, stdout, stderr)."""
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
    except FileNotFoundError:
        return 127, "", f"Command not found: {cmd[0]}"

    try:
        stdout_b, stderr_b = await asyncio.wait_for(
            proc.communicate(input=input_bytes),
            timeout=timeout,
        )
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return 124, "", f"Command timed out after {timeout}s: {' '.join(cmd)}"

    return (
        proc.returncode if proc.returncode is not None else 1,
        stdout_b.decode("utf-8", errors="replace").strip(),
        stderr_b.decode("utf-8", errors="replace").strip(),
    )


class ToolRegistry:
    """Central registry of all desktop tools used by both the voice agent and MCP server."""

    def __init__(self) -> None:
        self._tools: dict[str, ToolSpec] = {}

    def register(
        self,
        *,
        name: str,
        description: str,
        parameters: dict[str, Any],
        handler: ToolHandler,
        risk: ToolRisk = ToolRisk.ACTION,
        category: str = "general",
    ) -> ToolSpec:
        if name in self._tools:
            raise ValueError(f"Tool already registered: {name}")
        spec = ToolSpec(
            name=name,
            description=description,
            parameters=parameters,
            handler=handler,
            risk=risk,
            category=category,
        )
        self._tools[name] = spec
        return spec

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_specs(self) -> list[ToolSpec]:
        return list(self._tools.values())

    def names(self) -> list[str]:
        return list(self._tools.keys())

    async def execute(
        self,
        name: str,
        arguments: dict[str, Any] | None = None,
        *,
        dry_run: bool = False,
        allow_destructive: bool = True,
    ) -> ToolResult:
        spec = self._tools.get(name)
        if spec is None:
            return ToolResult(ok=False, tool=name, error=f"Unknown tool: {name}")

        args = arguments or {}

        if dry_run and spec.risk != ToolRisk.READ:
            return ToolResult(
                ok=True,
                tool=name,
                dry_run=True,
                result={"planned_arguments": args, "message": f"[dry-run] Would execute {name}"},
            )

        if spec.risk == ToolRisk.DESTRUCTIVE and not allow_destructive:
            return ToolResult(
                ok=False,
                tool=name,
                error=f"Tool '{name}' is blocked by safety policy (destructive actions disabled).",
            )

        try:
            data = await spec.handler(**args)
            return ToolResult(ok=True, tool=name, result=data)
        except Exception as exc:
            return ToolResult(ok=False, tool=name, error=str(exc))
