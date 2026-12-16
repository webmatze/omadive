"""Structured JSON-lines audit logging for desktop voice, text, and MCP commands."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AuditLogger:
    """Append-only JSONL audit log recording every Omadive command and action outcome."""

    def __init__(self, path: Path, *, enabled: bool = True) -> None:
        self.path = path.expanduser()
        self.enabled = enabled

    def record(
        self,
        *,
        source: str,
        provider: str,
        model: str,
        command: str,
        actions: list[dict[str, Any]],
        reply: str = "",
        ok: bool = True,
        noop: bool = False,
        error: str | None = None,
        duration_ms: int | None = None,
    ) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        entry: dict[str, Any] = {
            "ts": datetime.now(UTC).isoformat(timespec="seconds"),
            "epoch": round(time.time(), 3),
            "source": source,
            "provider": provider,
            "model": model,
            "command": command,
            "actions": [
                {
                    "tool": a.get("tool"),
                    "ok": a.get("ok"),
                    "dry_run": a.get("dry_run", False),
                    "error": a.get("error"),
                }
                for a in actions
            ],
            "reply": reply,
            "ok": ok,
            "noop": noop,
            "error": error,
            "duration_ms": duration_ms,
        }
        try:
            parent_existed = self.path.parent.exists()
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            if not parent_existed:
                try:
                    os.chmod(self.path.parent, 0o700)
                except OSError:
                    pass
            fd = os.open(str(self.path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except OSError:
            # Never crash desktop control if state directory is read-only
            return None
        return entry


def read_audit_history(path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Read up to the last `limit` structured entries from the audit log."""
    path = path.expanduser()
    if not path.is_file() or limit <= 0:
        return []
    entries: list[dict[str, Any]] = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines[-limit:]:
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                entries.append(parsed)
        except json.JSONDecodeError:
            continue
    return entries
