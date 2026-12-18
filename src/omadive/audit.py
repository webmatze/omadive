"""Structured JSON-lines audit logging for desktop voice, text, and MCP commands."""

from __future__ import annotations

import json
import os
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


class AuditLogger:
    """Append-only JSONL audit log with size-based rotation for Omadive command outcomes."""

    def __init__(
        self,
        path: Path,
        *,
        enabled: bool = True,
        max_bytes: int = 5 * 1024 * 1024,
        backup_count: int = 3,
    ) -> None:
        self.path = path.expanduser()
        self.enabled = enabled
        self.max_bytes = max(0, int(max_bytes))
        self.backup_count = max(0, int(backup_count))

    def _rotate_if_needed(self, incoming_bytes: int) -> None:
        if self.max_bytes <= 0 or not self.path.exists():
            return
        try:
            current_size = self.path.stat().st_size
        except OSError:
            return
        if current_size == 0 or (current_size + incoming_bytes) <= self.max_bytes:
            return

        if self.backup_count <= 0:
            # Truncate in place when backups are disabled
            try:
                self.path.unlink()
            except OSError:
                pass
            return

        for idx in range(self.backup_count, 0, -1):
            src = self.path if idx == 1 else self.path.with_name(f"{self.path.name}.{idx - 1}")
            dst = self.path.with_name(f"{self.path.name}.{idx}")
            if src.exists():
                try:
                    os.replace(src, dst)
                    os.chmod(dst, 0o600)
                except OSError:
                    pass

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
            serialized = (json.dumps(entry, ensure_ascii=False) + "\n").encode("utf-8")
            self._rotate_if_needed(len(serialized))
            fd = os.open(str(self.path), os.O_APPEND | os.O_CREAT | os.O_WRONLY, 0o600)
            with os.fdopen(fd, "ab") as fh:
                fh.write(serialized)
            try:
                os.chmod(self.path, 0o600)
            except OSError:
                pass
        except OSError:
            # Never crash desktop control if state directory is read-only
            return None
        return entry


def _read_jsonl_entries(file_path: Path) -> list[dict[str, Any]]:
    if not file_path.is_file():
        return []
    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    parsed_entries: list[dict[str, Any]] = []
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
            if isinstance(parsed, dict):
                parsed_entries.append(parsed)
        except json.JSONDecodeError:
            continue
    return parsed_entries


def read_audit_history(path: Path, *, limit: int = 20) -> list[dict[str, Any]]:
    """Read up to the last `limit` structured entries, spanning rotated backups if needed."""
    path = path.expanduser()
    if limit <= 0:
        return []

    collected = _read_jsonl_entries(path)
    backup_idx = 1
    while len(collected) < limit:
        backup = path.with_name(f"{path.name}.{backup_idx}")
        if not backup.is_file():
            break
        older = _read_jsonl_entries(backup)
        if older:
            collected = older + collected
        backup_idx += 1

    return collected[-limit:]
