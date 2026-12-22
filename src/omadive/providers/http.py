"""Zero-dependency async HTTP JSON and multipart helpers for AI providers."""

from __future__ import annotations

import asyncio
import http.client
import json
import urllib.error
import urllib.request
import uuid
from typing import Any


class ProviderHTTPError(RuntimeError):
    """Raised when a remote or local provider HTTP request returns an error."""

    def __init__(self, status: int, message: str, url: str = "") -> None:
        self.status = status
        self.url = url
        super().__init__(f"HTTP {status} from {url or 'provider'}: {message}")


class ProviderConnectionError(RuntimeError):
    """Raised when the server is unreachable or drops the connection (not on timeouts: it may still be working)."""


def _sync_request(
    url: str,
    *,
    method: str = "POST",
    body: bytes | None = None,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    req = urllib.request.Request(url, data=body, headers=headers or {}, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            if not raw.strip():
                return {}
            return json.loads(raw)
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace").strip()
        except Exception:
            err_body = str(exc)
        raise ProviderHTTPError(exc.code, err_body[:500] or exc.reason, url=url) from exc
    except urllib.error.URLError as exc:
        error_type = ProviderConnectionError if isinstance(exc.reason, ConnectionError) else RuntimeError
        raise error_type(f"Could not connect to {url}: {exc.reason}") from exc
    except (ConnectionError, http.client.IncompleteRead) as exc:  # dropped while waiting for or reading the response
        raise ProviderConnectionError(f"Connection to {url} was lost: {exc}") from exc


async def post_json(
    url: str,
    payload: dict[str, Any],
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send an async JSON POST request and return the parsed JSON object."""
    merged_headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "omadive/0.2",
        **(headers or {}),
    }
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return await asyncio.to_thread(
        _sync_request,
        url,
        method="POST",
        body=body,
        headers=merged_headers,
        timeout=timeout,
    )


async def get_json(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout: float = 5.0,
) -> dict[str, Any]:
    """Send an async JSON GET request (useful for local Ollama / OpenAI server health checks)."""
    merged_headers = {
        "Accept": "application/json",
        "User-Agent": "omadive/0.2",
        **(headers or {}),
    }
    return await asyncio.to_thread(
        _sync_request,
        url,
        method="GET",
        body=None,
        headers=merged_headers,
        timeout=timeout,
    )


async def post_bytes(
    url: str,
    body: bytes,
    *,
    content_type: str = "application/octet-stream",
    headers: dict[str, str] | None = None,
    timeout: float = 45.0,
) -> dict[str, Any]:
    """Send an async raw-bytes POST request (e.g. `omarchy models` voice `/v1/audio/transcriptions`) and parse JSON."""
    merged_headers = {
        "Content-Type": content_type,
        "Accept": "application/json",
        "User-Agent": "omadive/0.2",
        **(headers or {}),
    }
    return await asyncio.to_thread(
        _sync_request,
        url,
        method="POST",
        body=body,
        headers=merged_headers,
        timeout=timeout,
    )


async def post_multipart(
    url: str,
    *,
    fields: dict[str, str],
    files: dict[str, tuple[str, bytes, str]],
    headers: dict[str, str] | None = None,
    timeout: float = 60.0,
) -> dict[str, Any]:
    """Send an async multipart/form-data POST request (e.g. OpenAI Whisper transcription API)."""
    boundary = f"----omadive-{uuid.uuid4().hex}"
    chunks: list[bytes] = []

    for name, value in fields.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        chunks.append(value.encode("utf-8"))
        chunks.append(b"\r\n")

    for name, (filename, content, content_type) in files.items():
        chunks.append(f"--{boundary}\r\n".encode())
        chunks.append(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
        )
        chunks.append(f"Content-Type: {content_type}\r\n\r\n".encode())
        chunks.append(content)
        chunks.append(b"\r\n")

    chunks.append(f"--{boundary}--\r\n".encode())
    body = b"".join(chunks)

    merged_headers = {
        "Content-Type": f"multipart/form-data; boundary={boundary}",
        "Accept": "application/json",
        "User-Agent": "omadive/0.2",
        **(headers or {}),
    }
    return await asyncio.to_thread(
        _sync_request,
        url,
        method="POST",
        body=body,
        headers=merged_headers,
        timeout=timeout,
    )
