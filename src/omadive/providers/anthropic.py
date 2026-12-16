"""Anthropic Claude Messages API provider with native tool calling."""

from __future__ import annotations

import json
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.providers.http import post_json
from omadive.tools.registry import ToolSpec

JsonPostFn = Callable[..., Awaitable[dict[str, Any]]]


def tool_specs_to_anthropic_tools(specs: list[ToolSpec]) -> list[dict[str, Any]]:
    """Convert canonical ToolSpecs to Anthropic Messages API tool schemas."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "input_schema": spec.parameters,
        }
        for spec in specs
    ]


def messages_to_anthropic_messages(messages: list[Message]) -> list[dict[str, Any]]:
    """Convert provider-neutral Messages to Anthropic Messages API message list."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        if msg.role == "user":
            out.append({"role": "user", "content": msg.text or ""})
        elif msg.role == "assistant":
            blocks: list[dict[str, Any]] = []
            if msg.text:
                blocks.append({"type": "text", "text": msg.text})
            for tc in msg.tool_calls:
                blocks.append(
                    {
                        "type": "tool_use",
                        "id": tc.id or f"toolu_{uuid.uuid4().hex[:10]}",
                        "name": tc.name,
                        "input": tc.arguments,
                    }
                )
            out.append({"role": "assistant", "content": blocks or [{"type": "text", "text": ""}]})
        elif msg.role == "tool":
            blocks = [
                {
                    "type": "tool_result",
                    "tool_use_id": tr.call_id,
                    "content": json.dumps(tr.payload, ensure_ascii=False),
                }
                for tr in msg.tool_responses
            ]
            out.append({"role": "user", "content": blocks})
    return out


class AnthropicProvider(LLMProvider):
    """LLMProvider backed by Anthropic's Messages API (/v1/messages)."""

    name = "anthropic"
    supports_native_audio = False

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "claude-sonnet-4-5",
        base_url: str = "https://api.anthropic.com",
        temperature: float = 0.1,
        max_tokens: int = 1024,
        timeout_seconds: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        http_post: JsonPostFn = post_json,
    ) -> None:
        if not api_key:
            raise RuntimeError(
                "Anthropic API key missing. Set ANTHROPIC_API_KEY in your environment or ~/.config/omadive/.env."
            )
        self.api_key = api_key
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout_seconds = timeout_seconds
        self.extra_headers = dict(extra_headers or {})
        self._http_post = http_post

    async def generate(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ProviderTurn:
        url = f"{self.base_url}/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            **self.extra_headers,
        }
        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "system": system_prompt,
            "messages": messages_to_anthropic_messages(messages),
        }
        if tools:
            payload["tools"] = tool_specs_to_anthropic_tools(tools)

        data = await self._http_post(
            url,
            payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )

        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        content_blocks = data.get("content") or []
        for idx, block in enumerate(content_blocks):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and block.get("text"):
                text_parts.append(str(block["text"]))
            elif btype == "tool_use" and block.get("name"):
                raw_input = block.get("input")
                tool_calls.append(
                    ToolCall(
                        id=str(block.get("id") or f"toolu_{idx}"),
                        name=str(block["name"]),
                        arguments=dict(raw_input) if isinstance(raw_input, dict) else {},
                    )
                )

        return ProviderTurn(
            text="\n".join(text_parts).strip(),
            tool_calls=tool_calls,
            raw_content=content_blocks,
        )
