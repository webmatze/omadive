"""OpenAI-compatible LLM provider (OpenAI, OpenRouter, Ollama, LM Studio, vLLM, omarchy models)."""

from __future__ import annotations

import asyncio
import base64
import json
import re
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.providers.http import ProviderConnectionError, post_json
from omadive.providers.omarchy_models import (
    COMMAND_LOAD_WAIT_SECONDS,
    OmarchyModelEndpoint,
    recover_omarchy_endpoint,
    run_in_daemon_thread,
)
from omadive.tools.registry import ToolSpec

JsonPostFn = Callable[..., Awaitable[dict[str, Any]]]
_OPENAI_REASONING_MODEL_RE = re.compile(r"^(?:openai/)?(?:o[134]|gpt-5)(?:$|[-.])", re.IGNORECASE)


def _is_openai_reasoning_model(model: str) -> bool:
    """Return True for OpenAI reasoning models (o1/o3/o4/gpt-5 families) that reject non-default `temperature`."""
    return bool(_OPENAI_REASONING_MODEL_RE.match(model.strip()))


def tool_specs_to_openai_tools(specs: list[ToolSpec]) -> list[dict[str, Any]]:
    """Convert canonical ToolSpecs to OpenAI Chat Completions tool definitions."""
    return [
        {
            "type": "function",
            "function": {
                "name": spec.name,
                "description": spec.description,
                "parameters": spec.parameters,
            },
        }
        for spec in specs
    ]


def messages_to_openai_messages(
    system_prompt: str,
    messages: list[Message],
    *,
    include_images: bool = True,
) -> list[dict[str, Any]]:
    """Convert provider-neutral Messages to OpenAI Chat Completions message list (with optional vision images)."""
    out: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    for msg in messages:
        if msg.role == "user":
            if msg.image_bytes and include_images:
                b64 = base64.b64encode(msg.image_bytes).decode("ascii")
                parts: list[dict[str, Any]] = []
                if msg.text:
                    parts.append({"type": "text", "text": msg.text})
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{msg.image_mime_type};base64,{b64}"},
                    }
                )
                out.append({"role": "user", "content": parts})
            else:
                out.append({"role": "user", "content": msg.text or ""})
        elif msg.role == "assistant":
            entry: dict[str, Any] = {"role": "assistant"}
            if msg.text:
                entry["content"] = msg.text
            elif not msg.tool_calls:
                entry["content"] = ""
            if msg.tool_calls:
                entry["tool_calls"] = [
                    {
                        "id": tc.id or f"call_{uuid.uuid4().hex[:8]}",
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in msg.tool_calls
                ]
            out.append(entry)
        elif msg.role == "tool":
            attached_images: list[tuple[str, bytes, str]] = []
            for tr in msg.tool_responses:
                out.append(
                    {
                        "role": "tool",
                        "tool_call_id": tr.call_id,
                        "name": tr.name,
                        "content": json.dumps(tr.payload, ensure_ascii=False),
                    }
                )
                if tr.image_bytes:
                    attached_images.append((tr.name, tr.image_bytes, tr.image_mime_type))
            if attached_images and include_images:
                img_parts: list[dict[str, Any]] = [
                    {"type": "text", "text": "Attached screenshot(s) returned by the tool call above:"}
                ]
                for _tname, raw_img, mime in attached_images:
                    b64 = base64.b64encode(raw_img).decode("ascii")
                    img_parts.append(
                        {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}}
                    )
                out.append({"role": "user", "content": img_parts})
    return out


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str | None]:
    if raw_args is None:
        return {}, None
    if isinstance(raw_args, dict):
        return dict(raw_args), None
    if isinstance(raw_args, str):
        text = raw_args.strip()
        if not text:
            return {}, None
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return {}, f"Invalid JSON tool arguments: {exc}"
        if not isinstance(parsed, dict):
            return {}, f"Expected JSON object for tool arguments, got {type(parsed).__name__}."
        return parsed, None
    return {}, f"Unsupported tool arguments type: {type(raw_args).__name__}."


class OpenAICompatibleProvider(LLMProvider):
    """LLMProvider for OpenAI, OpenRouter, Ollama, LM Studio, vLLM, and `omarchy models`."""

    supports_native_audio = False

    def __init__(
        self,
        *,
        name: str = "openai",
        base_url: str = "https://api.openai.com/v1",
        model: str = "gpt-4.1-mini",
        api_key: str | None = None,
        require_api_key: bool = True,
        supports_vision: bool = True,
        temperature: float = 0.1,
        timeout_seconds: float = 60.0,
        extra_headers: dict[str, str] | None = None,
        http_post: JsonPostFn = post_json,
    ) -> None:
        if require_api_key and not api_key:
            raise RuntimeError(
                f"API key missing for provider '{name}'. Set the corresponding environment variable or .env entry."
            )
        self.name = name
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.supports_vision = supports_vision
        self.temperature = temperature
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
        url = f"{self.base_url}/chat/completions"
        headers = dict(self.extra_headers)
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        if self.name == "openrouter":
            headers.setdefault("HTTP-Referer", "https://github.com/webmatze/omadive")
            headers.setdefault("X-Title", "Omadive")

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages_to_openai_messages(
                system_prompt,
                messages,
                include_images=self.supports_vision,
            ),
        }
        if not _is_openai_reasoning_model(self.model):
            payload["temperature"] = self.temperature
        if tools:
            payload["tools"] = tool_specs_to_openai_tools(tools)
            payload["tool_choice"] = "auto"

        data = await self._http_post(
            url,
            payload,
            headers=headers,
            timeout=self.timeout_seconds,
        )

        if err_obj := data.get("error"):
            if isinstance(err_obj, dict):
                err_msg = err_obj.get("message") or json.dumps(err_obj, ensure_ascii=False)
            else:
                err_msg = str(err_obj)
            raise RuntimeError(f"Provider '{self.name}' returned error: {err_msg}")

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"Provider '{self.name}' returned no choices in response.")

        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            text = "\n".join(
                str(part.get("text", ""))
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ).strip()
        else:
            text = str(content or "").strip()

        tool_calls: list[ToolCall] = []
        for idx, raw_tc in enumerate(message.get("tool_calls") or []):
            fn = raw_tc.get("function") or {}
            fn_name = str(fn.get("name") or "").strip()
            if not fn_name:
                continue
            call_id = str(raw_tc.get("id") or f"call_{idx}_{fn_name}")
            args, parse_err = _parse_tool_arguments(fn.get("arguments"))
            tool_calls.append(ToolCall(id=call_id, name=fn_name, arguments=args, parse_error=parse_err))

        return ProviderTurn(text=text, tool_calls=tool_calls, raw_content=message)


class OmarchyModelProvider(OpenAICompatibleProvider):
    """`omarchy models` text LLM that finds (and restarts) its model again when it stopped after being resolved."""

    def __init__(
        self,
        *,
        endpoint: OmarchyModelEndpoint,
        recover_fn: Callable[[OmarchyModelEndpoint], OmarchyModelEndpoint] = recover_omarchy_endpoint,
        **kwargs: Any,
    ) -> None:
        super().__init__(
            name="omarchy",
            base_url=endpoint.endpoint,
            model=endpoint.model_id,
            require_api_key=False,
            **kwargs,
        )
        self._endpoint = endpoint
        self._recover_fn = recover_fn
        self._lost = False
        self._recover_task: asyncio.Task[OmarchyModelEndpoint] | None = None

    async def _run_recovery(self, endpoint: OmarchyModelEndpoint) -> OmarchyModelEndpoint:
        ep = await run_in_daemon_thread(self._recover_fn, endpoint)
        self._endpoint = ep
        self.base_url = ep.endpoint.rstrip("/")
        self.model = ep.model_id
        # Never send this machine's key to a remote gateway
        self.api_key = ep.api_key if ep.remote else (ep.api_key or self.api_key)
        self._lost = False
        return ep

    async def _recover(self) -> None:
        if self._recover_task is None or self._recover_task.done():
            self._recover_task = asyncio.create_task(self._run_recovery(self._endpoint))
            self._recover_task.add_done_callback(lambda t: t.cancelled() or t.exception())
        # Wait without cancelling: a slow start continues and the next command joins it
        done, _ = await asyncio.wait({self._recover_task}, timeout=COMMAND_LOAD_WAIT_SECONDS)
        if not done:
            raise RuntimeError("AI model is still loading. Try again when it is ready.")
        self._recover_task.result()

    async def generate(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ProviderTurn:
        if not self._lost:
            failed_endpoint = self._endpoint
            try:
                return await super().generate(system_prompt=system_prompt, messages=messages, tools=tools)
            except ProviderConnectionError:
                if self._endpoint == failed_endpoint:
                    self._lost = True
        if self._lost:
            await self._recover()
        return await super().generate(system_prompt=system_prompt, messages=messages, tools=tools)
