"""Google Gemini provider using google-genai with native audio and tool-calling support."""

from __future__ import annotations

from typing import Any

from google import genai
from google.genai import types

from omadive.providers.base import LLMProvider, Message, ProviderTurn, ToolCall
from omadive.tools.registry import ToolSpec


def tool_specs_to_gemini_tools(specs: list[ToolSpec]) -> list[types.Tool]:
    """Convert canonical ToolSpecs into Gemini FunctionDeclaration tools."""
    declarations = [
        types.FunctionDeclaration(
            name=spec.name,
            description=spec.description,
            parameters_json_schema=spec.parameters,
        )
        for spec in specs
    ]
    return [types.Tool(function_declarations=declarations)] if declarations else []


def messages_to_gemini_contents(messages: list[Message]) -> list[types.Content]:
    """Convert provider-neutral messages into Gemini Content turns."""
    contents: list[types.Content] = []
    for msg in messages:
        if msg.role == "assistant" and isinstance(msg.raw_content, types.Content):
            contents.append(msg.raw_content)
            continue

        parts: list[types.Part] = []
        if msg.role == "user":
            if msg.audio_bytes:
                parts.append(
                    types.Part.from_bytes(
                        data=msg.audio_bytes,
                        mime_type=msg.audio_mime_type,
                    )
                )
            if msg.image_bytes:
                parts.append(
                    types.Part.from_bytes(
                        data=msg.image_bytes,
                        mime_type=msg.image_mime_type,
                    )
                )
            if msg.text:
                parts.append(types.Part.from_text(text=msg.text))
            contents.append(types.Content(role="user", parts=parts))
        elif msg.role == "assistant":
            if msg.text:
                parts.append(types.Part.from_text(text=msg.text))
            for tc in msg.tool_calls:
                parts.append(types.Part.from_function_call(name=tc.name, args=tc.arguments))
            contents.append(types.Content(role="model", parts=parts))
        elif msg.role == "tool":
            for tr in msg.tool_responses:
                if tr.image_bytes:
                    # Use Gemini's native multimodal FunctionResponse.parts blob
                    parts.append(
                        types.Part(
                            function_response=types.FunctionResponse(
                                name=tr.name,
                                response=tr.payload,
                                parts=[
                                    types.FunctionResponsePart(
                                        inline_data=types.FunctionResponseBlob(
                                            mime_type=tr.image_mime_type,
                                            data=tr.image_bytes,
                                        )
                                    )
                                ],
                            )
                        )
                    )
                else:
                    parts.append(
                        types.Part.from_function_response(
                            name=tr.name,
                            response=tr.payload,
                        )
                    )
            contents.append(types.Content(role="user", parts=parts))
    return contents


class GeminiProvider(LLMProvider):
    """Gemini backend supporting native audio input + multi-turn function calling."""

    name = "gemini"
    supports_native_audio = True

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "gemini-3.5-flash-lite",
        temperature: float = 0.1,
        client: Any | None = None,
    ) -> None:
        self.model = model
        self.temperature = temperature
        if client is not None:
            self._client = client
        else:
            if not api_key:
                raise ValueError(
                    "Missing Gemini API key. Set GEMINI_API_KEY (or GOOGLE_API_KEY) in your environment or .env file."
                )
            self._client = genai.Client(api_key=api_key)

    async def generate(
        self,
        *,
        system_prompt: str,
        messages: list[Message],
        tools: list[ToolSpec],
    ) -> ProviderTurn:
        gemini_contents = messages_to_gemini_contents(messages)
        gemini_tools = tool_specs_to_gemini_tools(tools)

        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            tools=gemini_tools or None,
            temperature=self.temperature,
            automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        )

        response = await self._client.aio.models.generate_content(
            model=self.model,
            contents=gemini_contents,
            config=config,
        )

        tool_calls: list[ToolCall] = []
        raw_calls = getattr(response, "function_calls", None) or []
        for idx, fc in enumerate(raw_calls):
            call_id = getattr(fc, "id", None) or f"call_{idx}_{fc.name}"
            args = dict(fc.args) if getattr(fc, "args", None) else {}
            tool_calls.append(ToolCall(id=str(call_id), name=str(fc.name), arguments=args))

        text_parts: list[str] = []
        raw_content: Any = None
        candidates = getattr(response, "candidates", None) or []
        if candidates:
            raw_content = getattr(candidates[0], "content", None)
            if raw_content and getattr(raw_content, "parts", None):
                for part in raw_content.parts:
                    part_text = getattr(part, "text", None)
                    is_thought = bool(getattr(part, "thought", False))
                    if part_text and not is_thought:
                        text_parts.append(part_text)
        elif getattr(response, "text", None):
            text_parts.append(str(response.text))

        return ProviderTurn(
            text="".join(text_parts).strip(),
            tool_calls=tool_calls,
            raw_content=raw_content,
        )
