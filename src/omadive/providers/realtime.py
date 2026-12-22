"""Bidirectional real-time voice streaming sessions (Gemini Live API & OpenAI Realtime API)."""

from __future__ import annotations

import abc
import base64
import contextlib
import json
from collections.abc import AsyncIterator, Callable
from dataclasses import dataclass, field
from typing import Any, Literal
from urllib.parse import urlencode, urlparse, urlunparse

from omadive.config import OmadiveConfig
from omadive.providers.base import ToolCall, ToolResponse
from omadive.providers.openai_compat import _parse_tool_arguments
from omadive.tools.registry import ToolSpec

DEFAULT_LIVE_MODELS: dict[str, str] = {
    "gemini": "gemini-2.5-flash-native-audio-preview-12-2025",
    "openai": "gpt-realtime",
}


@dataclass(slots=True)
class RealtimeEvent:
    """Provider-neutral event emitted by a live bidirectional voice session."""

    kind: Literal[
        "ready",
        "audio",
        "text",
        "input_transcript",
        "output_transcript",
        "tool_call",
        "tool_call_cancel",
        "interrupted",
        "turn_complete",
        "error",
    ]
    audio_bytes: bytes = b""
    sample_rate: int = 24000
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    cancelled_call_ids: list[str] = field(default_factory=list)
    error: str = ""


class RealtimeSession(abc.ABC):
    """Abstract full-duplex voice + vision + tool-calling session."""

    name: str = "realtime"
    model: str = ""
    input_sample_rate: int = 16000
    output_sample_rate: int = 24000

    @abc.abstractmethod
    async def connect(self, *, system_prompt: str, tools: list[ToolSpec]) -> None:
        """Open the live streaming session and configure system instructions & tools."""

    @abc.abstractmethod
    async def send_audio(self, pcm_bytes: bytes) -> None:
        """Stream a chunk of raw 16-bit signed LE mono PCM audio at `input_sample_rate`."""

    @abc.abstractmethod
    async def send_image(self, image_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        """Send an on-demand screen frame into the live session."""

    @abc.abstractmethod
    async def send_text(self, text: str, *, end_of_turn: bool = True) -> None:
        """Send a text message or live desktop context update into the session."""

    @abc.abstractmethod
    async def send_tool_responses(self, responses: list[ToolResponse]) -> None:
        """Return tool execution results (plus optional screenshot frames) to the live model."""

    @abc.abstractmethod
    async def cancel_response(self) -> None:
        """Interrupt any in-flight model response (explicit barge-in / abort)."""

    @abc.abstractmethod
    def receive(self) -> AsyncIterator[RealtimeEvent]:
        """Yield normalized RealtimeEvents from the remote session until closed."""

    @abc.abstractmethod
    async def close(self) -> None:
        """Close the live session cleanly."""


# ---------------------------------------------------------------------------
# Gemini Live API adapter (`google-genai` async live session)
# ---------------------------------------------------------------------------

class GeminiLiveSession(RealtimeSession):
    """Full-duplex Gemini Live API session (16 kHz PCM in, 24 kHz PCM out, tools & vision)."""

    name = "gemini-live"
    input_sample_rate = 16000
    output_sample_rate = 24000

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_LIVE_MODELS["gemini"],
        temperature: float = 0.1,
        audio_output: bool = True,
        voice_name: str | None = None,
        client_factory: Callable[..., Any] | None = None,
    ) -> None:
        if not api_key and client_factory is None:
            raise RuntimeError(
                "Gemini API key missing for live voice mode. Set GEMINI_API_KEY in ~/.config/omadive/.env."
            )
        self._api_key = api_key
        self.model = model
        self.temperature = temperature
        self.audio_output = audio_output
        self.voice_name = voice_name
        self._client_factory = client_factory
        self._ctx_mgr: Any = None
        self._session: Any = None
        self._closed = False

    async def connect(self, *, system_prompt: str, tools: list[ToolSpec]) -> None:
        try:
            from google import genai
            from google.genai import types
        except ImportError as exc:
            raise RuntimeError(
                "Gemini Live mode requires the 'google-genai' package (`pip install google-genai`)."
            ) from exc

        from omadive.providers.gemini import tool_specs_to_gemini_tools

        modalities = ["AUDIO"] if self.audio_output else ["TEXT"]
        cfg_kwargs: dict[str, Any] = {
            "response_modalities": modalities,
            "temperature": self.temperature,
            "system_instruction": types.Content(parts=[types.Part.from_text(text=system_prompt)]),
            "tools": tool_specs_to_gemini_tools(tools) if tools else None,
            "input_audio_transcription": types.AudioTranscriptionConfig(),
            "output_audio_transcription": types.AudioTranscriptionConfig(),
        }
        if self.audio_output and self.voice_name:
            cfg_kwargs["speech_config"] = types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=self.voice_name)
                )
            )
        live_config = types.LiveConnectConfig(**cfg_kwargs)

        client = (
            self._client_factory()
            if self._client_factory is not None
            else genai.Client(api_key=self._api_key)
        )
        self._closed = False
        self._ctx_mgr = client.aio.live.connect(model=self.model, config=live_config)
        self._session = await self._ctx_mgr.__aenter__()

    async def send_audio(self, pcm_bytes: bytes) -> None:
        if self._session is None or not pcm_bytes:
            return
        from google.genai import types

        await self._session.send_realtime_input(
            audio=types.Blob(data=pcm_bytes, mime_type=f"audio/pcm;rate={self.input_sample_rate}")
        )

    async def send_image(self, image_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        if self._session is None or not image_bytes:
            return
        from google.genai import types

        await self._session.send_realtime_input(
            video=types.Blob(data=image_bytes, mime_type=mime_type)
        )

    async def send_text(self, text: str, *, end_of_turn: bool = True) -> None:
        if self._session is None or not text.strip():
            return
        from google.genai import types

        await self._session.send_client_content(
            turns=types.Content(role="user", parts=[types.Part.from_text(text=text)]),
            turn_complete=end_of_turn,
        )

    async def send_tool_responses(self, responses: list[ToolResponse]) -> None:
        if self._session is None or not responses:
            return
        from google.genai import types

        fn_responses: list[Any] = []
        trailing_images: list[tuple[bytes, str]] = []
        for tr in responses:
            fn_responses.append(
                types.FunctionResponse(
                    id=tr.call_id,
                    name=tr.name,
                    response=tr.payload,
                )
            )
            if tr.image_bytes:
                trailing_images.append((tr.image_bytes, tr.image_mime_type))

        await self._session.send_tool_response(function_responses=fn_responses)
        for img_bytes, img_mime in trailing_images:
            await self.send_image(img_bytes, mime_type=img_mime)

    async def cancel_response(self) -> None:
        # Gemini Live handles server-side barge-in via incoming audio/activity signals;
        # sending an empty activity_start/end pair is optional, so local abort simply flushes playback & tool tasks.
        return None

    async def receive(self) -> AsyncIterator[RealtimeEvent]:
        if self._session is None:
            return
        # google-genai's `AsyncSession.receive()` exits after every `turn_complete`,
        # so keep re-entering until closed or the underlying stream yields no messages (EOF).
        while not self._closed and self._session is not None:
            got_any = False
            async for msg in self._session.receive():
                got_any = True
                if getattr(msg, "setup_complete", None) is not None:
                    yield RealtimeEvent(kind="ready")

                tool_cancel = getattr(msg, "tool_call_cancellation", None)
                if tool_cancel is not None:
                    ids = [str(cid) for cid in (getattr(tool_cancel, "ids", None) or [])]
                    if ids:
                        yield RealtimeEvent(kind="tool_call_cancel", cancelled_call_ids=ids)

                tool_call = getattr(msg, "tool_call", None)
                if tool_call is not None:
                    calls: list[ToolCall] = []
                    for idx, fc in enumerate(getattr(tool_call, "function_calls", None) or []):
                        name = str(getattr(fc, "name", "") or "").strip()
                        if not name:
                            continue
                        call_id = str(getattr(fc, "id", None) or f"live_{idx}_{name}")
                        raw_args = getattr(fc, "args", None)
                        args = dict(raw_args) if isinstance(raw_args, dict) else {}
                        calls.append(ToolCall(id=call_id, name=name, arguments=args))
                    if calls:
                        yield RealtimeEvent(kind="tool_call", tool_calls=calls)

                sc = getattr(msg, "server_content", None)
                if sc is None:
                    continue

                if getattr(sc, "interrupted", False):
                    yield RealtimeEvent(kind="interrupted")

                in_tx = getattr(sc, "input_transcription", None)
                if in_tx and getattr(in_tx, "text", None):
                    yield RealtimeEvent(kind="input_transcript", text=str(in_tx.text))

                out_tx = getattr(sc, "output_transcription", None)
                if out_tx and getattr(out_tx, "text", None):
                    yield RealtimeEvent(kind="output_transcript", text=str(out_tx.text))

                model_turn = getattr(sc, "model_turn", None)
                if model_turn is not None:
                    for part in getattr(model_turn, "parts", None) or []:
                        inline = getattr(part, "inline_data", None)
                        if inline is not None and getattr(inline, "data", None):
                            raw_data = inline.data
                            if isinstance(raw_data, str):
                                raw_data = base64.b64decode(raw_data)
                            yield RealtimeEvent(
                                kind="audio",
                                audio_bytes=bytes(raw_data),
                                sample_rate=self.output_sample_rate,
                            )
                        part_text = getattr(part, "text", None)
                        if part_text:
                            yield RealtimeEvent(kind="text", text=str(part_text))

                if getattr(sc, "turn_complete", False):
                    yield RealtimeEvent(kind="turn_complete")

            if not got_any:
                break

    async def close(self) -> None:
        self._closed = True
        ctx = self._ctx_mgr
        self._ctx_mgr = None
        self._session = None
        if ctx is not None:
            with contextlib.suppress(Exception):
                await ctx.__aexit__(None, None, None)


# ---------------------------------------------------------------------------
# OpenAI Realtime API adapter (WebSocket JSON events)
# ---------------------------------------------------------------------------

def tool_specs_to_openai_realtime_tools(specs: list[ToolSpec]) -> list[dict[str, Any]]:
    """Convert canonical ToolSpecs to OpenAI Realtime API flat function tool definitions."""
    return [
        {
            "type": "function",
            "name": spec.name,
            "description": spec.description,
            "parameters": spec.parameters,
        }
        for spec in specs
    ]


def build_openai_realtime_url(base_url: str, model: str) -> str:
    """Convert an HTTP(S)/WS(S) OpenAI base URL to a Realtime WebSocket URL."""
    parsed = urlparse(base_url.strip() or "https://api.openai.com/v1")
    scheme = "wss" if parsed.scheme in {"https", "wss", ""} else "ws"
    path = parsed.path.rstrip("/")
    if not path.endswith("/realtime"):
        path = f"{path}/realtime" if path else "/v1/realtime"
    query = urlencode({"model": model})
    return urlunparse((scheme, parsed.netloc or "api.openai.com", path, "", query, ""))


class OpenAIRealtimeSession(RealtimeSession):
    """Full-duplex OpenAI Realtime API session (24 kHz PCM in/out, server VAD barge-in, tools & vision)."""

    name = "openai-realtime"
    input_sample_rate = 24000
    output_sample_rate = 24000

    def __init__(
        self,
        *,
        api_key: str | None,
        model: str = DEFAULT_LIVE_MODELS["openai"],
        base_url: str = "https://api.openai.com/v1",
        voice: str = "alloy",
        audio_output: bool = True,
        ws_connect: Callable[..., Any] | None = None,
    ) -> None:
        if not api_key and ws_connect is None:
            raise RuntimeError(
                "OpenAI API key missing for live voice mode. Set OPENAI_API_KEY in ~/.config/omadive/.env."
            )
        self._api_key = api_key
        self.model = model
        self.base_url = base_url
        self.voice = voice or "alloy"
        self.audio_output = audio_output
        self._ws_connect = ws_connect
        self._ws: Any = None

    async def _send_json(self, payload: dict[str, Any]) -> None:
        if self._ws is None:
            return
        await self._ws.send(json.dumps(payload, ensure_ascii=False))

    async def connect(self, *, system_prompt: str, tools: list[ToolSpec]) -> None:
        url = build_openai_realtime_url(self.base_url, self.model)
        headers = {
            "Authorization": f"Bearer {self._api_key or ''}",
            "OpenAI-Beta": "realtime=v1",
        }
        if self._ws_connect is not None:
            self._ws = await self._ws_connect(url, additional_headers=headers)
        else:
            try:
                from websockets.asyncio.client import connect as ws_connect
            except ImportError as exc:
                raise RuntimeError(
                    "OpenAI Realtime mode requires the 'websockets' package (`pip install websockets`)."
                ) from exc
            self._ws = await ws_connect(url, additional_headers=headers)

        session_cfg: dict[str, Any] = {
            "modalities": ["audio", "text"] if self.audio_output else ["text"],
            "instructions": system_prompt,
            "voice": self.voice,
            "input_audio_format": "pcm16",
            "output_audio_format": "pcm16",
            "input_audio_transcription": {"model": "gpt-4o-mini-transcribe"},
            "turn_detection": {
                "type": "server_vad",
                "create_response": True,
                "interrupt_response": True,
            },
            "tools": tool_specs_to_openai_realtime_tools(tools),
            "tool_choice": "auto",
        }
        await self._send_json({"type": "session.update", "session": session_cfg})

    async def send_audio(self, pcm_bytes: bytes) -> None:
        if self._ws is None or not pcm_bytes:
            return
        b64 = base64.b64encode(pcm_bytes).decode("ascii")
        await self._send_json({"type": "input_audio_buffer.append", "audio": b64})

    async def send_image(self, image_bytes: bytes, *, mime_type: str = "image/jpeg") -> None:
        if self._ws is None or not image_bytes:
            return
        b64 = base64.b64encode(image_bytes).decode("ascii")
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [
                        {
                            "type": "input_image",
                            "image_url": f"data:{mime_type};base64,{b64}",
                        }
                    ],
                },
            }
        )

    async def send_text(self, text: str, *, end_of_turn: bool = True) -> None:
        if self._ws is None or not text.strip():
            return
        await self._send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": text}],
                },
            }
        )
        if end_of_turn:
            await self._send_json({"type": "response.create"})

    async def send_tool_responses(self, responses: list[ToolResponse]) -> None:
        if self._ws is None or not responses:
            return
        for tr in responses:
            await self._send_json(
                {
                    "type": "conversation.item.create",
                    "item": {
                        "type": "function_call_output",
                        "call_id": tr.call_id,
                        "output": json.dumps(tr.payload, ensure_ascii=False),
                    },
                }
            )
            if tr.image_bytes:
                await self.send_image(tr.image_bytes, mime_type=tr.image_mime_type)
        await self._send_json({"type": "response.create"})

    async def cancel_response(self) -> None:
        if self._ws is None:
            return
        with contextlib.suppress(Exception):
            await self._send_json({"type": "response.cancel"})

    async def receive(self) -> AsyncIterator[RealtimeEvent]:
        if self._ws is None:
            return
        async for raw_msg in self._ws:
            if isinstance(raw_msg, bytes):
                raw_msg = raw_msg.decode("utf-8", errors="replace")
            try:
                ev = json.loads(raw_msg)
            except json.JSONDecodeError:
                continue
            if not isinstance(ev, dict):
                continue

            ev_type = str(ev.get("type", ""))
            if ev_type in {"session.created", "session.updated"}:
                yield RealtimeEvent(kind="ready")
            elif ev_type == "input_audio_buffer.speech_started":
                # Server VAD detected user speech -> instant barge-in!
                yield RealtimeEvent(kind="interrupted")
            elif ev_type == "conversation.item.input_audio_transcription.completed":
                tx = str(ev.get("transcript") or "").strip()
                if tx:
                    yield RealtimeEvent(kind="input_transcript", text=tx)
            elif ev_type in {"response.audio.delta", "response.output_audio.delta"}:
                b64 = ev.get("delta")
                if isinstance(b64, str) and b64:
                    with contextlib.suppress(Exception):
                        yield RealtimeEvent(
                            kind="audio",
                            audio_bytes=base64.b64decode(b64),
                            sample_rate=self.output_sample_rate,
                        )
            elif ev_type in {"response.audio_transcript.delta", "response.output_audio_transcript.delta"}:
                delta = str(ev.get("delta") or "")
                if delta:
                    yield RealtimeEvent(kind="output_transcript", text=delta)
            elif ev_type in {"response.text.delta", "response.output_text.delta"}:
                delta = str(ev.get("delta") or "")
                if delta:
                    yield RealtimeEvent(kind="text", text=delta)
            elif ev_type == "response.function_call_arguments.done":
                name = str(ev.get("name") or "").strip()
                if name:
                    call_id = str(ev.get("call_id") or ev.get("item_id") or f"rt_{name}")
                    args, parse_err = _parse_tool_arguments(ev.get("arguments"))
                    yield RealtimeEvent(
                        kind="tool_call",
                        tool_calls=[ToolCall(id=call_id, name=name, arguments=args, parse_error=parse_err)],
                    )
            elif ev_type == "response.done":
                resp = ev.get("response") or {}
                status = str(resp.get("status") or "").lower() if isinstance(resp, dict) else ""
                outputs = resp.get("output") if isinstance(resp, dict) else None
                has_fn_call = isinstance(outputs, list) and any(
                    isinstance(item, dict) and item.get("type") == "function_call"
                    for item in outputs
                )
                # Only finish the conversational turn when this response wasn't an intermediate tool-call
                # or a cancelled response (so multi-round tool loops keep accumulating max_steps & audit state).
                if not has_fn_call and status != "cancelled":
                    yield RealtimeEvent(kind="turn_complete")
            elif ev_type == "error":
                err_obj = ev.get("error")
                if isinstance(err_obj, dict):
                    code = str(err_obj.get("code") or "")
                    if code == "response_cancel_not_active":
                        # Harmless race when aborting while no model response is currently streaming
                        continue
                    msg = str(err_obj.get("message") or json.dumps(err_obj, ensure_ascii=False))
                else:
                    msg = str(err_obj or "Realtime session error")
                yield RealtimeEvent(kind="error", error=msg)

    async def close(self) -> None:
        ws = self._ws
        self._ws = None
        if ws is not None:
            with contextlib.suppress(Exception):
                await ws.close()


def create_realtime_session(config: OmadiveConfig) -> RealtimeSession:
    """Create the configured real-time bidirectional voice session (Gemini Live or OpenAI Realtime)."""
    prov = config.provider.provider.lower()
    base_url = config.provider.base_url
    if prov == "auto":
        base_url = None  # never send an auto-detected cloud key to a custom base_url
        if config.resolve_api_key(provider_override="gemini"):
            prov = "gemini"
        elif config.resolve_api_key(provider_override="openai"):
            prov = "openai"
    live_model = (config.provider.live_model or "").strip() or DEFAULT_LIVE_MODELS.get(prov, "")

    if prov == "gemini":
        return GeminiLiveSession(
            api_key=config.resolve_api_key(provider_override="gemini"),
            model=live_model or DEFAULT_LIVE_MODELS["gemini"],
            temperature=config.provider.temperature,
            audio_output=config.provider.live_audio_output,
            voice_name=(config.provider.live_voice or "").strip() or None,
        )

    if prov == "openai":
        return OpenAIRealtimeSession(
            api_key=config.resolve_api_key(provider_override="openai"),
            model=live_model or DEFAULT_LIVE_MODELS["openai"],
            base_url=base_url or "https://api.openai.com/v1",
            voice=(config.provider.live_voice or "").strip() or "alloy",
            audio_output=config.provider.live_audio_output,
        )

    raise RuntimeError(
        f"Real-time live streaming (`omadive mode live`) requires provider 'gemini' or 'openai' "
        f"(current provider is '{prov}'). Switch with `omadive provider gemini` or `omadive provider openai`."
    )
