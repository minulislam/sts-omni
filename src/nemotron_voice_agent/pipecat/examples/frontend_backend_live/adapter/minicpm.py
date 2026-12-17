# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The direct MiniCPM-o realtime frontend and its strict transcript boundary."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import json
import math
import os
import re
import struct
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Self
from urllib.parse import urlencode

import websockets
from loguru import logger
from pipecat.frames.frames import InputAudioRawFrame
from pydantic import Field, field_validator

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.readiness import EndpointReadiness
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.serializer import LiveFrameSerializer
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.summary import (
    acknowledgement,
    completion,
    progress,
)
from nemotron_voice_agent.pipecat.runtime.gateways.live.protocol import SessionConfig
from nemotron_voice_agent.pipecat.shared.strict_settings import Seconds, StrictSettings

if TYPE_CHECKING:
    from nemotron_voice_agent.pipecat.runtime.gateways.live.ports import DelegationPort, MediaConnection, SessionPort


class MiniCpmSettings(StrictSettings):
    """Validated ``frontend.minicpm`` settings for a self-hosted realtime gateway."""

    base_url: str
    model: str = "MiniCPM-o-4.5-Realtime"
    api_key_env: str | None = None
    request_timeout_seconds: Seconds = 10.0
    max_transcript_chars: int = Field(default=16_000, ge=128, le=64_000)
    require_transcript_review: bool = True
    display_label: str = "MiniCPM-o"
    client_tool_timeout_seconds: Seconds = 60.0

    @field_validator("base_url")
    @classmethod
    def http_base_url(cls, value: str) -> str:
        """Require an HTTP base URL so the matching WebSocket scheme is unambiguous."""
        if not value.startswith(("http://", "https://")):
            raise ValueError("must be an http(s) base URL")
        return value.rstrip("/")

    @field_validator("model", "api_key_env")
    @classmethod
    def nonempty_optional_names(cls, value: str | None) -> str | None:
        """Reject blank model and environment-variable names."""
        if value is not None and not value.strip():
            raise ValueError("must not be blank")
        return value

    @classmethod
    def parse(cls, block: Mapping[str, Any], *, pick: Any, message_text: Any) -> Self:
        """Validate one adapter block; the shared helpers are unused by this self-contained protocol."""
        del pick, message_text
        return cls.model_validate(block)

    def websocket_url(self, mode: str) -> str:
        """Return the public realtime URL for ``audio`` or ``chat`` mode."""
        if mode not in {"audio", "chat"}:
            raise ValueError("MiniCPM-o mode must be audio or chat")
        scheme = "wss" if self.base_url.startswith("https://") else "ws"
        base = self.base_url.removeprefix("http://").removeprefix("https://")
        return f"{scheme}://{base}/v1/realtime?{urlencode({'mode': mode})}"

    def authorization(self) -> dict[str, str]:
        """Return the configured bearer header without ever exposing its value in descriptions."""
        if self.api_key_env is None:
            return {}
        value = os.environ.get(self.api_key_env)
        if not value:
            raise RuntimeError(f"MiniCPM-o credential environment variable {self.api_key_env} is not set")
        return {"Authorization": f"Bearer {value}"}

    def describe(self) -> dict:
        """Return public adapter information with no credential names or values."""
        return {"base_url": self.base_url, "model": self.model, "transport": "websocket"}


class TranscriptAccumulator:
    """Collect only complete ``user_transcript`` objects; partial model text is never executable."""

    def __init__(self, max_chars: int = 16_000):
        """Bound incomplete output so a malformed model response cannot grow forever."""
        self.max_chars = max_chars
        self.buffer = ""
        self.decoder = json.JSONDecoder()

    def push(self, delta: str) -> list[str]:
        """Return validated transcripts completed by ``delta``, refusing every other object shape."""
        self.buffer += delta
        if len(self.buffer) > self.max_chars:
            self.buffer = ""
            raise ValueError("MiniCPM-o incomplete transcript exceeded its size limit")
        transcripts = []
        while self.buffer.strip():
            self.buffer = self.buffer.lstrip()
            try:
                value, end = self.decoder.raw_decode(self.buffer)
            except json.JSONDecodeError:
                break
            if (
                not isinstance(value, dict)
                or set(value) != {"type", "text"}
                or value.get("type") != "user_transcript"
                or not isinstance(value.get("text"), str)
                or not value["text"].strip()
            ):
                self.buffer = ""
                raise ValueError("MiniCPM-o emitted an invalid transcript proposal")
            transcripts.append(value["text"].strip())
            self.buffer = self.buffer[end:]
        return transcripts

    def partial_text(self) -> str:
        """Return display-only text from an incomplete proposal, or an empty string when none is available."""
        match = re.search(r'"text"\s*:\s*"', self.buffer)
        if match is None:
            return ""
        raw = []
        escaped = False
        for char in self.buffer[match.end() :]:
            if char == '"' and not escaped:
                break
            raw.append(char)
            escaped = char == "\\" and not escaped
            if char != "\\":
                escaped = False
        text = "".join(raw)
        with contextlib.suppress(json.JSONDecodeError):
            text = json.loads(f'"{text}"')
        return text[:1000]


def model_audio_to_pcm16(audio: str) -> bytes:
    """Decode base64 little-endian float32 audio, clipping non-finite and out-of-range samples."""
    raw = base64.b64decode(audio, validate=True)
    if len(raw) % 4:
        raise ValueError("MiniCPM-o float32 audio has a partial sample")
    samples = []
    for (sample,) in struct.iter_unpack("<f", raw):
        if not math.isfinite(sample):
            sample = 0.0
        sample = max(-1.0, min(1.0, sample))
        samples.append(max(-32768, min(32767, int(sample * 32768))))
    return b"".join(struct.pack("<h", sample) for sample in samples)


def pcm16_to_model_audio(audio: bytes) -> str:
    """Encode little-endian PCM16 as the base64 float32 mono audio expected by MiniCPM-o."""
    if len(audio) % 2:
        raise ValueError("PCM16 audio has a partial sample")
    raw = b"".join(struct.pack("<f", sample / 32768) for (sample,) in struct.iter_unpack("<h", audio))
    return base64.b64encode(raw).decode()


def message_phase(item: dict) -> str:
    """Read the public message phase without importing the backend's internal delegation package."""
    return item.get("phase") or ("commentary" if item.get("is_progress") else "final_answer")


def message_text(item: dict) -> str:
    """Read text parts from one Responses message in their existing order."""
    return "\n".join(str(part.get("text") or "") for part in item.get("content", []) if isinstance(part, dict)).strip()


TRANSCRIBER_PROMPT = """You are the speech transcription boundary for a coding assistant.
For each user utterance, output exactly one JSON object and nothing else:
{"type":"user_transcript","text":"the user's complete instruction"}
Preserve file names, numbers, punctuation, and technical terms. Never answer the instruction, never call a tool,
and never invent an action. If the speech is unintelligible, output no object. Do not generate audio.
"""


class MiniCpmAdapter:
    """Serve a primary WebSocket session directly through MiniCPM-o realtime and chat modes."""

    Settings: ClassVar[type[MiniCpmSettings]] = MiniCpmSettings

    def __init__(
        self,
        config: SessionConfig,
        transport: str,
        connection: MediaConnection | None,
        *,
        settings: MiniCpmSettings,
    ):
        """Hold one session's configuration; no network connection is opened until ``start``."""
        self.config, self.transport, self.connection, self.settings = config, transport, connection, settings
        self.session: SessionPort | None = None
        self.delegation: DelegationPort | None = None
        self.serializer: LiveFrameSerializer | None = None
        self.model = None
        self.transcript = TranscriptAccumulator(settings.max_transcript_chars)
        self.ready = asyncio.Event()
        self.muted = False
        self.closed = False
        self.input_ms = config.input_ms if hasattr(config, "input_ms") else 0
        self.active_delegation: str | None = None
        self.spoken_final_for: str | None = None
        self.proposal_number = 0
        self.tasks: set[asyncio.Task] = set()
        self.speech_tasks: set[asyncio.Task] = set()
        self.extra_instructions: list[str] = []

    @classmethod
    def from_config(
        cls,
        session: SessionConfig,
        transport: str,
        connection: MediaConnection | None,
        settings: MiniCpmSettings,
        catalog: Any,
    ) -> MiniCpmAdapter:
        """Build the direct adapter, refusing transports that this implementation does not serve."""
        del catalog
        if transport != "websocket" or connection is not None:
            raise ValueError("The MiniCPM-o direct adapter supports the primary WebSocket transport only")
        return cls(session, transport, connection, settings=settings)

    @classmethod
    def describe(cls, settings: MiniCpmSettings, catalog: Any) -> dict:
        """Describe the adapter without credentials or internal state."""
        del catalog
        return {"frontend": {"adapter": "minicpm", **settings.describe()}, "speech": {"tts_mode": "minicpm-chat"}}

    @classmethod
    def readiness(cls, settings: MiniCpmSettings, catalog: Any) -> EndpointReadiness:
        """Check that the configured self-hosted gateway accepts connections before admitting a session."""
        del catalog
        return EndpointReadiness({"minicpm": settings.base_url})

    async def start(self, session: SessionPort, delegation: DelegationPort) -> None:
        """Connect the full-duplex transcription channel and start the browser/model receive loops."""
        if self.session is not None:
            raise RuntimeError("MiniCPM-o adapter has already started")
        self.session, self.delegation = session, delegation
        self.serializer = LiveFrameSerializer(session.socket, session, 16_000)
        delegation.listen(self)
        self.model = await websockets.connect(
            self.settings.websocket_url("audio"),
            additional_headers=self.settings.authorization(),
            open_timeout=self.settings.request_timeout_seconds,
            close_timeout=self.settings.request_timeout_seconds,
            max_size=2**22,
        )
        self._track(self._guard(self._model_loop()), self.tasks)
        self._track(self._guard(self._browser_loop()), self.tasks)

    def _track(self, awaitable, group: set[asyncio.Task]) -> asyncio.Task:
        """Start and retain one task so shutdown and stale-playback cancellation are deterministic."""
        task = asyncio.create_task(awaitable)
        group.add(task)
        task.add_done_callback(group.discard)
        return task

    async def _guard(self, awaitable) -> None:
        """Turn an unexpected receive-loop failure into a visible fatal session error."""
        try:
            await awaitable
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("MiniCPM-o realtime session failed")
            if self.session is not None and not self.closed:
                await self.session.report_error(f"MiniCPM-o realtime session failed: {exc}", fatal=True)
                self.session.request_close("connection_lost")

    async def _send(self, message: dict, connection=None) -> None:
        """Send one JSON realtime event on the command channel or a supplied speech channel."""
        await (connection or self.model).send(json.dumps(message))

    async def _model_loop(self) -> None:
        """Initialize after queue assignment, then consume model events until the server closes."""
        async for raw in self.model:
            event = json.loads(raw)
            kind = event.get("type")
            if kind == "session.queue_done":
                instructions = self.config.instructions or TRANSCRIBER_PROMPT
                await self._send(
                    {
                        "type": "session.init",
                        "payload": {
                            "system_prompt": instructions,
                            "config": {"generate_audio": False, "tts_enabled": False},
                        },
                    }
                )
            elif kind == "session.created":
                self.ready.set()
            elif kind == "session.closed":
                break
            else:
                await self._handle_model_event(event)

    async def _browser_loop(self) -> None:
        """Forward unmuted caller PCM to the model while maintaining the Live input media clock."""
        await self.ready.wait()
        while not self.closed:
            incoming = await self.session.socket.receive()
            if incoming.get("type") == "websocket.disconnect":
                self.session.request_close("remote_hangup")
                return
            data = incoming.get("bytes") if incoming.get("bytes") is not None else incoming.get("text")
            if data is None:
                continue
            frame = await self.serializer.deserialize(data)
            if not isinstance(frame, InputAudioRawFrame):
                continue
            self.input_ms += len(frame.audio) * 1000 // (16_000 * 2)
            await self.session.advance_input_clock(self.input_ms)
            if self.muted or not frame.audio:
                continue
            await self._send(
                {
                    "type": "input.append",
                    "input": {"audio": pcm16_to_model_audio(frame.audio), "force_listen": False},
                }
            )

    async def _handle_model_event(self, event: dict) -> None:
        """Validate text proposals and stop stale playback when the model listens for a new turn."""
        kind = event.get("type")
        if kind == "error":
            detail = event.get("error", {})
            await self.session.report_error(str(detail.get("message") or detail)[:500])
            return
        if kind != "response.output.delta":
            return
        if event.get("kind") == "listen":
            self.stop_speaking()
            return
        if event.get("kind") != "text":
            return
        try:
            transcripts = self.transcript.push(str(event.get("text") or ""))
        except ValueError as exc:
            await self.session.report_error(str(exc))
            return
        for text in transcripts:
            self.stop_speaking()
            self.proposal_number += 1
            proposal_id = f"speech-{self.proposal_number}"
            await self.session.emit(
                "session.input_transcript.delta",
                delta=text + " ",
                start_ms=self.input_ms,
                end_ms=self.input_ms,
                final=True,
            )
            if self.settings.require_transcript_review:
                await self.session.emit(
                    "session.input_transcript.completed",
                    text=text,
                    proposal_id=proposal_id,
                    start_ms=self.input_ms,
                    end_ms=self.input_ms,
                )
            else:
                await self._delegate_transcript(text)
        if not transcripts and self.settings.require_transcript_review and (partial := self.transcript.partial_text()):
            await self.session.emit(
                "session.input_transcript.delta",
                delta=partial,
                start_ms=self.input_ms,
                end_ms=self.input_ms,
                provisional=True,
            )

    async def _delegate_transcript(self, text: str) -> None:
        """Serialize one finalized instruction per session; model text never reaches any tool directly."""
        if self.active_delegation is not None:
            await self.session.report_error("A coding task is already active; cancel it before sending another.")
            return
        item = {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}
        try:
            self.active_delegation = await self.delegation.delegate([item])
            self.spoken_final_for = None
            self._schedule_speech(acknowledgement())
        except Exception as exc:
            await self.session.report_error(f"The coding agent refused the request: {exc}")

    def on_delegation_event(self, delegation_id: str, event: dict) -> None:
        """Speak only concise completion notices; full agent output stays in the text interface."""
        kind = event.get("type")
        if self.active_delegation is None and kind == "response.created":
            self.active_delegation = delegation_id
        if delegation_id != self.active_delegation:
            return
        if kind == "response.output_item.done":
            item = event.get("item", {})
            if item.get("type") != "message":
                return
            text = message_text(item).strip()
            if not text:
                return
            if message_phase(item) == "final_answer":
                self.spoken_final_for = delegation_id
                self._schedule_speech(completion("completed"))
            else:
                self._schedule_speech(progress(text))
        elif kind in {"response.completed", "response.incomplete", "response.failed", "response.cancelled"}:
            if kind == "response.completed":
                if self.spoken_final_for != delegation_id:
                    self._schedule_speech(completion("completed"))
            elif kind == "response.cancelled":
                self._schedule_speech(completion("cancelled"))
            else:
                self._schedule_speech(completion("failed"))
            self.active_delegation = None
            self.spoken_final_for = None

    def on_delegation_lost(self, delegation_id: str) -> None:
        """Forget a lost delegation and report that its result cannot be recovered on this attachment."""
        if delegation_id == self.active_delegation:
            self.active_delegation = None
            if self.session is not None:
                self._track(self.session.report_error("The coding-agent event stream was lost."), self.tasks)

    def _schedule_speech(self, text: str) -> None:
        """Replace any obsolete speech with one new concise spoken response."""
        if self.serializer is None:
            return
        self.stop_speaking()
        self._track(self._speak(text), self.speech_tasks)

    def stop_speaking(self) -> None:
        """Cancel only model playback; never cancel the coding agent's running workspace tools."""
        for task in tuple(self.speech_tasks):
            task.cancel()

    async def _speak(self, text: str) -> None:
        """Use a separate MiniCPM-o chat session to speak a server-authored concise response."""
        await self.session.emit(
            "session.output_transcript.delta",
            delta=text + " ",
            start_ms=self.input_ms,
            end_ms=self.input_ms,
        )
        async with websockets.connect(
            self.settings.websocket_url("chat"),
            additional_headers=self.settings.authorization(),
            open_timeout=self.settings.request_timeout_seconds,
            close_timeout=self.settings.request_timeout_seconds,
            max_size=2**22,
        ) as speech:
            async for raw in speech:
                event = json.loads(raw)
                kind = event.get("type")
                if kind == "session.queue_done":
                    await self._send({"type": "session.init", "payload": {}}, speech)
                elif kind == "session.created":
                    await self._send(
                        {
                            "type": "input.append",
                            "input": {
                                "messages": [
                                    {
                                        "role": "system",
                                        "content": (
                                            "Repeat the user's text exactly as natural spoken English. Add nothing."
                                        ),
                                    },
                                    {"role": "user", "content": text},
                                ],
                                "streaming": True,
                                "tts": {"enabled": True},
                            },
                        },
                        speech,
                    )
                elif kind == "response.output.delta" and event.get("kind") == "audio":
                    pcm = model_audio_to_pcm16(event["audio"])
                    await self.serializer.send(pcm, 24_000)
                elif kind == "response.done":
                    return
                elif kind == "error":
                    raise RuntimeError(str(event.get("error", {}).get("message") or "MiniCPM-o speech failed"))

    async def set_muted(self, muted: bool) -> None:
        """Stop or resume forwarding caller audio without closing the coding-agent session."""
        self.muted = muted

    async def append_instructions(
        self, text: str, client_event_id: str | None = None, delegation_id: str | None = None
    ) -> None:
        """Retain steering for the next model session and interrupt current playback."""
        del client_event_id, delegation_id
        self.extra_instructions.append(text)
        self.stop_speaking()

    async def append_thinking(
        self, text: str, client_event_id: str | None = None, delegation_id: str | None = None
    ) -> None:
        """Cancel pending acknowledgement speech; direct mode has no separate hidden model context."""
        del text, client_event_id, delegation_id
        self.stop_speaking()

    async def append_commentary(
        self, text: str, client_event_id: str | None = None, delegation_id: str | None = None
    ) -> None:
        """Speak application-authored commentary without sending it to the coding agent."""
        del client_event_id, delegation_id
        if text.strip():
            self._schedule_speech(text.strip())

    def typed(self, text: str) -> None:
        """Accept the gateway's reviewed typed message as user input and interrupt obsolete playback."""
        del text
        self.stop_speaking()
        self._schedule_speech(acknowledgement())

    async def history(self) -> dict:
        """Return non-sensitive frontend state for diagnostics."""
        return {
            "frontend": {
                "adapter": "minicpm",
                "model": self.settings.model,
                "active_delegation": self.active_delegation,
                "muted": self.muted,
            }
        }

    async def close(self) -> None:
        """Close both realtime modes and cancel every outstanding receive or playback task."""
        if self.closed:
            return
        self.closed = True
        self.stop_speaking()
        for task in tuple(self.tasks):
            task.cancel()
        if self.model is not None:
            try:
                await self._send({"type": "session.close", "reason": "user_stop"})
            except Exception:
                logger.debug("MiniCPM-o command channel was already closed")
            await self.model.close()
        if self.tasks:
            await asyncio.gather(*tuple(self.tasks), return_exceptions=True)
        if self.speech_tasks:
            await asyncio.gather(*tuple(self.speech_tasks), return_exceptions=True)
