# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""The direct MiniCPM-o frontend: strict transcript proposals and audio conversion."""

import base64
import math
import os
import unittest
from unittest.mock import patch

from nemotron_voice_agent.pipecat.examples.frontend_backend_live import factory
from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.minicpm import (
    MiniCpmAdapter,
    MiniCpmSettings,
    TranscriptAccumulator,
    model_audio_to_pcm16,
    pcm16_to_model_audio,
)
from nemotron_voice_agent.pipecat.runtime.gateways.live.protocol import SessionConfig


class TranscriptAccumulatorTests(unittest.TestCase):
    def test_partial_model_text_never_becomes_an_instruction(self):
        transcript = TranscriptAccumulator()
        self.assertEqual(transcript.push('{"type":"user_transcript","text":"Inspect'), [])
        self.assertEqual(transcript.push(' the repo and run tests."}'), ["Inspect the repo and run tests."])

    def test_several_complete_instructions_are_returned_in_order(self):
        transcript = TranscriptAccumulator()
        text = '{"type":"user_transcript","text":"First request."}\n{"type":"user_transcript","text":"Second request."}'
        self.assertEqual(transcript.push(text), ["First request.", "Second request."])

    def test_wrong_or_ambiguous_model_objects_are_refused(self):
        for text in (
            '{"type":"assistant_response","text":"Do not delegate this."}',
            '{"type":"user_transcript","text":""}',
            '{"type":"user_transcript","text":"Extra","tool":"shell"}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                TranscriptAccumulator().push(text)

    def test_unbounded_incomplete_output_is_refused(self):
        transcript = TranscriptAccumulator(max_chars=32)
        with self.assertRaisesRegex(ValueError, "incomplete transcript"):
            transcript.push('{"type":"user_transcript","text":"this is too long')


class AudioConversionTests(unittest.TestCase):
    def test_model_float_audio_is_safely_clipped_to_pcm16(self):
        audio = base64.b64encode(
            b"".join(__import__("struct").pack("<f", sample) for sample in (-2.0, -0.5, 0.0, 0.5, 2.0, math.nan))
        ).decode()
        pcm = model_audio_to_pcm16(audio)
        samples = [value[0] for value in __import__("struct").iter_unpack("<h", pcm)]
        self.assertEqual(samples, [-32768, -16384, 0, 16384, 32767, 0])

    def test_pcm16_round_trip_uses_little_endian_float32(self):
        pcm = b"\x00\x00\x00\xc0\x00\x40"
        encoded = pcm16_to_model_audio(pcm)
        self.assertEqual(model_audio_to_pcm16(encoded), pcm)


class SettingsTests(unittest.TestCase):
    def test_websocket_url_and_credentials_are_derived_without_exposing_secrets(self):
        settings = MiniCpmSettings.parse(
            {"base_url": "http://minicpm-o:8000", "model": "MiniCPM-o-4.5-Realtime", "api_key_env": "MINICPM_API_KEY"},
            pick=None,
            message_text=None,
        )
        self.assertEqual(settings.websocket_url("audio"), "ws://minicpm-o:8000/v1/realtime?mode=audio")
        self.assertEqual(settings.websocket_url("chat"), "ws://minicpm-o:8000/v1/realtime?mode=chat")
        self.assertNotIn("api_key", settings.describe())

    def test_shared_factory_settings_are_accepted(self):
        settings = MiniCpmSettings.parse(
            {
                "base_url": "http://minicpm-o:8006",
                "display_label": "delegation_core",
                "client_tool_timeout_seconds": 60.0,
            },
            pick=None,
            message_text=None,
        )
        self.assertEqual(settings.display_label, "delegation_core")
        self.assertEqual(settings.client_tool_timeout_seconds, 60.0)

    def test_non_http_and_unknown_settings_are_refused(self):
        for block in (
            {"base_url": "ws://minicpm-o:8000", "model": "model"},
            {"base_url": "http://minicpm-o:8000", "model": "model", "unknown": True},
        ):
            with self.subTest(block=block), self.assertRaises(ValueError):
                MiniCpmSettings.parse(block, pick=None, message_text=None)


class FakeSession:
    def __init__(self):
        self.input_ms = 100
        self.events = []
        self.errors = []

    async def emit(self, kind, **fields):
        self.events.append((kind, fields))

    async def report_error(self, message, **fields):
        self.errors.append(message)


class FakeDelegation:
    def __init__(self):
        self.requests = []

    async def delegate(self, items):
        self.requests.append(items)
        return "delegation-1"

    def test_the_direct_compose_switch_selects_minicpm_and_kimi(self):
        with patch.dict(os.environ, {"STS_OMNI_CLIENT": "true"}):
            config = factory.example_config()
        self.assertEqual(config.frontend.adapter, "minicpm")
        self.assertEqual(config.core["backend"]["adapter"], "harness")
        self.assertEqual(config.core["backend"]["harness"]["command"], ["kimi", "acp"])
        self.assertEqual(config.core["backend"]["harness"]["permission"], "browser")


class AdapterTests(unittest.IsolatedAsyncioTestCase):
    def build(self, review=False):
        settings = MiniCpmSettings(base_url="http://minicpm-o:8000", require_transcript_review=review)
        adapter = MiniCpmAdapter(SessionConfig(model="live-1"), "websocket", None, settings=settings)
        adapter.session = FakeSession()
        adapter.delegation = FakeDelegation()
        return adapter

    async def test_only_a_complete_valid_transcript_is_delegated(self):
        adapter = self.build()
        await adapter._handle_model_event(
            {"type": "response.output.delta", "kind": "text", "text": '{"type":"user_transcript","text":"Inspect'}
        )
        self.assertEqual(adapter.delegation.requests, [])
        await adapter._handle_model_event(
            {"type": "response.output.delta", "kind": "text", "text": ' the repository."}'}
        )
        self.assertEqual(len(adapter.delegation.requests), 1)
        item = adapter.delegation.requests[0][0]
        self.assertEqual(item["content"][0]["text"], "Inspect the repository.")
        self.assertEqual(adapter.session.events[0][0], "session.input_transcript.delta")

    async def test_review_mode_emits_a_proposal_without_delegating(self):
        adapter = self.build(review=True)
        await adapter._handle_model_event(
            {
                "type": "response.output.delta",
                "kind": "text",
                "text": '{"type":"user_transcript","text":"Review this before sending."}',
            }
        )
        self.assertEqual(adapter.delegation.requests, [])
        completed = [event for event in adapter.session.events if event[0] == "session.input_transcript.completed"]
        self.assertEqual(completed[0][1]["text"], "Review this before sending.")

    async def test_review_mode_shows_provisional_text_without_delegating(self):
        adapter = self.build(review=True)
        await adapter._handle_model_event(
            {"type": "response.output.delta", "kind": "text", "text": '{"type":"user_transcript","text":"Inspect the'}
        )
        self.assertEqual(adapter.delegation.requests, [])
        provisional = [event for event in adapter.session.events if event[1].get("provisional")]
        self.assertEqual(provisional[0][1]["delta"], "Inspect the")

    async def test_invalid_model_output_is_an_error_not_a_tool_call(self):
        adapter = self.build()
        await adapter._handle_model_event(
            {
                "type": "response.output.delta",
                "kind": "text",
                "text": '{"type":"tool_call","name":"shell","arguments":{"command":"whoami"}}',
            }
        )
        self.assertEqual(adapter.delegation.requests, [])
        self.assertEqual(len(adapter.session.errors), 1)

    def test_webrtc_is_explicitly_refused(self):
        settings = MiniCpmSettings(base_url="http://minicpm-o:8000")
        with self.assertRaisesRegex(ValueError, "WebSocket"):
            MiniCpmAdapter.from_config(SessionConfig(model="live-1"), "webrtc", object(), settings, None)


if __name__ == "__main__":
    unittest.main()
