# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D101, D102, D103, D107

"""Browser-mediated ACP permission requests."""

import asyncio
import unittest

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.delegation_core.backend.harness.permissions import (
    BrowserPermission,
    BrowserPermissionBroker,
)


class BrokerTests(unittest.IsolatedAsyncioTestCase):
    async def test_the_user_selects_one_of_the_exact_offered_options(self):
        broker = BrowserPermissionBroker(timeout_seconds=5)
        choosing = asyncio.create_task(
            broker.choose(
                "session-1", {"title": "Edit src/app.py"}, [("allow-1", "allow_once"), ("deny-1", "reject_once")]
            )
        )
        await asyncio.sleep(0)
        pending = broker.pending()
        self.assertEqual(pending[0]["tool_call"]["title"], "Edit src/app.py")
        self.assertEqual(
            pending[0]["options"],
            [{"option_id": "allow-1", "kind": "allow_once"}, {"option_id": "deny-1", "kind": "reject_once"}],
        )
        broker.answer(pending[0]["id"], "allow-1")
        self.assertEqual(await choosing, "allow-1")
        self.assertEqual(broker.pending(), [])

    async def test_timeout_and_unknown_answers_are_safe(self):
        broker = BrowserPermissionBroker(timeout_seconds=0.01)
        self.assertIsNone(await broker.choose("session-1", {"title": "rm"}, [("deny", "reject_once")]))
        pending = broker.offer("session-2", {"title": "Write"}, [("allow", "allow_once")])
        with self.assertRaises(ValueError):
            broker.answer(pending.id, "not-offered")
        broker.answer(pending.id, "allow")
        self.assertEqual(pending.future.result(), "allow")

    async def test_browser_permission_uses_the_broker(self):
        broker = BrowserPermissionBroker(timeout_seconds=5)
        permission = BrowserPermission(broker)
        choosing = asyncio.create_task(
            permission.request(
                [type("Option", (), {"option_id": "deny", "kind": "reject_once"})()], "session-1", {"title": "Delete"}
            )
        )
        await asyncio.sleep(0)
        pending = broker.pending()[0]
        broker.answer(pending["id"], "deny")
        self.assertEqual(await choosing, "deny")


if __name__ == "__main__":
    unittest.main()
