# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Framework-neutral, single-user broker for explicit browser approval of agent permissions."""

from __future__ import annotations

import asyncio
import concurrent.futures
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass
class PendingPermission:
    """One exact agent permission request awaiting a browser decision."""

    id: str
    session_id: str
    tool_call: dict
    options: list[dict]
    future: concurrent.futures.Future


class BrowserPermissionBroker:
    """Broker between agent permission requests and an authenticated browser."""

    def __init__(self, timeout_seconds: float = 120.0):
        """Keep pending requests in memory and deny anything unanswered after the timeout."""
        self.timeout_seconds = timeout_seconds
        self.requests: dict[str, PendingPermission] = {}
        self.lock = threading.Lock()

    def offer(
        self, session_id: str, tool_call: Mapping[str, Any], options: Sequence[tuple[str, str]]
    ) -> PendingPermission:
        """Publish one request without granting it; option IDs are checked again at answer time."""
        pending = PendingPermission(
            id=uuid.uuid4().hex,
            session_id=session_id,
            tool_call=dict(tool_call),
            options=[{"option_id": option_id, "kind": kind} for option_id, kind in options],
            future=concurrent.futures.Future(),
        )
        with self.lock:
            self.requests[pending.id] = pending
        return pending

    def pending(self) -> list[dict]:
        """Return request details, excluding the internal future."""
        with self.lock:
            requests = list(self.requests.values())
        return [
            {
                "id": request.id,
                "session_id": request.session_id,
                "tool_call": request.tool_call,
                "options": list(request.options),
            }
            for request in requests
        ]

    def answer(self, request_id: str, option_id: str) -> None:
        """Resolve one pending request to an offered option, never to an arbitrary client string."""
        with self.lock:
            request = self.requests.get(request_id)
        if request is None:
            raise LookupError("Unknown or expired permission request")
        if option_id not in {option["option_id"] for option in request.options}:
            raise ValueError("The selected option was not offered for this permission request")
        if not request.future.done():
            request.future.set_result(option_id)

    async def choose(
        self, session_id: str, tool_call: Mapping[str, Any], options: Sequence[tuple[str, str]]
    ) -> str | None:
        """Wait for the browser's exact selection; return ``None`` (cancel/deny) on timeout."""
        pending = self.offer(session_id, tool_call, options)
        try:
            return await asyncio.to_thread(pending.future.result, self.timeout_seconds)
        except (TimeoutError, concurrent.futures.TimeoutError):
            return None
        finally:
            with self.lock:
                self.requests.pop(pending.id, None)


BROWSER_PERMISSIONS = BrowserPermissionBroker()
