# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Answers to agent permission requests: reject all, or ask the authenticated browser."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from nemotron_voice_agent.core.permission_broker import BROWSER_PERMISSIONS, BrowserPermissionBroker

# The option kinds that decline, the narrowest first (ACP's PermissionOptionKind).
DECLINING = ("reject_once", "reject_always")


class Reject:
    """``reject``: decline every request, or answer it cancelled when no option declines."""

    def choose(self, options: Sequence[tuple[str, str]]) -> str | None:
        """Return the id of the narrowest declining option, else ``None`` (cancelled)."""
        by_kind = {kind: option_id for option_id, kind in reversed(options)}
        return next((by_kind[kind] for kind in DECLINING if kind in by_kind), None)


class BrowserPermission:
    """ACP permission answer that asks the authenticated browser instead of auto-approving."""

    def __init__(self, broker: BrowserPermissionBroker | None = None):
        """Use the process-wide single-user broker unless a test supplies an isolated one."""
        self.broker = broker or BROWSER_PERMISSIONS

    def choose(self, options: Sequence[tuple[str, str]]) -> str | None:
        """Keep the synchronous fallback safe: asynchronous client code calls ``request`` instead."""
        del options
        return None

    async def request(self, options: list, session_id: str, tool_call: Any) -> str | None:
        """Ask the browser with the exact ACP tool card and option IDs."""
        if hasattr(tool_call, "model_dump"):
            details = tool_call.model_dump(by_alias=True)
        elif isinstance(tool_call, Mapping):
            details = dict(tool_call)
        else:
            details = {"title": str(tool_call)}
        return await self.broker.choose(
            session_id,
            details,
            [(option.option_id, str(option.kind)) for option in options],
        )
