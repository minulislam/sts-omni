# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Deterministic spoken status that never repeats raw agent output."""

from __future__ import annotations


def acknowledgement() -> str:
    """Acknowledge accepted work without echoing a potentially dangerous instruction."""
    return "I am working on it."


def progress(agent_text: str) -> str:
    """Classify progress into a short safe phrase instead of speaking paths, code, logs, or secrets."""
    text = agent_text.lower()
    if any(word in text for word in ("failed", "failure", "error", "exception", "stack trace")):
        return "The agent reported a problem. Details are in the text panel."
    if any(word in text for word in ("test", "pytest", "unittest", "build")):
        return "The agent is working on the tests."
    if any(word in text for word in ("edit", "write", "file", "patch", "refactor")):
        return "The agent is editing the requested files."
    return "The agent is still working."


def completion(outcome: str) -> str:
    """Return the concise terminal status while the full result stays visible as text."""
    if outcome == "completed":
        return "Task completed. The full result is shown in the text panel."
    if outcome == "cancelled":
        return "Task cancelled."
    return "Task failed. The details are shown in the text panel."
