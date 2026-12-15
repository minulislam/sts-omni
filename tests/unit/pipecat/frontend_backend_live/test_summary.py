# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D103

"""Tests for deterministic, non-sensitive spoken agent progress."""

from nemotron_voice_agent.pipecat.examples.frontend_backend_live.adapter.summary import (
    acknowledgement,
    completion,
    progress,
)


def test_acknowledgement_does_not_repeat_the_instruction():
    assert acknowledgement() == "I am working on it."
    assert "delete" not in acknowledgement()


def test_progress_never_speaks_code_paths_or_raw_agent_output():
    raw = "Editing /Users/alice/secret-project/app.py\n```python\nAPI_KEY='secret-value'\n```"
    spoken = progress(raw)
    assert spoken == "The agent is editing the requested files."
    for sensitive in ("alice", "secret-value", "API_KEY", "```", "app.py"):
        assert sensitive not in spoken


def test_progress_reports_tests_failures_and_generic_work():
    assert progress("Running the unit tests") == "The agent is working on the tests."
    assert (
        progress("The build failed with a stack trace")
        == "The agent reported a problem. Details are in the text panel."
    )
    assert progress("Thinking about the request") == "The agent is still working."


def test_completion_is_short_and_points_to_the_full_text():
    assert completion("completed") == "Task completed. The full result is shown in the text panel."
    assert completion("failed") == "Task failed. The details are shown in the text panel."
    assert completion("cancelled") == "Task cancelled."
