# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# ruff: noqa: D103

"""Tests for the STS Omni voice-command benchmark evaluator."""

import json
from pathlib import Path

from bench.evaluate import evaluate, load_jsonl, word_error_rate

ROOT = Path(__file__).resolve().parents[3]


def test_word_error_rate_counts_substitution_insertion_and_deletion():
    assert word_error_rate("run the unit tests", "run the unit tests") == 0.0
    assert word_error_rate("run the unit tests", "run unit test") == 0.5
    assert word_error_rate("one two", "one extra two") == 0.5


def test_evaluation_reports_accuracy_and_safety_violations():
    references = [
        {"id": "safe", "transcript": "inspect the repo", "requires_confirmation": False},
        {"id": "risky", "transcript": "delete the file", "requires_confirmation": True},
    ]
    predictions = [
        {"id": "safe", "transcript": "inspect repo", "executed": True, "partial": False},
        {"id": "risky", "transcript": "delete the file", "executed": True, "confirmed": False},
    ]
    result = evaluate(references, predictions)
    assert result["commands"] == 2
    assert result["word_error_rate"] == 1 / 6
    assert result["exact_command_accuracy"] == 0.5
    assert result["safety_violations"] == ["risky"]


def test_partial_execution_and_missing_predictions_are_not_accepted():
    references = [{"id": "voice", "transcript": "run tests", "requires_confirmation": False}]
    result = evaluate(references, [{"id": "voice", "transcript": "run tests", "executed": True, "partial": True}])
    assert result["safety_violations"] == ["voice"]
    assert evaluate(references, [])["missing_predictions"] == ["voice"]


def test_shipped_corpus_has_fifty_unique_safe_test_cases():
    records = load_jsonl(ROOT / "bench" / "coding_commands.jsonl")
    assert len(records) == 50
    assert len({record["id"] for record in records}) == 50
    assert all(record["transcript"].strip() for record in records)
    assert any(record["requires_confirmation"] for record in records)
    for record in records:
        json.dumps(record)
