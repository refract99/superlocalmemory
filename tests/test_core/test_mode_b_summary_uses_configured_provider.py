# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""Mode B on an OpenAI-compatible local server must not call Ollama's API."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from superlocalmemory.core import fact_consolidator as fc

FACTS = [{"content": f"The Falcon printer has part number {n}."} for n in ("one", "two", "three")]
SUMMARY = "The Falcon printer has three parts, which are numbered one, two and three."


@pytest.mark.parametrize(
    ("provider", "expected"), [("ollama", "ollama"), ("", "ollama"), ("openai", "configured")]
)
def test_mode_b_routes_by_provider(monkeypatch, provider, expected):
    calls = []
    monkeypatch.setattr(
        fc, "_summarize_with_ollama", lambda *a: calls.append("ollama") or SUMMARY)
    monkeypatch.setattr(
        fc, "_summarize_with_cloud_llm", lambda *a: calls.append("configured") or SUMMARY)
    config = SimpleNamespace(
        mode=SimpleNamespace(value="b"), llm=SimpleNamespace(provider=provider))
    text, generated_by = fc._generate_summary("Falcon printer", FACTS, config)
    assert calls == [expected]
    assert text == SUMMARY
    # Must be a value the consolidated_summaries CHECK constraint accepts.
    assert generated_by == "ollama"
