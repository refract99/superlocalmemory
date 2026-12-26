# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""A sentence stored with its speaker's label is still that speaker's sentence."""

from __future__ import annotations

import pytest

from superlocalmemory.encoding.coverage_facts import source_segments
from superlocalmemory.encoding.source_fidelity import check_fact_against_source

CHAT = (
    "User: Did the backup work?\n"
    "Assistant: Yes. The nightly backup finished on the garage server without errors.\n"
    "- I'll check it again, but the old disk stays offline."
)


def test_every_coverage_segment_passes_the_fidelity_check():
    segments = source_segments(CHAT)
    assert any(s.startswith("[Assistant]: ") for s in segments)
    for segment in segments:
        assert check_fact_against_source(segment, CHAT).ok, segment


@pytest.mark.parametrize(
    "fact",
    [
        "[Assistant]: Did the backup work?",  # the user's words
        "[Hermes]: The nightly backup finished on the garage server without errors.",
        "[Assistant]: The nightly backup finished on the garage server with errors.",
        "[Assistant]: The weekly backup finished on the garage server without errors.",
    ],
)
def test_wrong_speaker_or_changed_words_still_fail(fact):
    assert not check_fact_against_source(fact, CHAT).ok
