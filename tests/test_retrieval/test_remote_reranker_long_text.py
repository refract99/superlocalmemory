# Copyright (c) 2026 Varun Pratap Bhardwaj / Qualixar
# Licensed under AGPL-3.0-or-later - see LICENSE file
"""One text over the endpoint's token limit must not switch reranking off."""

from __future__ import annotations

import time

import pytest

from superlocalmemory.retrieval import remote_reranker as rr


def _reranker(monkeypatch, limit: int):
    """A reranker whose endpoint answers 400 when a pair is over *limit* characters."""
    sent: list[dict] = []

    def post(self, headers, body, deadline_at):
        sent.append(body)
        if any(len(body["query"]) + len(d) > limit for d in body["documents"]):
            raise rr._RequestRefused("HTTP 400")
        return {"results": [{"index": i, "relevance_score": float(-i)}
                            for i in range(len(body["documents"]))]}

    monkeypatch.setattr(rr.RemoteReranker, "_post", post)
    return rr.RemoteReranker("m", "http://127.0.0.1:9/v1", deadline_seconds=5), sent


def test_long_text_is_cut_and_short_text_is_not(monkeypatch):
    reranker, sent = _reranker(monkeypatch, limit=1200)
    assert reranker._request_scores("query", ["short", "word " * 2000]) == [0.0, -1.0]
    assert sent[-1]["documents"][0] == "short" and sent[-1]["query"] == "query"
    assert len(sent[-1]["documents"][1]) <= 1200


def test_texts_that_fit_are_sent_once_and_whole(monkeypatch):
    reranker, sent = _reranker(monkeypatch, limit=100_000)
    reranker._request_scores("query", ["word " * 2000])
    assert len(sent) == 1 and len(sent[0]["documents"][0]) == 10_000


@pytest.mark.parametrize("text", ["short", "word " * 2000])
def test_a_400_with_another_cause_still_fails_quickly(monkeypatch, text):
    reranker, sent = _reranker(monkeypatch, limit=-1)
    start = time.monotonic()
    with pytest.raises(rr.RemoteRerankerError):
        reranker._request_scores("query", [text])
    assert len(sent) <= 10 and time.monotonic() - start < 1
