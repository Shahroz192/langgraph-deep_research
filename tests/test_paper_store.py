#!/usr/bin/env python3
"""Tests for the in-process paper/chunk store and claim-to-chunk ranking."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest

import langgraph_deep_research.paper_store as store
from langgraph_deep_research.core.claim_verifier import ReportVerifier, rank_chunks


@pytest.fixture(autouse=True)
def _clear_store():
    store._papers.clear()
    store._chunks.clear()
    yield
    store._papers.clear()
    store._chunks.clear()


def test_upsert_and_get_paper():
    store.upsert_paper({"id": "p1", "title": "Title", "authors": ["A"]})
    store.upsert_paper({"id": "p1", "title": "Updated", "summary": "Sum"})

    paper = store.get_paper("p1")
    assert paper["title"] == "Updated"
    assert paper["authors"] == ["A"]
    assert paper["summary"] == "Sum"


def test_upsert_ignores_missing_id():
    store.upsert_paper({"title": "No id"})
    assert store.get_paper(None) is None


def test_add_and_get_chunks_preserve_order():
    store.add_chunks("p1", [{"text": "first"}, {"text": "second"}])
    store.add_chunks("p1", [{"text": "third"}])

    chunks = store.get_chunks("p1")
    assert [c["text"] for c in chunks] == ["first", "second", "third"]


def test_get_paper_missing_returns_none():
    assert store.get_paper("nope") is None
    assert store.get_chunks("nope") == []


def test_rank_chunks_puts_overlapping_first():
    chunks = [
        {"text": "unrelated words about weather"},
        {"text": "transformer attention mechanism scales"},
        {"text": "the attention mechanism uses a scaled model"},
    ]
    ranked = rank_chunks("attention mechanism model", chunks, top_k=5)
    assert ranked[0]["text"].startswith("the attention mechanism uses")
    assert ranked[-1]["text"].startswith("unrelated")


def test_rank_chunks_respects_top_k_and_is_stable_without_overlap():
    chunks = [{"text": f"unrelated chunk {i}"} for i in range(7)]
    ranked = rank_chunks("attention mechanism", chunks, top_k=5)
    assert len(ranked) == 5
    assert [c["text"] for c in ranked] == [c["text"] for c in chunks[:5]]


def test_find_best_paper_picks_best_overlap():
    store.upsert_paper({"id": "far", "title": "Weather forecasting", "summary": ""})
    store.upsert_paper(
        {"id": "near", "title": "Attention mechanisms in transformers", "summary": ""}
    )

    verifier = ReportVerifier()
    best = verifier._find_best_paper("attention mechanism quality", ["far", "near"])
    assert best == "near"


def test_find_best_paper_returns_none_without_overlap():
    store.upsert_paper({"id": "unrelated", "title": "Chess openings", "summary": ""})

    verifier = ReportVerifier()
    assert verifier._find_best_paper("quantum gravity", ["unrelated"]) is None


def test_bind_citations_unverified_without_chunks():
    verifier = ReportVerifier()
    claim = verifier._bind_citations("attention is a mechanism", "nope")
    assert claim.is_verified is False
    assert claim.supporting_chunks == []
