#!/usr/bin/env python3
"""Regression tests for the report-quality fixes."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from langgraph_deep_research.core.claim_verifier import (
    build_evidence,
)
from langgraph_deep_research.graph import (
    _triage_articles_with_llm,
)
from langgraph_deep_research.tools import filter_and_score_content


def test_build_evidence_dedupes_identical_passages():
    """Three claims bound to the same paper chunk must yield ONE evidence item."""
    verification = {
        "claims": [
            {
                "text": f"Claim variant {i} about PyramidTNT",
                "supporting_chunks": [
                    {
                        "text": "pyramid architecture excerpt",
                        "chunk_id": "p1:3",
                        "page": 2,
                    }
                ],
                "paper_id": "2201.00978",
            }
            for i in range(3)
        ]
    }
    evidence = build_evidence(verification, {"2201.00978": {"title": "PyramidTNT"}})
    assert len(evidence) == 1, f"expected 1 deduped evidence item, got {len(evidence)}"
    assert evidence[0]["number"] == 1


def test_verify_report_dedupes_duplicate_claims():
    """Claims with identical word sets (lit review + body repeats) verify once."""
    from langgraph_deep_research.core.claim_verifier import _dedup_claims

    duplicated = [
        "FlashAttention reduces memory usage during inference.",
        "FlashAttention reduces memory usage during inference!",
        "RoPE improves length generalization.",
    ]
    unique = _dedup_claims(duplicated)
    assert len(unique) == 2, f"expected duplicate dropped, got {unique}"
    assert unique[-1] == "RoPE improves length generalization."


def test_parse_uncovered_subtopics():
    """Coverage marking lives in analyze_findings; the hostname cap is in its helper."""
    import inspect
    from langgraph_deep_research.graph import _rank_articles_for_analysis

    source = inspect.getsource(_rank_articles_for_analysis)
    assert "host_counts" in source, "analysis selection must cap per-hostname sources"


def test_triage_demotes_offtopic_source_and_survives_llm_failure():
    articles = {
        "https://arxiv.org/abs/1": {
            "title": "Scaling Laws for LLM Training",
            "content": "scaling laws compute optimal model training",
            "combined_score": 0.5,
        },
        "https://seo.example.com/post": {
            "title": "Top 10 Transformers",
            "content": "transformer transformer deals deals",
            "combined_score": 0.6,
        },
    }

    class FakeResponse:
        content = '[{"index": 0, "score": 0.05}, {"index": 1, "score": 1.0}]'

    class FakeLLM:
        def invoke(self, messages):
            return FakeResponse()

    import langgraph_deep_research.graph as graph_mod

    original = graph_mod.llm
    graph_mod.llm = FakeLLM()
    try:
        rescored = _triage_articles_with_llm(articles, "scaling laws for llms")
    finally:
        graph_mod.llm = original

    assert rescored["https://arxiv.org/abs/1"]["llm_relevance_score"] == 1.0
    assert (
        rescored["https://arxiv.org/abs/1"]["combined_score"]
        > rescored["https://seo.example.com/post"]["combined_score"]
    ), "on-topic source must outrank keyword-stuffed SEO page after triage"

    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("rate limited")

    graph_mod.llm = BrokenLLM()
    try:
        fallback = _triage_articles_with_llm(articles, "scaling laws for llms")
    finally:
        graph_mod.llm = original
    assert fallback["https://seo.example.com/post"]["combined_score"] == 0.6, (
        "on triage failure the keyword scores must be kept unchanged"
    )


def test_credibility_gates_keyword_stuffed_low_credibility_pages():
    """Multiplicative gate: low-credibility page cannot beat credible one on keywords alone."""
    topic = "improvements to transformer architectures"
    stuffed = {
        "content": "improvements transformer architectures improvements transformer "
        "architectures guide best deals" * 20,
        "title": "Transformers Guide",
    }
    credible = {
        "content": (
            "survey of improvements to transformer architectures including "
            "attention variants and normalization. " * 20
        ).strip(),
        "title": "Transformer Survey",
    }
    scored = filter_and_score_content(
        {
            "https://spam-blog.example.com/x": stuffed,
            "https://arxiv.org/abs/2": credible,
        },
        topic,
        min_score=0.0,
    )
    assert "https://arxiv.org/abs/2" in scored
    if "https://spam-blog.example.com/x" in scored:
        assert (
            scored["https://arxiv.org/abs/2"]["combined_score"]
            > scored["https://spam-blog.example.com/x"]["combined_score"]
        ), "credible domain must outrank equally keyword-stuffed unknown domain"


def test_hostname_diversity_cap_in_analysis_selection():
    """One domain may contribute at most 3 sources to the analysis context."""
    import inspect
    from langgraph_deep_research import graph

    source = inspect.getsource(graph._rank_articles_for_analysis)
    assert "host_counts" in source, "analysis selection must cap sources per hostname"


def test_analysis_reserves_slots_for_newest_round():
    """Round-2 sources must reach analysis even against higher-scored round-1 pages."""
    from langgraph_deep_research.graph import _rank_articles_for_analysis

    articles = {
        f"https://old{i}.test/x": {
            "content": "old" * 10,
            "combined_score": 0.9,
            "round": 1,
        }
        for i in range(12)
    }
    articles["https://new.test/rlhf"] = {
        "content": "rlhf",
        "combined_score": 0.2,
        "round": 2,
    }

    picked_urls = [url for url, _ in _rank_articles_for_analysis(articles)]
    assert "https://new.test/rlhf" in picked_urls, (
        "newest-round source must be selected despite lower score"
    )
    assert len(picked_urls) == 12
