#!/usr/bin/env python3
"""Tests for the Cited Evidence feature: inline citations anchor to quoted passages."""

import sys
import os
from unittest.mock import patch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from langgraph_deep_research.core.claim_verifier import (
    Claim,
    ClaimExtractor,
    ReportVerifier,
    attach_evidence_to_report,
    build_evidence,
)
import langgraph_deep_research.paper_store as store


def test_build_evidence_keeps_only_verified_claims():
    verification = {
        "claims": [
            {
                "text": "Claim A",
                "supporting_chunks": [{"text": "echo of A", "page": 2}],
                "paper_id": "p1",
            },
            {"text": "Claim B", "supporting_chunks": [], "paper_id": "p1"},
        ]
    }
    paper_meta = {"p1": {"title": "Paper One", "url": "https://arxiv.org/abs/p1"}}
    evidence = build_evidence(verification, paper_meta)

    assert len(evidence) == 1, "unverified claim must not be citable"
    assert evidence[0]["number"] == 1
    assert evidence[0]["title"] == "Paper One"
    assert evidence[0]["excerpt"] == "echo of A"
    assert evidence[0]["page"] == 2


def test_build_evidence_falls_back_to_arxiv_url():
    verification = {
        "claims": [
            {
                "text": "Claim",
                "supporting_chunks": [{"text": "x"}],
                "paper_id": "2301.07041",
            }
        ]
    }
    evidence = build_evidence(verification, {})
    assert evidence[0]["url"] == "https://arxiv.org/abs/2301.07041"


def test_attach_evidence_anchors_citations_and_escapes_html():
    evidence = [
        {
            "number": 1,
            "title": 'T<>&"',
            "url": "https://x.test",
            "excerpt": "quote & <script>alert(1)</script>",
        }
    ]
    report = "Transformers reached SOTA [1]. Unrelated [9] and prose."
    out = attach_evidence_to_report(report, evidence)

    assert 'href="#cited-evidence-1"' in out, "in-range citation must anchor"
    assert 'id="cited-evidence-1"' in out, "evidence block must carry the anchor"
    assert "[9]" in out and 'href="#cited-evidence-9"' not in out, (
        "out-of-range bracket must stay untouched"
    )
    assert "&lt;script&gt;" in out, "excerpt text must be HTML-escaped"


def test_attach_evidence_noop_without_evidence():
    assert attach_evidence_to_report("plain report", []) == "plain report"
    assert attach_evidence_to_report("plain report", None) == "plain report"


def test_claim_serialization_keeps_supporting_chunks_for_evidence():
    claim = Claim(
        text="Claim",
        supporting_chunks=[{"text": "support", "page": 1}],
    )

    serialized = claim.to_dict()

    assert serialized["supporting_chunks"] == [{"text": "support", "page": 1}]


def test_verification_does_not_call_an_llm_per_chunk():
    store._papers.clear()
    store._chunks.clear()
    store.upsert_paper({"id": "p1", "title": "Transformer architecture"})
    store.add_chunks(
        "p1",
        [
            {
                "chunk_id": f"p1:{i}",
                "chunk_index": i,
                "text": "transformer architecture",
            }
            for i in range(5)
        ],
    )

    verifier = ReportVerifier()
    distinct_claims = [
        f"Transformer architecture claim variant {i} uses attention heads"
        for i in range(138)
    ]
    with (
        patch.object(
            ClaimExtractor,
            "extract_claims",
            return_value=distinct_claims,
        ),
        patch.object(
            ReportVerifier,
            "_judge_relation",
            side_effect=AssertionError("per-chunk LLM verification must not run"),
        ),
    ):
        result = verifier.verify_report("report", ["p1"])

    assert result["total_claims"] == 50
    assert result["llm_verification_calls"] == 0
    store._papers.clear()
    store._chunks.clear()


if __name__ == "__main__":
    print("Running citation evidence tests...")
    test_build_evidence_keeps_only_verified_claims()
    test_build_evidence_falls_back_to_arxiv_url()
    test_attach_evidence_anchors_citations_and_escapes_html()
    test_attach_evidence_noop_without_evidence()
    print("All tests passed!")
