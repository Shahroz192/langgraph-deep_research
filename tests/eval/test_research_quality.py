"""Evaluation harness for research quality metrics.

Usage:
    pytest tests/eval/test_research_quality.py -m eval --vcr-record=none
    pytest tests/eval/ -m eval                          # run all eval tests
    pytest tests/eval/ -m "not eval"                    # skip eval tests
"""

import pytest
from langgraph_deep_research.graph import create_agent, get_research_config
from langgraph_deep_research.core.claim_verifier import ClaimExtractor, ReportVerifier

EVAL_TOPICS = [
    {
        "topic": "Attention mechanisms in transformers",
        "min_papers": 2,
        "min_verified_claims": 5,
        "expected_keywords": ["attention", "transformer", "self-attention"],
    },
    {
        "topic": "Reinforcement learning from human feedback",
        "min_papers": 1,
        "min_verified_claims": 3,
        "expected_keywords": ["RLHF", "reward model", "preference"],
    },
]


@pytest.mark.eval
@pytest.mark.parametrize("eval_case", EVAL_TOPICS)
def test_research_coverage(eval_case):
    """Test that research covers expected topics with sufficient depth."""
    agent = create_agent()
    result = agent.invoke(
        {
            "topic": eval_case["topic"],
            **get_research_config("normal", 5, 0.1),
        }
    )

    report = result.get("report", "").lower()
    verification = result.get("citation_verification", {})

    for keyword in eval_case["expected_keywords"]:
        assert keyword.lower() in report, f"Missing keyword: {keyword}"

    papers = result.get("paper_ids", [])
    assert len(papers) >= eval_case["min_papers"], (
        f"Expected >= {eval_case['min_papers']} papers, got {len(papers)}"
    )

    if verification:
        accuracy = verification.get("claim_accuracy", 0)
        assert accuracy >= 0.5, f"Claim accuracy too low: {accuracy:.2f}"


@pytest.mark.eval
def test_citation_precision():
    """Measure citation precision: do cited chunks actually support claims?"""
    agent = create_agent()
    result = agent.invoke(
        {
            "topic": "Transformer attention mechanisms",
            **get_research_config("normal", 5, 0.1),
        }
    )
    verification = result.get("citation_verification", {})
    claims = verification.get("claims", [])
    total = verification.get("total_claims", 0)

    if total == 0:
        pytest.skip("No claims to verify")

    supported = sum(1 for c in claims if c.get("is_verified"))
    precision = supported / total if total > 0 else 0
    assert precision >= 0.3, f"Citation precision too low: {precision:.2f}"


@pytest.mark.eval
def test_claim_extraction():
    """Unit test for claim extraction from sample text."""
    extractor = ClaimExtractor()

    sample = (
        "The transformer model achieves 92% accuracy on SQuAD. "
        "It uses 12 attention heads and 6 layers. "
        "Training took 3 days on 8 GPUs."
    )
    claims = extractor.extract_claims(sample)
    assert len(claims) >= 1, "Should extract at least 1 claim"

    verifier = ReportVerifier()
    verification = verifier.verify_report(sample, [])
    assert "total_claims" in verification
    assert verification["total_claims"] >= 1


@pytest.mark.eval
def test_citation_report_generation():
    """Test that citation report generates valid markdown."""
    verifier = ReportVerifier()
    result = verifier.verify_report("Test claim about AI.", [])
    report = verifier.generate_citation_report(result)
    assert "Citation Verification Report" in report
    assert "Total claims" in report
