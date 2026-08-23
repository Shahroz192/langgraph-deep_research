#!/usr/bin/env python3
"""Tests for analyze_findings coverage marking and critique behavior."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unittest.mock import patch

from langgraph_deep_research.graph import (
    DEFAULT_MAX_ITERATIONS,
    analyze_findings,
    critique_report_node,
)


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, content):
        self._content = content

    def invoke(self, messages):
        return FakeResponse(self._content)


def _analysis_state():
    return {
        "topic": "test topic",
        "articles": {
            "https://a.test/1": {
                "title": "A1",
                "content": "Claim one about transformers. " * 5,
                "combined_score": 0.9,
            },
            "https://b.test/2": {
                "title": "B2",
                "content": "Claim two about efficiency. " * 5,
                "combined_score": 0.8,
            },
        },
        "subquestions": [
            {"question": "What is X?", "query": "x", "status": "searched"},
            {"question": "Why does Y?", "query": "y", "status": "open"},
        ],
        "claims": [],
        "research_history": [],
    }


def test_analyze_resolves_paraphrased_claim_urls():
    """Claims whose URLs the LLM mutated must survive source resolution."""
    import json

    content = json.dumps(
        {
            "claims": [
                {
                    "text": "DPO simplifies RLHF.",
                    # no scheme, www added, trailing slash — none matches exactly
                    "source_urls": ["www.b.test/2/"],
                }
            ],
            "covered": [],
        }
    )
    with patch("langgraph_deep_research.graph.gemini_llm", FakeLLM(content)):
        output = analyze_findings(_analysis_state())

    assert output["claims"], "mutated URL must resolve to the real article"
    assert output["claims"][0]["source_urls"] == ["https://b.test/2"]


def test_analyze_falls_back_when_all_claims_unresolvable():
    import json

    content = json.dumps(
        {
            "claims": [
                {"text": "Claim.", "source_urls": ["https://totally-unrelated.test/x"]}
            ],
            "covered": ["What is X?"],
        }
    )
    with patch("langgraph_deep_research.graph.gemini_llm", FakeLLM(content)):
        output = analyze_findings(_analysis_state())

    assert len(output["claims"]) == 2, (
        "zero resolvable claims must trigger the deterministic fallback"
    )


def test_analyze_marks_covered_subquestions_and_dedups_sources():
    import json

    content = json.dumps(
        {
            "claims": [
                {
                    "text": "X is true.",
                    "source_urls": ["https://a.test/1"],
                    "subquestion": "What is X?",
                }
            ],
            "covered": ["What is X?"],
        }
    )
    with patch("langgraph_deep_research.graph.gemini_llm", FakeLLM(content)):
        output = analyze_findings(_analysis_state())

    statuses = {sq["question"]: sq["status"] for sq in output["subquestions"]}
    assert statuses == {"What is X?": "covered", "Why does Y?": "open"}
    assert len(output["claims"]) == 1
    # Source URLs not present in the article set must be dropped
    assert output["claims"][0]["source_urls"] == ["https://a.test/1"]


def test_analyze_falls_back_to_deterministic_claims_when_models_fail():
    with (
        patch(
            "langgraph_deep_research.graph.gemini_llm",
            FakeLLM("garbage"),
        ),
        patch("langgraph_deep_research.graph.llm", FakeLLM("also garbage")),
    ):
        output = analyze_findings(_analysis_state())

    assert len(output["claims"]) == 2, (
        "deterministic fallback must produce one claim per analyzed source"
    )
    assert all(c["source_urls"] for c in output["claims"])
    # Nothing marked covered on fallback: the router may schedule more searches
    assert all(sq["status"] != "covered" for sq in output["subquestions"])


def test_critique_keeps_draft_on_llm_failure():
    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("rate limited")

    draft = "# Report\n\nSolid content."
    with patch("langgraph_deep_research.graph.llm", BrokenLLM()):
        output = critique_report_node({"report": draft})

    assert output["report"] == draft


def test_critique_keeps_draft_on_degenerate_revision():
    with patch(
        "langgraph_deep_research.graph.llm",
        FakeLLM("I cannot help with that."),
    ):
        output = critique_report_node({"report": "# Report\n\n" + "detail " * 200})

    assert output["report"].startswith("# Report")


def _figure_llm(content):
    import json

    payload = content or json.dumps(
        [
            {
                "title": "Evolution timeline",
                "caption": "Major milestones.",
                "diagram": "timeline\n    2017 : Transformer",
            }
        ]
    )
    return payload


def test_figures_embedded_before_sources():
    from langgraph_deep_research.graph import generate_figures_node

    claims = [
        {"text": f"Claim {i}", "source_urls": ["u"], "subquestion": ""}
        for i in range(5)
    ]
    report = "## 1. Summary\n\nText.\n\n## 6. Sources\n- [a](https://x.test)"
    with patch("langgraph_deep_research.graph.gemini_llm", FakeLLM(_figure_llm(None))):
        output = generate_figures_node({"report": report, "claims": claims})

    out = output["report"]
    assert "```mermaid" in out
    assert "Figure 1" in out
    assert out.find("## Figures") < out.find("## 6. Sources")
    assert "https://x.test" in out, "sources section must stay intact"


def test_figure_payloads_route_to_the_right_medium():
    import json

    from langgraph_deep_research.graph import (
        _figure_payload,
        _render_figure_markdown,
    )

    diagram_fig = {"diagram": "timeline\n    2017 : T", "title": "t"}
    kind, payload = _figure_payload(diagram_fig)
    assert kind == "diagram"
    assert _render_figure_markdown({"kind": kind, "payload": payload}).startswith(
        "```mermaid"
    )

    chart = {
        "chart": {
            "labels": ["GPT-3", "InstructGPT"],
            "series": [{"name": "params (B)", "data": [175, 1.3]}],
        }
    }
    kind, payload = _figure_payload(chart)
    assert kind == "chart"
    rendered = _render_figure_markdown({"kind": kind, "payload": payload})
    assert rendered.startswith("```chart")
    assert json.loads(rendered.removeprefix("```chart\n").removesuffix("\n```"))[
        "labels"
    ] == ["GPT-3", "InstructGPT"]

    kind, payload = _figure_payload(
        {"molecule": {"name": "Benzene", "smiles": "c1ccccc1"}}
    )
    assert (kind, payload["smiles"]) == ("molecule", "c1ccccc1")

    kind, _ = _figure_payload({"equation": "\\frac{1}{2}mv^2"})
    assert kind == "equation"

    # Non-ASCII SMILES would be a hallucinated/invalid structure: reject.
    assert _figure_payload({"molecule": {"smiles": "с1ccccc1"}}) is None


def test_figures_skipped_when_claims_sparse_or_llm_fails():
    from langgraph_deep_research.graph import generate_figures_node

    base = {"report": "# Report"}
    assert generate_figures_node({**base, "claims": []})["report"] == "# Report"

    class BrokenLLM:
        def invoke(self, messages):
            raise RuntimeError("down")

    with (
        patch("langgraph_deep_research.graph.gemini_llm", BrokenLLM()),
        patch("langgraph_deep_research.graph.llm", BrokenLLM()),
    ):
        output = generate_figures_node(
            {
                **base,
                "claims": [{"text": "c", "source_urls": ["u"], "subquestion": ""}] * 5,
            }
        )
    assert output["report"] == "# Report"


if __name__ == "__main__":
    print("Running iteration logic tests...")
    assert DEFAULT_MAX_ITERATIONS > 0
    print("All tests passed!")
