#!/usr/bin/env python3
"""Tests for the planner-driven research graph."""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from unittest.mock import patch

from langgraph_deep_research.graph import (
    create_agent,
    plan_research,
    refine_queries,
    route_after_analysis,
    search_academic_sources,
    search_information,
    scrape_articles,
)


def _plan_response(subquestions=5):
    return {
        "depth": "normal",
        "use_academic_sources": True,
        "subquestions": [
            {"question": f"Question {i}?", "query": f"query {i}"}
            for i in range(1, subquestions + 1)
        ],
    }


class FakeResponse:
    def __init__(self, content):
        self.content = content


class FakeLLM:
    def __init__(self, content):
        self._content = content

    def invoke(self, messages):
        return FakeResponse(self._content)


def test_plan_research_builds_outline_and_first_batch():
    import json

    content = "```json\n" + json.dumps(_plan_response(6)) + "\n```"
    with patch("langgraph_deep_research.graph.gemini_llm", FakeLLM(content)):
        output = plan_research({"topic": "test topic"})

    assert len(output["subquestions"]) == 5  # capped at normal depth
    assert output["research_depth"] == "normal"
    assert output["use_academic_sources"] is True
    assert output["iteration_count"] == 1
    # First batch marked searched so the loop never re-runs the same query
    assert all(sq["status"] == "searched" for sq in output["subquestions"][:4])
    assert all(sq["status"] == "open" for sq in output["subquestions"][4:])
    assert output["queries"] == [f"query {i}" for i in range(1, 5)]


def test_plan_research_falls_back_without_llm():
    with patch(
        "langgraph_deep_research.graph.gemini_llm",
        FakeLLM("not json at all"),
    ):
        output = plan_research({"topic": "test topic"})

    assert output["subquestions"], "planner must always produce an outline"
    assert output["queries"], "planner must always produce queries"


def test_route_after_analysis_is_deterministic():
    subq = [
        {"question": "a", "query": "a", "status": "covered"},
        {"question": "b", "query": "b", "status": "open"},
    ]
    base = {"claims": [{"text": "c", "source_urls": ["u"], "subquestion": ""}]}

    assert (
        route_after_analysis({**base, "subquestions": subq, "iteration_count": 1})
        == "refine_queries"
    )
    assert (
        route_after_analysis({**base, "iteration_count": 5, "max_iterations": 5})
        == "finalize"
    )
    assert (
        route_after_analysis(
            {
                "claims": base["claims"],
                "subquestions": [{**sq, "status": "covered"} for sq in subq],
                "iteration_count": 1,
            }
        )
        == "finalize"
    )
    assert (
        route_after_analysis({"claims": [], "subquestions": subq, "iteration_count": 1})
        == "finalize"
    )


def test_refine_queues_next_open_batch_without_llm():
    state = {
        "iteration_count": 1,
        "subquestions": [
            {"question": "a", "query": "qa", "status": "searched"},
            {"question": "b", "query": "qb", "status": "open"},
            {"question": "c", "query": "qc", "status": "open"},
            {"question": "d", "query": "qd", "status": "open"},
            {"question": "e", "query": "qe", "status": "open"},
        ],
    }
    output = refine_queries(state)

    assert output["queries"] == ["qb", "qc", "qd"]
    statuses = {sq["question"]: sq["status"] for sq in output["subquestions"]}
    assert statuses == {
        "a": "searched",
        "b": "searched",
        "c": "searched",
        "d": "searched",
        "e": "open",
    }
    assert output["iteration_count"] == 2


def test_search_information_accumulates_articles():
    """A refinement search must retain relevant sources found earlier."""
    state = {
        "queries": ["new query"],
        "articles": {"https://old.test": "old article"},
        "research_history": [],
    }
    results = [{"url": "https://new.test", "content": "new article"}]

    with patch("langgraph_deep_research.graph.search_parallel", return_value=results):
        output = search_information(state)

    assert set(output["articles"]) == {"https://old.test", "https://new.test"}


def test_scrape_articles_only_processes_new_urls():
    state = {
        "articles": {
            "https://old.test": {"content": "old", "title": "Old"},
            "https://new.test": {"content": "snippet", "title": "New"},
        },
        "scraped_urls": ["https://old.test"],
        "source_credibility": {"https://old.test": 0.8},
        "research_history": [],
    }
    with (
        patch(
            "langgraph_deep_research.graph.scrape_parallel",
            return_value={"https://new.test": {"content": "new full", "title": "New"}},
        ) as scrape_mock,
        patch(
            "langgraph_deep_research.graph.assess_source_credibility", return_value=0.6
        ),
    ):
        output = scrape_articles(state)

    scrape_mock.assert_called_once_with(["https://new.test"])
    assert output["articles"]["https://old.test"]["content"] == "old"
    assert output["articles"]["https://new.test"]["content"] == "new full"


def test_graph_critiques_draft_then_figures_then_verification():
    """Draft → critique → figures → citation verification, then done."""
    graph = create_agent().get_graph()
    edges = {(edge.source, edge.target) for edge in graph.edges}

    assert ("generate_report_draft", "critique_report") in edges
    assert ("critique_report", "generate_figures") in edges
    assert ("generate_figures", "verify_citations") in edges
    assert ("verify_citations", "__end__") in edges
    assert ("refine_queries", "search_information") in edges
    assert ("plan_research", "search_information") in edges


def test_academic_candidates_are_sorted_before_extraction():
    papers = [
        {"id": "unrelated", "title": "Marine biology", "summary": "ocean study"},
        {
            "id": "relevant",
            "title": "Transformer architecture improvements",
            "summary": "Large language model efficiency",
        },
    ]
    state = {
        "topic": "transformer architecture improvements for large language models",
        "queries": ["transformer architecture"],
        "use_academic_sources": True,
        "academic_papers": [],
    }

    with (
        patch(
            "langgraph_deep_research.graph.academic_search_parallel",
            return_value=papers,
        ),
        patch("langgraph_deep_research.graph.persist_paper") as persist,
    ):
        output = search_academic_sources(state)

    assert output["academic_papers"][0]["id"] == "relevant"
    persist.invoke.assert_any_call({"paper_data": papers[1]})


if __name__ == "__main__":
    print("Running tests for the planner-driven graph...")
    test_graph_critiques_draft_before_verification()
    print("All tests passed!")
