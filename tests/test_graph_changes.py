#!/usr/bin/env python3
"""
Test script to verify the changes made to the graph module.
"""

import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.langgraph_deep_research.graph import (
    generate_search_queries,
    route_after_analysis,
)


def test_generate_search_queries_initialization():
    """Test that generate_search_queries initializes iteration_count."""
    state = {"topic": "test topic"}
    result = generate_search_queries(state)
    assert "iteration_count" in result, "iteration_count not found in result"
    assert result["iteration_count"] == 0, (
        f"Expected iteration_count to be 0, but got {result['iteration_count']}"
    )
    print("✓ generate_search_queries initialization test passed")


def test_route_after_analysis_max_iterations():
    """Test that route_after_analysis respects maximum iterations."""
    # Test with iteration count at exactly the maximum
    state = {
        "findings": ["test finding"],
            "iteration_count": 5,  # This is our MAX_ITERATIONS
        "topic": "test topic",
    }

    result = route_after_analysis(state)
    assert result == "generate_report", (
        f"Expected 'generate_report' when at max iterations, but got {result}"
    )
    print("✓ route_after_analysis max iterations test passed")


if __name__ == "__main__":
    print("Running tests for graph module changes...")
    test_max_iterations_constant()
    test_generate_search_queries_initialization()
    test_route_after_analysis_max_iterations()
    print("All tests passed! 🎉")
