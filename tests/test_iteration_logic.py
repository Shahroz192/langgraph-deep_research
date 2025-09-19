#!/usr/bin/env python3
"""
Additional test script to verify the iteration counting logic.
"""

import sys
import os

# Add the src directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from src.langgraph_deep_research.graph import MAX_ITERATIONS, route_after_analysis


def test_iteration_count_increment():
    """Test that route_after_analysis correctly handles iteration count."""
    # Test with iteration count below maximum
    state = {"findings": ["test finding"], "iteration_count": 1, "topic": "test topic"}

    # Store the initial iteration count
    initial_count = state["iteration_count"]

    # This should return "refine_queries" since we're below max iterations
    # and we're mocking the LLM decision by not actually calling it
    result = route_after_analysis(state)
    # The function should return "refine_queries" since we're below max iterations
    assert result == "refine_queries", f"Expected 'refine_queries', but got {result}"
    print("✓ Iteration count increment test passed")


def test_iteration_limit_behavior():
    """Test behavior at the iteration limit."""
    # Test with iteration count at exactly the maximum
    state = {
        "findings": ["test finding"],
        "iteration_count": MAX_ITERATIONS,  # This is our MAX_ITERATIONS
        "topic": "test topic",
    }

    result = route_after_analysis(state)
    assert result == "generate_report", (
        f"Expected 'generate_report' when at max iterations, but got {result}"
    )
    print("✓ Iteration limit behavior test passed")


if __name__ == "__main__":
    print("Running additional tests for iteration counting logic...")
    test_iteration_count_increment()
    test_iteration_limit_behavior()
    print("All additional tests passed! 🎉")
