import pytest
import time
from unittest.mock import Mock, patch
from src.langgraph_deep_research.tools import (
    calculate_keyword_relevance_score,
    assess_source_credibility,
    CircuitBreaker,
    CircuitState,
    CircuitBreakerOpen,
    search,
    scrape,
)


def test_calculate_keyword_relevance_score():
    """Test relevance scoring with keyword matching."""
    content = "Machine learning is a subset of artificial intelligence that focuses on algorithms."
    topic = "machine learning algorithms"
    score = calculate_keyword_relevance_score(content, topic)
    pytest.approx(0.7 <= score <= 1.0)


def test_assess_source_credibility_academic():
    """Test credibility assessment for academic sources."""
    url = "https://nature.com/articles/ml-research"
    score = assess_source_credibility(url)
    pytest.approx(score >= 0.8)


def test_assess_source_credibility_blog():
    """Test credibility assessment for blog sources."""
    url = "https://example.blogspot.com/post"
    score = assess_source_credibility(url)
    pytest.approx(score <= 0.5)


def test_circuit_breaker_initial_state():
    """Test that circuit breaker starts in CLOSED state."""
    cb = CircuitBreaker()
    assert cb.state == CircuitState.CLOSED
    assert cb.failure_count == 0


def test_circuit_breaker_success():
    """Test that successful calls reset failure count."""
    cb = CircuitBreaker()
    cb.failure_count = 3  # Simulate some failures

    def success_func():
        return "success"

    result = cb.call(success_func)
    assert result == "success"
    assert cb.failure_count == 0
    assert cb.state == CircuitState.CLOSED


def test_circuit_breaker_failure():
    """Test that failed calls increment failure count."""
    cb = CircuitBreaker(failure_threshold=3)

    def fail_func():
        raise Exception("failure")

    # First failure
    with pytest.raises(Exception):
        cb.call(fail_func)
    assert cb.failure_count == 1
    assert cb.state == CircuitState.CLOSED

    # Second failure
    with pytest.raises(Exception):
        cb.call(fail_func)
    assert cb.failure_count == 2
    assert cb.state == CircuitState.CLOSED

    # Third failure - should open circuit
    with pytest.raises(Exception):
        cb.call(fail_func)
    assert cb.failure_count == 3
    assert cb.state == CircuitState.OPEN


def test_circuit_breaker_open_state():
    """Test that circuit breaker rejects calls when open."""
    cb = CircuitBreaker()
    cb.state = CircuitState.OPEN
    cb.last_failure_time = time.time()

    def func():
        return "success"

    with pytest.raises(CircuitBreakerOpen):
        cb.call(func)


def test_circuit_breaker_half_open_transition():
    """Test that circuit breaker transitions to HALF_OPEN after timeout."""
    cb = CircuitBreaker(timeout=1)  # 1 second timeout
    cb.state = CircuitState.OPEN
    cb.last_failure_time = time.time() - 2  # 2 seconds ago

    def fail_func():
        raise Exception("failure")

    # Should transition to HALF_OPEN and then fail again
    with pytest.raises(Exception):
        cb.call(fail_func)
    assert cb.state == CircuitState.OPEN  # Failed again, so back to OPEN


@patch("src.langgraph_deep_research.tools.DDGS")
def test_search_circuit_breaker_open(mock_ddgs):
    """Test that search function handles circuit breaker open state."""
    # Configure mock to raise CircuitBreakerOpen
    mock_ddgs_instance = Mock()
    mock_ddgs_instance.text.side_effect = CircuitBreakerOpen("Circuit breaker is OPEN")
    mock_ddgs.return_value.__enter__.return_value = mock_ddgs_instance

    # Call search function
    results = search.invoke("test query")

    # Should return empty list when circuit breaker is open
    assert results == []


@patch("src.langgraph_deep_research.tools.requests.get")
def test_scrape_circuit_breaker_open(mock_get):
    """Test that scrape function handles circuit breaker open state."""
    # Configure mock to raise CircuitBreakerOpen
    mock_get.side_effect = CircuitBreakerOpen("Circuit breaker is OPEN")

    # Call scrape function
    result = scrape.invoke("https://example.com")

    # Should return None when circuit breaker is open
    assert result is None


def test_filter_and_score_content_preserves_fields():
    """Test that filter_and_score_content preserves all original fields from scraped content."""
    from src.langgraph_deep_research.tools import filter_and_score_content

    # Mock articles with full metadata
    articles = {
        "https://example.com/article1": {
            "content": "This is content about machine learning",
            "title": "Machine Learning Basics",
            "publication_date": "2023-01-15",
        },
        "https://example.com/article2": {
            "content": "This is content about artificial intelligence",
            "title": "AI Revolution",
            "publication_date": "2023-02-20",
        },
    }

    # Call filter_and_score_content
    result = filter_and_score_content(articles, "machine learning")

    # Verify that original fields are preserved
    assert "https://example.com/article1" in result
    assert result["https://example.com/article1"]["title"] == "Machine Learning Basics"
    assert result["https://example.com/article1"]["publication_date"] == "2023-01-15"
    assert "relevance_score" in result["https://example.com/article1"]
    assert "credibility_score" in result["https://example.com/article1"]
    assert "combined_score" in result["https://example.com/article1"]

    # Verify that the content field is preserved
    assert (
        result["https://example.com/article1"]["content"]
        == "This is content about machine learning"
    )
