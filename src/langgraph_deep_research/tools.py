import logging
import requests
import re
import threading
import time
import socket
import ipaddress
from urllib.parse import urlparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.tools import tool
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import structlog
from enum import Enum

logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.stdlib.PositionalArgumentsFormatter(),
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
        structlog.processors.JSONRenderer(),
    ],
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
    wrapper_class=structlog.stdlib.BoundLogger,
    cache_logger_on_first_use=True,
)


class CircuitState(Enum):
    CLOSED = 1
    OPEN = 2
    HALF_OPEN = 3


class CircuitBreakerOpen(Exception):
    """Exception raised when the circuit breaker is open."""

    pass


class CircuitBreaker:
    def __init__(self, failure_threshold=5, timeout=60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
        self.lock = threading.Lock()

    def call(self, func, *args, **kwargs):
        with self.lock:
            if self.state == CircuitState.OPEN:
                if time.monotonic() - self.last_failure_time > self.timeout:
                    logger.info("Circuit breaker transitioning to HALF_OPEN state")
                    self.state = CircuitState.HALF_OPEN
                else:
                    logger.warning("Circuit breaker is OPEN, rejecting call")
                    raise CircuitBreakerOpen("Circuit breaker is OPEN")

        try:
            result = func(*args, **kwargs)
            self.on_success()
            return result
        except Exception as e:
            self.on_failure()
            raise e

    def on_success(self):
        with self.lock:
            if self.state != CircuitState.CLOSED:
                logger.info(
                    f"Circuit breaker transitioning to CLOSED state from {self.state}"
                )
            self.failure_count = 0
            self.last_failure_time = None
            self.state = CircuitState.CLOSED

    def on_failure(self):
        with self.lock:
            self.failure_count += 1
            self.last_failure_time = time.monotonic()
            logger.warning(f"Circuit breaker failure count: {self.failure_count}")
            if self.failure_count >= self.failure_threshold:
                logger.error(
                    f"Circuit breaker transitioning to OPEN state after {self.failure_count} failures"
                )
                self.state = CircuitState.OPEN


# Initialize circuit breakers for external services
search_circuit_breaker = CircuitBreaker(failure_threshold=5, timeout=60)
scrape_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=30)

MAX_WORKERS = 5
SEARCH_TIMEOUT = 10
SCRAPE_TIMEOUT = 15
MAX_RETRIES = 3
BACKOFF_FACTOR = 2

# Circuit breaker configuration
FAILURE_THRESHOLD = 5
TIMEOUT = 60

# URL validation constants
ALLOWED_URL_SCHEMES = ("http", "https")


def is_safe_url(url: str) -> bool:
    """
    Validate URL to prevent SSRF attacks by blocking private/internal IPs.

    Args:
        url: The URL to validate

    Returns:
        bool: True if URL is safe, False otherwise
    """
    try:
        parsed = urlparse(url)

        # Check scheme
        if not parsed.scheme or parsed.scheme not in ALLOWED_URL_SCHEMES:
            logger.warning(f"URL scheme not allowed: {parsed.scheme}")
            return False

        hostname = parsed.hostname
        if not hostname:
            logger.warning(f"No hostname found in URL: {url}")
            return False

        # Resolve hostname to all IP addresses (IPv4/IPv6)
        try:
            addrinfo_list = socket.getaddrinfo(hostname, None, proto=socket.IPPROTO_TCP)
        except socket.gaierror as e:
            logger.warning(f"Failed to resolve hostname {hostname} for URL {url}: {e}")
            return False

        resolved_ips = set()
        for family, _, _, _, sockaddr in addrinfo_list:
            if family == socket.AF_INET:
                ip_str = sockaddr[0]
            elif family == socket.AF_INET6:
                ip_str = sockaddr[0]
            else:
                continue
            resolved_ips.add(ip_str)

        if not resolved_ips:
            logger.warning(f"No IP addresses resolved for hostname {hostname} and URL: {url}")
            return False

        # Check all resolved IPs for private/internal, loopback, or link-local ranges
        for ip in resolved_ips:
            ip_obj = ipaddress.ip_address(ip)

            # Check if IP is private/internal
            if ip_obj.is_private:
                logger.warning(f"Private IP address blocked: {ip} for URL: {url}")
                return False

            # Check for localhost
            if ip_obj.is_loopback:
                logger.warning(f"Loopback address blocked: {ip} for URL: {url}")
                return False

            # Check for link-local addresses
            if ip_obj.is_link_local:
                logger.warning(f"Link-local address blocked: {ip} for URL: {url}")
                return False

        return True
    except Exception as e:
        logger.error(f"URL validation error for {url}: {e}")
        return False

# Initialize sentence transformer model for semantic similarity
# Using a lightweight model for faster processing
try:
    semantic_model = SentenceTransformer("all-MiniLM-L6-v2")
    logger.info("Semantic similarity model loaded successfully")
except Exception as e:
    logger.error(f"Failed to load semantic model: {e}")
    semantic_model = None


def set_max_workers(max_workers: int):
    """Set the maximum number of workers for parallel processing."""
    global MAX_WORKERS
    MAX_WORKERS = max_workers
    logger.info(f"Set MAX_WORKERS to {MAX_WORKERS}")


@tool("web_search")
def search(query: str):
    """
    Search the web using DuckDuckGo to find relevant information.

    Args:
        query (str): The search query string

    Returns:
        list: A list of dictionaries containing URLs and content snippets
    """
    # Input validation
    if not query or not isinstance(query, str):
        logger.error(f"Invalid search query: {query}")
        return []

    if len(query.strip()) == 0:
        logger.error("Empty search query provided")
        return []

    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"Searching for: {query} (attempt {attempt + 1})")

            def ddgs_search():
                with DDGS() as ddgs:
                    return list(ddgs.text(query, max_results=3))

            results = search_circuit_breaker.call(ddgs_search)

            # Validate results
            if not results:
                logger.warning(f"No results found for query: {query}")
                if attempt < MAX_RETRIES - 1:
                    time.sleep(BACKOFF_FACTOR**attempt)
                    continue
                else:
                    return []

            formatted_results = []
            for res in results:
                if res and isinstance(res, dict):
                    formatted_results.append(
                        {"url": res.get("href", ""), "content": res.get("body", "")}
                    )

            logger.info(f"Found {len(formatted_results)} results for query: {query}")
            return formatted_results

        except CircuitBreakerOpen as e:
            logger.error(
                f"Circuit breaker is open for search, returning empty results: {e}"
            )
            return []
        except Exception as e:
            logger.error(f"Error during search (attempt {attempt + 1})")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                # Return a fallback result with generic error message (no internal details)
                logger.exception("Search failed after all retries")
                return [
                    {
                        "url": "",
                        "content": "Search failed after multiple attempts. Please try again later.",
                    }
                ]


def search_parallel(queries: list[str]):
    """
    Perform parallel searches for multiple queries with improved error handling and deduplication.

    Args:
        queries (list[str]): List of search queries
    Returns:
        list: Combined results from all searches
    """
    all_results = []
    successful_queries = 0
    failed_queries = 0

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_query = {
            executor.submit(search.invoke, query): query for query in queries
        }
        for future in as_completed(future_to_query):
            query = future_to_query[future]
            try:
                results = future.result(timeout=SEARCH_TIMEOUT)
                # Filter out None results that might come from circuit breaker failures
                if results is not None:
                    all_results.extend(results)
                    successful_queries += 1
                else:
                    failed_queries += 1
            except CircuitBreakerOpen as e:
                logger.error(
                    f"Circuit breaker open during parallel search for query '{query}': {e}"
                )
                failed_queries += 1
            except Exception as e:
                logger.error(f"Error during parallel search for query '{query}': {e}")
                failed_queries += 1

    # More efficient deduplication using dict to preserve order
    seen_urls = {}
    unique_results = []
    duplicate_count = 0

    for result in all_results:
        url = result["url"]
        if url not in seen_urls:
            seen_urls[url] = True
            unique_results.append(result)
        else:
            duplicate_count += 1

    logger.info(
        f"Search parallel processing completed: {successful_queries} successful, {failed_queries} failed, {duplicate_count} duplicates removed"
    )
    return unique_results


@tool("web_scrape")
def scrape(url: str):
    """
    Scrape the content of a web page to extract text.

    Args:
        url (str): The URL to scrape
    Returns:
        dict: A dictionary containing the extracted text content, title, and publication date
    """
    # Input validation
    if not url or not isinstance(url, str):
        logger.error(f"Invalid URL provided: {url}")
        return None

    if len(url.strip()) == 0:
        logger.error("Empty URL provided")
        return None

    # Check if URL is valid
    if not url.startswith(("http://", "https://")):
        logger.error(f"Invalid URL scheme: {url}")
        return None

    # SSRF Prevention: Validate URL safety
    if not is_safe_url(url):
        logger.error(f"Unsafe URL blocked (SSRF prevention): {url}")
        return None

    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"Scraping URL: {url} (attempt {attempt + 1})")

            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }

            def get_url():
                response = requests.get(url, timeout=SCRAPE_TIMEOUT, headers=headers)
                response.raise_for_status()
                return response

            response = scrape_circuit_breaker.call(get_url)
            soup = BeautifulSoup(response.content, "html.parser")

            # Check if the page has content
            if not soup.body:
                logger.warning(f"No body content found in {url}")
                return {
                    "content": "",
                    "title": "",
                    "publication_date": None,
                }

            for script_or_style in soup(["script", "style"]):
                script_or_style.decompose()
            text = soup.get_text()
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            cleaned_text = "\n".join(chunk for chunk in chunks if chunk)

            title = ""
            title_tag = soup.find("title")
            if title_tag:
                title = title_tag.get_text().strip()

            pub_date = None
            for meta_tag in soup.find_all("meta"):
                if meta_tag.get("name") and "date" in meta_tag.get("name").lower():
                    content = meta_tag.get("content")
                    if content:
                        try:
                            pub_date = datetime.fromisoformat(content.rstrip("Z"))
                            break
                        except ValueError:
                            pass
            if not pub_date:
                date_patterns = [
                    "published",
                    "date",
                    "time",
                    "article-date",
                    "post-date",
                    "entry-date",
                ]
                for pattern in date_patterns:
                    date_element = soup.find(class_=re.compile(pattern, re.I))
                    if date_element:
                        date_text = date_element.get_text().strip()
                        if date_text:
                            pub_date = date_text
                            break

            logger.info(
                f"Successfully scraped {len(cleaned_text)} characters from {url}"
            )
            return {
                "content": cleaned_text,
                "title": title,
                "publication_date": pub_date,
            }
        except CircuitBreakerOpen as e:
            logger.error(
                f"Circuit breaker is open for scraping {url}, returning None: {e}"
            )
            return None
        except requests.RequestException as e:
            logger.error(f"Error scraping {url} (attempt {attempt + 1})")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                # Return a minimal result with generic error message (no internal details)
                logger.exception("Scraping failed after all retries")
                return {
                    "content": "Scraping failed after multiple attempts. Please try again later.",
                    "title": "",
                    "publication_date": None,
                }
        except Exception as e:
            logger.error(
                f"Unexpected error scraping {url} (attempt {attempt + 1})"
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                # Return a minimal result with generic error message (no internal details)
                logger.exception("Scraping failed after all retries")
                return {
                    "content": "Scraping failed after multiple attempts. Please try again later.",
                    "title": "",
                    "publication_date": None,
                }


def scrape_parallel(urls: list[str]):
    """
    Perform parallel scraping of multiple URLs with improved error handling and progress tracking.

    Args:
        urls (list[str]): List of URLs to scrape

    Returns:
        dict: Mapping of URLs to their scraped content
    """
    scraped_content = {}
    successful_scrapes = 0
    failed_scrapes = 0

    logger.info(
        f"Starting parallel scraping of {len(urls)} URLs with {MAX_WORKERS} workers"
    )

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        future_to_url = {executor.submit(scrape.invoke, url): url for url in urls}
        for future in as_completed(future_to_url):
            url = future_to_url[future]
            try:
                content = future.result(timeout=SCRAPE_TIMEOUT)
                scraped_content[url] = content
                if content is not None:
                    successful_scrapes += 1
                else:
                    failed_scrapes += 1
            except CircuitBreakerOpen as e:
                logger.error(
                    f"Circuit breaker open during parallel scraping of URL '{url}': {e}"
                )
                scraped_content[url] = None
                failed_scrapes += 1
            except Exception as e:
                logger.error(f"Error during parallel scraping of URL '{url}': {e}")
                scraped_content[url] = None
                failed_scrapes += 1

    logger.info(
        f"Scraping completed: {successful_scrapes} successful, {failed_scrapes} failed"
    )
    return scraped_content


def calculate_relevance_score(content: str, topic: str) -> float:
    """
    Calculate a relevance score for content based on the research topic using semantic similarity.

    Args:
        content (str): The content to evaluate
        topic (str): The research topic

    Returns:
        float: A relevance score between 0 and 1
    """
    # If semantic model is not available, fall back to keyword matching
    if semantic_model is None:
        return calculate_keyword_relevance_score(content, topic)

    try:
        # For very short content, use keyword matching as semantic similarity may not be reliable
        if len(content.strip()) < 50:
            return calculate_keyword_relevance_score(content, topic)

        # Encode the topic and content
        topic_embedding = semantic_model.encode([topic])
        content_embedding = semantic_model.encode(
            [content[:5000]]
        )  # Limit content length for performance

        # Calculate cosine similarity
        similarity = cosine_similarity(topic_embedding, content_embedding)[0][0]

        # Normalize to 0-1 range (cosine similarity can be -1 to 1)
        normalized_score = (similarity + 1) / 2

        return normalized_score
    except Exception as e:
        logger.error(f"Error calculating semantic similarity: {e}")
        # Fall back to keyword matching if semantic similarity fails
        return calculate_keyword_relevance_score(content, topic)


def calculate_keyword_relevance_score(content: str, topic: str) -> float:
    """
    Calculate a relevance score using keyword matching (fallback method).

    Args:
        content (str): The content to evaluate
        topic (str): The research topic

    Returns:
        float: A relevance score between 0 and 1
    """
    content_lower = content.lower()
    topic_lower = topic.lower()
    topic_words = topic_lower.split()
    word_matches = sum(1 for word in topic_words if word in content_lower)
    if len(content) == 0:
        return 0.0
    score = (word_matches / len(topic_words)) * min(len(content) / 1000, 1.0)
    return min(score, 1.0)


def assess_source_credibility(url: str) -> float:
    """
    Assess the credibility of a source based on the URL.

    Args:
        url (str): The URL of the source

    Returns:
        float: A credibility score between 0 and 1
    """
    # List of known credible domains (this would ideally be expanded)
    credible_domains = [
        "edu",
        "gov",
        "org",
        "nature.com",
        "science.org",
        "ieee.org",
        "acm.org",
        "springer.com",
        "wiley.com",
        "elsevier.com",
    ]

    # List of potentially less credible domains
    less_credible_domains = ["blogspot.com", "wordpress.com", "medium.com"]

    # Check for credible domains
    for domain in credible_domains:
        if domain in url:
            return 0.9

    # Check for less credible domains
    for domain in less_credible_domains:
        if domain in url:
            return 0.4

    # Default score for unknown domains
    return 0.6


def filter_and_score_content(
    articles: dict, topic: str, min_score: float = 0.1
) -> dict:
    """
    Filter and score articles based on relevance to the research topic with credibility assessment.

    Args:
        articles (dict): Dictionary mapping URLs to content
        topic (str): The research topic
        min_score (float): Minimum relevance score to include an article

    Returns:
        dict: Filtered articles with relevance scores and credibility assessments
    """
    scored_articles = {}
    for url, content in articles.items():
        if not content:
            continue

        # Calculate relevance score using semantic similarity
        relevance_score = calculate_relevance_score(content, topic)

        # Assess source credibility
        credibility_score = assess_source_credibility(url)

        # Combine scores (weighted average, with more weight on relevance)
        combined_score = 0.8 * relevance_score + 0.2 * credibility_score

        if combined_score >= min_score:
            # Preserve all original fields and add score fields
            scored_article = (
                content.copy() if isinstance(content, dict) else {"content": content}
            )
            scored_article.update(
                {
                    "relevance_score": relevance_score,
                    "credibility_score": credibility_score,
                    "combined_score": combined_score,
                }
            )
            scored_articles[url] = scored_article

    # Sort by combined score (descending)
    sorted_articles = dict(
        sorted(
            scored_articles.items(), key=lambda x: x[1]["combined_score"], reverse=True
        )
    )
    return sorted_articles
