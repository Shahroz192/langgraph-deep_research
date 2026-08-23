import logging
import requests
import re
import threading
import time
import socket
import ipaddress
from io import BytesIO
from urllib.parse import urljoin, urlparse
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import contextvars
from typing import Optional, Dict, Any
from bs4 import BeautifulSoup
from ddgs import DDGS
from langchain_core.tools import tool
from enum import Enum
import arxiv
import httpx
import PyPDF2
from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import config
from .paper_store import add_chunks, upsert_paper


logger = logging.getLogger(__name__)
logger.addHandler(logging.NullHandler())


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
                    self.state = CircuitState.HALF_OPEN
                else:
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
            self.failure_count = 0
            self.last_failure_time = None
            self.state = CircuitState.CLOSED

    def on_failure(self):
        with self.lock:
            self.failure_count += 1
            self.last_failure_time = time.monotonic()
            if self.failure_count >= self.failure_threshold:
                self.state = CircuitState.OPEN


search_circuit_breaker = CircuitBreaker(failure_threshold=5, timeout=60)
scrape_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=30)

MAX_WORKERS = config.MAX_WORKERS
SEARCH_TIMEOUT = config.SEARCH_TIMEOUT
SCRAPE_TIMEOUT = config.SCRAPE_TIMEOUT
MAX_RETRIES = config.MAX_RETRIES
BACKOFF_FACTOR = config.BACKOFF_FACTOR

FAILURE_THRESHOLD = config.FAILURE_THRESHOLD
TIMEOUT = config.TIMEOUT

ALLOWED_URL_SCHEMES = ("http", "https")
SOURCE_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "with",
}


def _source_terms(text: str) -> set[str]:
    terms = set()
    for term in re.findall(r"[a-z0-9]+", text.lower()):
        if term not in SOURCE_STOPWORDS and len(term) > 2:
            terms.add(term[:-1] if term.endswith("s") and len(term) > 3 else term)
    return terms


def is_relevant_search_result(result: dict, topic: str) -> bool:
    """Reject malformed or off-topic results before spending time scraping them."""
    if not isinstance(result, dict):
        return False
    url = result.get("url", "")
    parsed = urlparse(url)
    if not url or parsed.scheme not in ALLOWED_URL_SCHEMES or not parsed.hostname:
        return False

    topic_terms = _source_terms(f"{topic} {result.get('query', '')}")
    if len(topic_terms) < 2:
        return True

    result_terms = _source_terms(
        f"{result.get('title', '')} {result.get('content', '')}"
    )
    # Search engines return titles unrelated to the query; score the
    # evidence itself, not a hand-maintained domain list.
    return len(topic_terms & result_terms) >= min(2, len(topic_terms))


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

        if not parsed.scheme or parsed.scheme not in ALLOWED_URL_SCHEMES:
            logger.warning(f"URL scheme not allowed: {parsed.scheme}")
            return False

        hostname = parsed.hostname
        if not hostname:
            logger.warning(f"No hostname found in URL: {url}")
            return False

        # Resolve all IPs (IPv4/IPv6): every resolved address must be public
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
            logger.warning(
                f"No IP addresses resolved for hostname {hostname} and URL: {url}"
            )
            return False

        for ip in resolved_ips:
            ip_obj = ipaddress.ip_address(ip)

            if ip_obj.is_private:
                logger.warning(f"Private IP address blocked: {ip} for URL: {url}")
                return False

            if ip_obj.is_loopback:
                logger.warning(f"Loopback address blocked: {ip} for URL: {url}")
                return False

            if ip_obj.is_link_local:
                logger.warning(f"Link-local address blocked: {ip} for URL: {url}")
                return False

        return True
    except Exception as e:
        logger.error(f"URL validation error for {url}: {e}")
        return False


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
    if not query or not isinstance(query, str):
        logger.error(f"Invalid search query: {query}")
        return []

    if len(query.strip()) == 0:
        logger.error("Empty search query provided")
        return []

    for attempt in range(MAX_RETRIES):
        try:

            def ddgs_search():
                with DDGS() as ddgs:
                    return list(ddgs.text(query, max_results=8))

            results = search_circuit_breaker.call(ddgs_search)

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
                        {
                            "url": res.get("href", ""),
                            "title": res.get("title", ""),
                            "content": res.get("body", ""),
                            "query": query,
                        }
                    )

            logger.info(f"Found {len(formatted_results)} results for query: {query}")
            return formatted_results

        except Exception:
            logger.error(f"Error during search (attempt {attempt + 1})")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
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
        # copy_context carries callback/tracing config into worker threads;
        # ThreadPoolExecutor does not propagate contextvars on its own.
        ctx = contextvars.copy_context()
        future_to_query = {
            executor.submit(ctx.run, search.invoke, query): query for query in queries
        }
        for future in as_completed(future_to_query):
            query = future_to_query[future]
            try:
                results = future.result(timeout=SEARCH_TIMEOUT)
                if results is not None:
                    all_results.extend(results)
                    successful_queries += 1
                else:
                    failed_queries += 1
            except Exception as e:
                logger.error(f"Error during parallel search for query '{query}': {e}")
                failed_queries += 1

    # Dict preserves first-seen order while deduplicating
    seen_urls = {}
    unique_results = []
    duplicate_count = 0

    for result in all_results:
        url = result.get("url", "")
        if not url:
            continue
        if url not in seen_urls:
            seen_urls[url] = True
            unique_results.append(result)
        else:
            duplicate_count += 1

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
    if not url or not isinstance(url, str):
        logger.error(f"Invalid URL provided: {url}")
        return None

    if len(url.strip()) == 0:
        logger.error("Empty URL provided")
        return None

    if not url.startswith(("http://", "https://")):
        logger.error(f"Invalid URL scheme: {url}")
        return None

    # SSRF prevention
    if not is_safe_url(url):
        logger.error(f"Unsafe URL blocked (SSRF prevention): {url}")
        return None

    for attempt in range(MAX_RETRIES):
        try:
            headers = {
                "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36"
            }

            def get_url():
                current_url = url
                for _ in range(3):
                    response = requests.get(
                        current_url,
                        timeout=SCRAPE_TIMEOUT,
                        headers=headers,
                        allow_redirects=False,
                    )
                    if not response.is_redirect:
                        response.raise_for_status()
                        return response
                    location = response.headers.get("Location")
                    next_url = urljoin(current_url, location or "")
                    if not is_safe_url(next_url):
                        raise requests.RequestException("Unsafe redirect blocked")
                    current_url = next_url
                raise requests.RequestException("Too many redirects")

            response = scrape_circuit_breaker.call(get_url)
            soup = BeautifulSoup(response.content, "html.parser")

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

            return {
                "content": cleaned_text,
                "title": title,
                "publication_date": pub_date,
            }
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status in {401, 403, 404, 410}:
                logger.warning("Permanent scrape failure for %s: HTTP %s", url, status)
                return None
            logger.warning("Transient scrape failure for %s: HTTP %s", url, status)
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                return None
        except requests.exceptions.SSLError:
            logger.warning("Invalid TLS certificate for %s; skipping", url)
            return None
        except requests.RequestException:
            logger.warning(f"Error scraping {url} (attempt {attempt + 1})")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                return None
        except Exception:
            logger.error(f"Unexpected error scraping {url} (attempt {attempt + 1})")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                return None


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

    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        # copy_context carries callback/tracing config into worker threads;
        # ThreadPoolExecutor does not propagate contextvars on its own.
        ctx = contextvars.copy_context()
        future_to_url = {
            executor.submit(ctx.run, scrape.invoke, url): url for url in urls
        }
        for future in as_completed(future_to_url):
            url = future_to_url[future]
            try:
                content = future.result(timeout=SCRAPE_TIMEOUT)
                scraped_content[url] = content
                if content is not None:
                    successful_scrapes += 1
                else:
                    failed_scrapes += 1
            except Exception as e:
                logger.error(f"Error during parallel scraping of URL '{url}': {e}")
                scraped_content[url] = None
                failed_scrapes += 1

    return scraped_content


def calculate_relevance_score(content: str, topic: str) -> float:
    """
    Calculate a relevance score for content based on keyword overlap.

    Args:
        content (str): The content to evaluate
        topic (str): The research topic

    Returns:
        float: A relevance score between 0 and 1
    """
    return calculate_keyword_relevance_score(content, topic)


def calculate_keyword_relevance_score(content: str, topic: str) -> float:
    """
    Calculate a relevance score using keyword matching.

    Args:
        content (str): The content to evaluate
        topic (str): The research topic

    Returns:
        float: A relevance score between 0 and 1
    """
    if not content:
        return 0.0
    topic_terms = _source_terms(topic)
    content_terms = _source_terms(content)
    if not topic_terms:
        return 0.0
    score = (len(topic_terms & content_terms) / len(topic_terms)) * min(
        len(content) / 1000, 1.0
    )
    return min(score, 1.0)


def assess_source_credibility(url: str) -> float:
    """
    Assess the credibility of a source based on the URL.

    Args:
        url (str): The URL of the source

    Returns:
        float: A credibility score between 0 and 1
    """

    hostname = (urlparse(url).hostname or "").lower().removeprefix("www.")

    # Match the hostname, not a substring in the URL
    for domain in config.CREDIBLE_DOMAINS:
        if hostname == domain or hostname.endswith(f".{domain}"):
            return 0.9

    for domain in config.LESS_CREDIBLE_DOMAINS:
        if hostname == domain or hostname.endswith(f".{domain}"):
            return 0.3

    return 0.6


ACADEMIC_STOPWORDS = SOURCE_STOPWORDS | {
    "about",
    "best",
    "breakthroughs",
    "current",
    "debate",
    "guide",
    "latest",
    "paper",
    "papers",
    "practical",
    "research",
    "review",
    "studies",
    "study",
    "trends",
}


def _academic_terms(text: str) -> set[str]:
    return {
        term[:-1] if term.endswith("s") and len(term) > 3 else term
        for term in re.findall(r"[a-z0-9]+", text.lower())
        if term not in ACADEMIC_STOPWORDS and not term.isdigit() and len(term) > 2
    }


def academic_relevance_score(paper: dict, topic: str) -> float:
    """Score an academic result while requiring topic evidence in its title.

    Generic words such as ``LLM`` occur in papers from many unrelated fields.
    Requiring two topic terms in the title for a broad query prevents those
    papers from entering the expensive PDF-analysis stage.
    """
    topic_terms = _academic_terms(topic)
    title_terms = _academic_terms(paper.get("title", ""))
    summary_terms = _academic_terms(paper.get("summary", ""))
    if not topic_terms:
        return 0.0

    title_overlap = len(topic_terms & title_terms)
    summary_overlap = len(topic_terms & summary_terms)
    minimum_title_overlap = 2 if len(topic_terms) >= 3 else 1
    if title_overlap < minimum_title_overlap:
        return 0.0

    title_score = title_overlap / len(topic_terms)
    summary_score = min(summary_overlap / len(topic_terms), 1.0)
    return min(1.0, (title_score * 0.75) + (summary_score * 0.25))


arxiv_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=30)
semantic_scholar_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=30)
pdf_circuit_breaker = CircuitBreaker(failure_threshold=3, timeout=60)
semantic_scholar_rate_lock = threading.Lock()
semantic_scholar_last_request = 0.0
SEMANTIC_SCHOLAR_MIN_INTERVAL = 1.0


def _wait_for_semantic_scholar_slot() -> None:
    global semantic_scholar_last_request
    with semantic_scholar_rate_lock:
        now = time.monotonic()
        delay = SEMANTIC_SCHOLAR_MIN_INTERVAL - (now - semantic_scholar_last_request)
        if delay > 0:
            time.sleep(delay)
        semantic_scholar_last_request = time.monotonic()


@tool("arxiv_search")
def arxiv_search(query: str, max_results: int = 25, sort_by: str = "relevance"):
    """
    Search academic papers on arXiv.

    Args:
        query: Search query
        max_results: Max results (default: 25)
        sort_by: "relevance", "date-desc", or "date-asc"

    Returns:
        List of {id, title, authors, summary, published, pdf_url, categories}
    """
    if not query or not isinstance(query, str) or not query.strip():
        logger.error(f"Invalid arxiv search query: {query}")
        return []

    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"arXiv search: {query} (attempt {attempt + 1})")

            sort_mapping = {
                "relevance": arxiv.SortCriterion.Relevance,
                "date-desc": arxiv.SortCriterion.SubmittedDate,
                "date-asc": arxiv.SortCriterion.SubmittedDate,
            }
            sort_order_mapping = {
                "relevance": arxiv.SortOrder.Descending,
                "date-desc": arxiv.SortOrder.Descending,
                "date-asc": arxiv.SortOrder.Ascending,
            }

            sort_criterion = sort_mapping.get(sort_by, arxiv.SortCriterion.Relevance)
            sort_order = sort_order_mapping.get(sort_by, arxiv.SortOrder.Descending)

            def do_search():
                search_obj = arxiv.Search(
                    query=query,
                    max_results=max_results,
                    sort_by=sort_criterion,
                    sort_order=sort_order,
                )
                client = arxiv.Client(
                    page_size=max_results,
                    delay_seconds=3,
                    num_retries=MAX_RETRIES,
                )
                papers = []
                for result in client.results(search_obj):
                    papers.append(
                        {
                            "id": result.entry_id.split("/")[-1],
                            "title": result.title,
                            "authors": [a.name for a in result.authors],
                            "summary": result.summary,
                            "published": result.published.strftime("%Y-%m-%d")
                            if result.published
                            else None,
                            "pdf_url": result.pdf_url,
                            "categories": result.categories,
                            "source": "arxiv",
                            "query": query,
                        }
                    )
                return papers

            results = arxiv_circuit_breaker.call(do_search)
            logger.info(f"arXiv search found {len(results)} papers for: {query}")
            return results

        except CircuitBreakerOpen as e:
            logger.error(f"arXiv circuit breaker open: {e}")
            return []
        except Exception as e:
            logger.error(f"arXiv search error (attempt {attempt + 1}): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                logger.exception("arXiv search failed after all retries")
                return []


@tool("semantic_scholar_search")
def semantic_scholar_search(query: str, limit: int = 20):
    """
    Search academic papers on Semantic Scholar.

    Args:
        query: Search query
        limit: Max results (default: 20)

    Returns:
        List of {id, title, authors, summary, year, citation_count, pdf_url, venue, source}
    """
    if not query or not isinstance(query, str) or not query.strip():
        logger.error(f"Invalid semantic scholar query: {query}")
        return []

    for attempt in range(MAX_RETRIES):
        try:
            logger.info(f"Semantic Scholar search: {query} (attempt {attempt + 1})")

            def do_search():
                _wait_for_semantic_scholar_slot()
                headers = {"Accept": "application/json"}
                if config.SEMANTIC_SCHOLAR_API_KEY:
                    headers["x-api-key"] = config.SEMANTIC_SCHOLAR_API_KEY

                params = {
                    "query": query,
                    "limit": min(limit, 100),
                    "fields": "title,authors,abstract,year,citationCount,openAccessPdf,venue,externalIds",
                }
                with httpx.Client(timeout=30.0) as client:
                    resp = client.get(
                        "https://api.semanticscholar.org/graph/v1/paper/search",
                        params=params,
                        headers=headers,
                    )
                    resp.raise_for_status()
                    data = resp.json()

                results = []
                for paper in data.get("data", []):
                    paper_id = paper.get("paperId", "")
                    ext_ids = paper.get("externalIds", {}) or {}
                    arxiv_id = ext_ids.get("ArXiv", "")

                    pdf_url = None
                    oa_pdf = paper.get("openAccessPdf")
                    if oa_pdf and isinstance(oa_pdf, dict):
                        pdf_url = oa_pdf.get("url")

                    authors = [a.get("name", "") for a in (paper.get("authors") or [])]

                    results.append(
                        {
                            "id": paper_id,
                            "arxiv_id": arxiv_id,
                            "title": paper.get("title", ""),
                            "authors": authors,
                            "summary": paper.get("abstract", ""),
                            "year": paper.get("year"),
                            "citation_count": paper.get("citationCount", 0),
                            "pdf_url": pdf_url,
                            "venue": paper.get("venue", ""),
                            "source": "semantic_scholar",
                            "query": query,
                        }
                    )
                return results

            results = semantic_scholar_circuit_breaker.call(do_search)
            logger.info(f"Semantic Scholar found {len(results)} papers for: {query}")
            return results

        except CircuitBreakerOpen as e:
            logger.error(f"Semantic Scholar circuit breaker open: {e}")
            return []
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 429:
                logger.warning(
                    "Semantic Scholar rate limit reached; skipping remaining retry attempts"
                )
                return []
            logger.error(f"Semantic Scholar error (attempt {attempt + 1}): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                return []
        except Exception as e:
            logger.error(f"Semantic Scholar error (attempt {attempt + 1}): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                logger.exception("Semantic Scholar search failed after all retries")
                return []


@tool("download_paper_pdf")
def download_paper_pdf(paper_id: str, source: str = "arxiv"):
    """
    Download and extract text from a paper PDF.

    Args:
        paper_id: Paper ID (e.g., "2301.07041")
        source: "arxiv" only — arbitrary URL fetching is rejected to avoid SSRF.

    Returns:
        dict with {paper_id, text, title, pages, status}
    """
    if not paper_id or not isinstance(paper_id, str):
        logger.error(f"Invalid paper_id: {paper_id}")
        return {"paper_id": paper_id, "status": "error", "error": "invalid paper_id"}

    for attempt in range(MAX_RETRIES):
        try:
            pdf_url = None
            title = ""

            if source == "arxiv":
                logger.info(f"Resolving arXiv paper {paper_id}")

                def resolve_arxiv():
                    search_obj = arxiv.Search(id_list=[paper_id])
                    client = arxiv.Client(
                        page_size=1,
                        delay_seconds=3,
                        num_retries=MAX_RETRIES,
                    )
                    for result in client.results(search_obj):
                        return result.pdf_url, result.title
                    return None, None

                pdf_url, title = pdf_circuit_breaker.call(resolve_arxiv)
                if not pdf_url:
                    return {
                        "paper_id": paper_id,
                        "status": "error",
                        "error": "paper not found on arXiv",
                    }

            else:
                return {
                    "paper_id": paper_id,
                    "status": "error",
                    "error": f"unknown source: {source}",
                }

            logger.info(f"Downloading PDF: {pdf_url}")

            def download_pdf():
                resp = requests.get(pdf_url, timeout=config.PDF_DOWNLOAD_TIMEOUT)
                resp.raise_for_status()
                return resp.content

            pdf_content = pdf_circuit_breaker.call(download_pdf)

            pdf_file = BytesIO(pdf_content)
            pdf_reader = PyPDF2.PdfReader(pdf_file)
            pages = len(pdf_reader.pages)

            text_parts = []
            for page in pdf_reader.pages:
                extracted = page.extract_text()
                if extracted:
                    text_parts.append(extracted)
            full_text = "\n\n".join(text_parts)

            logger.info(
                f"Extracted {len(full_text)} chars from {pages} pages for paper {paper_id}"
            )
            return {
                "paper_id": paper_id,
                "text": full_text,
                "title": title,
                "pages": pages,
                "status": "success",
            }

        except CircuitBreakerOpen as e:
            logger.error(f"PDF circuit breaker open: {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                return {
                    "paper_id": paper_id,
                    "status": "error",
                    "error": "circuit breaker open",
                }
        except Exception as e:
            logger.error(f"PDF download error (attempt {attempt + 1}): {e}")
            if attempt < MAX_RETRIES - 1:
                time.sleep(BACKOFF_FACTOR**attempt)
            else:
                logger.exception("PDF download failed after all retries")
                return {"paper_id": paper_id, "status": "error", "error": str(e)}


@tool("chunk_paper_text")
def chunk_paper_text(
    text: str, paper_id: str, chunk_meta: Optional[Dict[str, Any]] = None
):
    """
    Chunk paper text and store the chunks for citation verification.

    Args:
        text: Full paper text
        paper_id: Paper ID for storage
        chunk_meta: Optional metadata dict

    Returns:
        dict with {paper_id, chunks_count, total_chunks, status}
    """
    if not text or not paper_id:
        return {
            "paper_id": paper_id,
            "chunks_count": 0,
            "status": "error",
            "error": "missing text or paper_id",
        }

    try:
        logger.info(f"Chunking {len(text)} chars for paper {paper_id}")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=config.CHUNK_SIZE,
            chunk_overlap=config.CHUNK_OVERLAP,
        )
        chunks = text_splitter.split_text(text)
        logger.info(f"Split into {len(chunks)} chunks")

        stored = [
            {
                "chunk_id": f"{paper_id}:{i}",
                "chunk_index": i,
                "text": chunk_text,
                "chunk_meta": chunk_meta or {},
            }
            for i, chunk_text in enumerate(chunks)
        ]
        add_chunks(paper_id, stored)

        logger.info(f"Stored {len(stored)} chunks for paper {paper_id}")
        return {
            "paper_id": paper_id,
            "chunks_count": len(stored),
            "total_chunks": len(stored),
            "status": "success",
        }

    except Exception as e:
        logger.exception(f"chunk_paper_text failed for paper {paper_id}")
        return {"paper_id": paper_id, "status": "error", "error": str(e)}


def academic_search_parallel(queries: list[str], sources: Optional[list[str]] = None):
    """
    Search multiple academic sources in parallel.

    Args:
        queries: List of search queries
        sources: Which sources to search (default: ["arxiv", "semantic_scholar"])

    Returns:
        Combined deduplicated results from all sources
    """
    if sources is None:
        sources = ["arxiv", "semantic_scholar"]

    all_results = []

    with ThreadPoolExecutor(max_workers=config.MAX_WORKERS) as executor:
        # Invoke the Tool wrapper, not .func, so tool runs surface in callbacks.
        ctx = contextvars.copy_context()
        futures = []
        for query in queries:
            for source in sources:
                if source == "arxiv":
                    futures.append(
                        executor.submit(
                            ctx.run,
                            arxiv_search.invoke,
                            {"query": query, "max_results": config.ARXIV_MAX_RESULTS},
                        )
                    )
                elif source == "semantic_scholar":
                    futures.append(
                        executor.submit(
                            ctx.run,
                            semantic_scholar_search.invoke,
                            {"query": query, "limit": config.SEMANTIC_SCHOLAR_LIMIT},
                        )
                    )

        for future in as_completed(futures):
            try:
                results = future.result(timeout=60)
                if results:
                    all_results.extend(results)
            except Exception as e:
                logger.error(f"Error in academic_search_parallel: {e}")

    seen_ids = set()
    unique_results = []
    for paper in all_results:
        dedup_key = paper.get("arxiv_id") or paper.get("id")
        if dedup_key not in seen_ids:
            seen_ids.add(dedup_key)
            unique_results.append(paper)

    logger.info(
        f"Academic search parallel: {len(queries)} queries across {sources}, "
        f"{len(unique_results)} unique results"
    )
    return unique_results


@tool("persist_paper")
def persist_paper(paper_data: dict):
    """
    Store or update a paper in the in-process store.

    Args:
        paper_data: Dict with id, title, authors, summary, published, categories, pdf_url, source

    Returns:
        dict with {status, paper_id}
    """
    paper_id = paper_data.get("id")
    if not paper_id:
        return {"status": "error", "error": "missing paper id"}

    upsert_paper(paper_data)
    logger.info(f"Persisted paper {paper_id}")
    return {"status": "success", "paper_id": paper_id}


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

        content_text = (
            content if isinstance(content, str) else content.get("content", "")
        )
        title = "" if isinstance(content, str) else content.get("title", "")
        if not content_text:
            continue

        searchable_text = f"{title}\n{content_text}"
        topic_terms = _source_terms(topic)
        overlap = len(topic_terms & _source_terms(searchable_text))
        required_overlap = 2 if len(topic_terms) >= 3 else 1
        if overlap < required_overlap:
            continue

        relevance_score = calculate_relevance_score(searchable_text, topic)

        credibility_score = assess_source_credibility(url)

        # Multiplicative gate: a low-credibility domain can't win on
        # keyword stuffing the way it could under a weighted average.
        combined_score = relevance_score * (0.5 + credibility_score)

        if combined_score >= min_score:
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

    sorted_articles = dict(
        sorted(
            scored_articles.items(), key=lambda x: x[1]["combined_score"], reverse=True
        )
    )
    return sorted_articles
