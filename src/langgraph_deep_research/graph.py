import json
import logging
import re
from urllib.parse import urlparse
from typing import Any, Dict, List, TypedDict, Literal, Optional
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langgraph.graph import START, END, StateGraph
from .tools import (
    search,
    scrape,
    search_parallel,
    scrape_parallel,
    filter_and_score_content,
    set_max_workers,
    assess_source_credibility,
    academic_search_parallel,
    academic_relevance_score,
    is_relevant_search_result,
    persist_paper,
    download_paper_pdf,
    chunk_paper_text,
)
from .core.claim_verifier import (
    ReportVerifier,
    attach_evidence_to_report,
    build_evidence,
)
from .llm_config import llm, gemini_llm
from .logging_config import configure_logging

configure_logging()
logger = logging.getLogger(__name__)

load_dotenv()

DEFAULT_MAX_ITERATIONS = 5
MAX_ACADEMIC_PAPERS = 8
MAX_ACADEMIC_QUERIES = 4
MAX_ANALYSIS_SOURCES = 12
MAX_TRIAGE_CANDIDATES = 25
QUERIES_FIRST_BATCH = 4
QUERIES_REFINE_BATCH = 3

SUBQUESTION_COUNTS = {"shallow": 3, "normal": 5, "deep": 8}


def get_research_config(
    depth: str = "normal", max_workers: int = 5, min_score: float = 0.1
) -> dict:
    """Get research configuration for the agent."""
    set_max_workers(max_workers)

    logger.info(
        f"Research config: depth={depth}, max_workers={max_workers}, min_score={min_score}"
    )

    return {
        "research_depth": depth,
        "max_workers": max_workers,
        "min_relevance_score": min_score,
        "max_iterations": DEFAULT_MAX_ITERATIONS,
    }


class ResearchState(TypedDict):
    topic: str
    queries: List[str]
    articles: Dict[str, Any]
    claims: List[Dict]
    subquestions: List[Dict]
    report: str
    research_depth: str
    max_workers: int
    min_relevance_score: float
    max_iterations: int
    research_history: List[Dict]
    source_credibility: Dict[str, float]
    source_categories: Dict[str, List[str]]
    iteration_count: int
    academic_papers: List[Dict]
    paper_analyses: Dict[str, Dict]
    paper_ids: List[str]
    literature_review: str
    citation_verification: Dict
    use_academic_sources: bool
    scraped_urls: List[str]


def _parse_json_block(text: str):
    """Parse a JSON object/array from an LLM response, tolerating code fences."""
    content = (text or "").strip()
    if content.startswith("```"):
        content = content.strip("`").strip()
        if content.startswith("json"):
            content = content[4:].strip()
    return json.loads(content)


def _norm_url(url: str) -> str:
    """Canonical form for fuzzy URL matching: no scheme/www/trailing slash."""
    url = (url or "").strip().lower()
    url = re.sub(r"^https?://", "", url)
    url = url.removeprefix("www.")
    return url.rstrip("/")


def plan_research(state: ResearchState) -> ResearchState:
    """Decompose the topic into subquestions with one LLM call.

    The outline drives everything downstream: each subquestion carries its own
    search query so refinement is deterministic, and the final report is
    rendered against this outline.
    """
    topic = state["topic"]

    prompt = f"""Decompose the research topic "{topic}" into independent subquestions that together cover it completely.

Each subquestion must be answerable by searching and reading sources. For each, write a specific web search query (a sub-question or named-entity query, not a generic short phrase). If the topic names a time range or asks about recent developments, include recency terms in relevant queries.

Also decide:
- "depth": "shallow" for simple topics ({SUBQUESTION_COUNTS["shallow"]} subquestions), "normal" for moderately complex ones ({SUBQUESTION_COUNTS["normal"]}), "deep" for highly technical or broad ones ({SUBQUESTION_COUNTS["deep"]}).
- "use_academic_sources": true if arXiv/Semantic Scholar would help (scientific, technical, or research-oriented topics), false otherwise.

Return ONLY a JSON object:
{{"depth": "...", "use_academic_sources": true, "subquestions": [{{"question": "...", "query": "..."}}]}}"""

    subquestions = []
    research_depth = "normal"
    use_academic = False
    try:
        response = gemini_llm.invoke([HumanMessage(content=prompt)])
        raw = response.content
        if isinstance(raw, list):
            raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
        plan = _parse_json_block(raw)
        research_depth = (
            plan.get("depth") if plan.get("depth") in SUBQUESTION_COUNTS else "normal"
        )
        use_academic = bool(plan.get("use_academic_sources"))
        for sq in plan.get("subquestions", []):
            question = (sq.get("question") or "").strip()
            query = (sq.get("query") or "").strip()
            if question and query:
                subquestions.append(
                    {"question": question, "query": query, "status": "open"}
                )
    except Exception as e:
        logger.error(f"Planning failed: {e}")

    if not subquestions:
        # Deterministic fallback keeps the pipeline alive without an LLM.
        subquestions = [{"question": topic, "query": topic, "status": "open"}]

    limit = SUBQUESTION_COUNTS.get(research_depth, 5)
    subquestions = subquestions[:limit]

    first_batch = subquestions[:QUERIES_FIRST_BATCH]
    for sq in first_batch:
        sq["status"] = "searched"
    queries = [sq["query"] for sq in first_batch]

    logger.info(
        "Planned %d subquestions (depth=%s, academic=%s); first batch: %s",
        len(subquestions),
        research_depth,
        use_academic,
        queries,
    )
    return {
        "subquestions": subquestions,
        "queries": queries,
        "research_depth": research_depth,
        "use_academic_sources": use_academic,
        "iteration_count": 1,
    }


def search_information(state: ResearchState) -> ResearchState:
    """Search for information using the generated queries."""
    queries = state["queries"]

    try:
        results = search_parallel(queries)
    except Exception as e:
        logger.error(f"Error during search: {e}")
        results = []

    accepted_results = [
        result
        for result in results
        if is_relevant_search_result(result, state.get("topic", ""))
    ]
    logger.info(
        "Accepted %d/%d web results after URL and relevance filtering",
        len(accepted_results),
        len(results),
    )

    research_entry = {
        "phase": "search",
        "queries": queries,
        "results_count": len(accepted_results),
    }

    new_articles = {}
    round_no = state.get("iteration_count", 1)
    for result in accepted_results:
        # Round tags let analysis reserve slots for fresh sources.
        new_articles[result["url"]] = {**result, "round": round_no}
    articles = {**state.get("articles", {}), **new_articles}

    return {
        "articles": articles,
        "research_history": state.get("research_history", []) + [research_entry],
    }


def scrape_articles(state: ResearchState) -> ResearchState:
    """Scrape full content from the found articles."""
    articles = state["articles"]
    scraped_urls = set(state.get("scraped_urls", []))
    urls = [url for url in articles if url not in scraped_urls]

    if not urls:
        logger.info("No new URLs to scrape")
        return {
            "articles": articles,
            "source_credibility": state.get("source_credibility", {}),
            "scraped_urls": list(scraped_urls),
        }

    try:
        scraped_content = scrape_parallel(urls)
    except Exception as e:
        logger.error(f"Error during scraping: {e}")
        scraped_content = {url: None for url in urls}

    research_entry = {
        "phase": "scraping",
        "urls_count": len(urls),
        "successful_scrapes": len(
            [c for c in scraped_content.values() if c is not None]
        ),
    }

    final_content = dict(articles)
    source_credibility = dict(state.get("source_credibility", {}))
    for url in urls:
        existing = articles[url]
        round_no = existing.get("round", 1) if isinstance(existing, dict) else 1
        if scraped_content[url] and scraped_content[url].get("content"):
            final_content[url] = {**scraped_content[url], "round": round_no}
        else:
            if isinstance(existing, dict):
                fallback_content = existing.get("content", "")
                fallback_title = existing.get("title", "")
                fallback_date = existing.get("publication_date")
            else:
                fallback_content = existing
                fallback_title = ""
                fallback_date = None
            final_content[url] = {
                "content": fallback_content,
                "title": fallback_title,
                "publication_date": fallback_date,
                "round": round_no,
            }
        source_credibility[url] = assess_source_credibility(url)

    return {
        "articles": final_content,
        "source_credibility": source_credibility,
        "scraped_urls": list(scraped_urls | set(urls)),
        "research_history": state.get("research_history", []) + [research_entry],
    }


def _triage_articles_with_llm(articles: Dict[str, Dict], topic: str) -> Dict[str, Dict]:
    """Rerank keyword-scored articles with one batched LLM relevance call.

    Keyword overlap rewards pages that merely mention topic words; on failure
    the keyword scores are kept — triage refines ranking, it is not a hard
    dependency of the pipeline.
    """
    candidates = sorted(
        articles.items(),
        key=lambda item: item[1].get("combined_score", 0.0),
        reverse=True,
    )[:MAX_TRIAGE_CANDIDATES]
    if not candidates:
        return articles

    listing = "\n".join(
        f"{i}. url: {url}\n"
        f"   title: {article.get('title', '')}\n"
        f"   snippet: {(article.get('content', '') or '')[:200]}"
        for i, (url, article) in enumerate(candidates)
    )
    prompt = f"""Rate how directly each source addresses the research topic: "{topic}"

{listing}

For each source return a relevance rating from 0.0 (unrelated or tangential) to 1.0 (directly and substantively about the topic).
Judge substance, not keyword matches: SEO pages, generic definitions, and pages mentioning a topic word only in passing must score low.
Return ONLY a JSON array like [{{"index": 0, "score": 0.9}}, ...] covering every index."""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        ratings = _parse_json_block(response.content)
        score_by_url = {}
        for rating in ratings:
            index = int(rating["index"])
            if not 0 <= index < len(candidates):
                continue
            score_by_url[candidates[index][0]] = max(
                0.0, min(float(rating["score"]), 1.0)
            )
    except Exception as e:
        logger.warning("LLM article triage failed; keeping keyword scores: %s", e)
        return articles

    rescored = dict(articles)
    for url, article in candidates:
        llm_score = score_by_url.get(url)
        if llm_score is None:
            continue
        merged = dict(article)
        merged["llm_relevance_score"] = llm_score
        merged["combined_score"] = round(
            0.6 * llm_score + 0.4 * article.get("combined_score", 0.0), 4
        )
        rescored[url] = merged
    return dict(
        sorted(
            rescored.items(),
            key=lambda x: x[1].get("combined_score", 0.0),
            reverse=True,
        )
    )


def filter_and_score_articles(state: ResearchState) -> ResearchState:
    """Filter and score articles based on relevance to the research topic."""
    articles = state["articles"]
    topic = state["topic"]
    source_credibility = state.get("source_credibility", {})
    min_score = state.get("min_relevance_score", 0.1)
    try:
        filtered_articles = filter_and_score_content(articles, topic, min_score)
    except Exception as e:
        logger.error(f"Error during filtering and scoring: {e}")
        filtered_articles = {}

    filtered_content_with_metadata = {}
    for url, data in filtered_articles.items():
        original_data = articles.get(url, {})
        filtered_content_with_metadata[url] = {
            "content": data["content"],
            "title": original_data.get("title", "")
            if isinstance(original_data, dict)
            else "",
            "publication_date": original_data.get("publication_date")
            if isinstance(original_data, dict)
            else None,
            "relevance_score": data["relevance_score"],
            "credibility_score": source_credibility.get(url, 0.5),
            "combined_score": data.get("combined_score", data["relevance_score"]),
        }

    filtered_content_with_metadata = _triage_articles_with_llm(
        filtered_content_with_metadata, topic
    )

    research_entry = {
        "phase": "filtering",
        "initial_count": len(articles),
        "filtered_count": len(filtered_content_with_metadata),
    }

    return {
        "articles": filtered_content_with_metadata,
        "research_history": state.get("research_history", []) + [research_entry],
    }


MAX_PER_HOSTNAME = 3


def _select_by_hostname(candidates, limit, host_counts):
    """Pick top candidates under the per-hostname cap, updating host_counts."""
    picked = []
    for url, article in candidates:
        if len(picked) >= limit:
            break
        hostname = (urlparse(url).hostname or "").lower().removeprefix("www.")
        if host_counts.get(hostname, 0) >= MAX_PER_HOSTNAME:
            continue
        host_counts[hostname] = host_counts.get(hostname, 0) + 1
        picked.append((url, article))
    return picked


def _rank_articles_for_analysis(articles: Dict[str, Any]) -> List[tuple]:
    """Sources for analysis: half the slots reserved for the newest round.

    Refinement rounds fetch sources specifically to answer open subquestions;
    a purely global score ranking lets earlier-round pages crowd them out of
    the analysis context, defeating the loop. The hostname cap still applies
    across both passes.
    """
    by_score = sorted(
        articles.items(),
        key=lambda item: (
            item[1].get("combined_score", 0.0) if isinstance(item[1], dict) else 0.0
        ),
        reverse=True,
    )
    current_round = max(
        (a.get("round", 1) for a in articles.values() if isinstance(a, dict)),
        default=1,
    )
    newest = [
        (url, a)
        for url, a in by_score
        if isinstance(a, dict) and a.get("round", 1) == current_round
    ]

    host_counts: Dict[str, int] = {}
    picked = _select_by_hostname(newest, MAX_ANALYSIS_SOURCES // 2, host_counts)
    chosen = {url for url, _ in picked}
    rest = [(url, a) for url, a in by_score if url not in chosen]
    picked += _select_by_hostname(rest, MAX_ANALYSIS_SOURCES - len(picked), host_counts)
    return picked


def analyze_findings(state: ResearchState) -> ResearchState:
    """Extract atomic claims with source references from the scraped content.

    Claims are the single material reports render from; the analysis also marks
    which subquestions the sources covered so the router can decide
    deterministically whether another search round is needed.
    """
    articles = state["articles"]
    topic = state["topic"]
    logger.info("Analyzing findings from scraped articles")

    ranked_articles = _rank_articles_for_analysis(articles)

    all_content = []
    for url, article in ranked_articles:
        content = article.get("content", "") if isinstance(article, dict) else article
        title = article.get("title", "") if isinstance(article, dict) else ""
        all_content.append(f"Source: {url}\nTitle: {title}\n{content[:2500]}")

    all_content_str = "\n\n".join(all_content)

    open_questions = [
        sq["question"]
        for sq in state.get("subquestions", [])
        if sq["status"] != "covered"
    ]
    outline_str = "\n".join(f"- {q}" for q in open_questions) or "- (none)"

    research_entry = {"phase": "analysis", "articles_analyzed": len(articles)}

    prompt = f"""You are analyzing research content about "{topic}".

RESEARCH OUTLINE — subquestions still being investigated:
{outline_str}

RESEARCH CONTENT (each block starts with its Source: URL):
{all_content_str[:15000]}

Extract atomic factual claims from the content. Rules:
- Each claim is one verifiable statement (max 2 sentences), not vague synthesis.
- Every claim MUST list the exact Source: URL(s) it came from.
- Attribute each claim to the outline subquestion it answers (copy the question text exactly), or use "" if none fits.
- When sources disagree, make that explicit in the claim text.

Return ONLY a JSON object:
{{"claims": [{{"text": "...", "source_urls": ["..."], "subquestion": "..."}}], "covered": ["<question text fully answered by the sources>"]}}"""

    parsed = None
    for model, label in ((gemini_llm, "gemini"), (llm, "primary")):
        try:
            response = model.invoke([HumanMessage(content=prompt)])
            raw = response.content
            if isinstance(raw, list):
                raw = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
            candidate = _parse_json_block(raw)
            if isinstance(candidate, dict) and isinstance(
                candidate.get("claims"), list
            ):
                parsed = candidate
                break
        except Exception as e:
            logger.error(f"Analysis via {label} failed: %s", e)

    valid_urls = set(articles.keys())
    url_lookup = {_norm_url(u): u for u in valid_urls}

    def _resolve_sources(raw_urls):
        """Map LLM-returned URLs onto actual article URLs.

        Models frequently paraphrase URLs (drop the scheme, mutate slashes);
        exact matching alone silently discards otherwise-valid claims.
        """
        resolved = []
        for raw in raw_urls or []:
            if raw in valid_urls:
                resolved.append(raw)
                continue
            match = url_lookup.get(_norm_url(raw))
            if match and match not in resolved:
                resolved.append(match)
        return resolved

    if parsed:
        claims = []
        dropped = 0
        for c in parsed.get("claims", []):
            text = (c.get("text") or "").strip()
            sources = _resolve_sources(c.get("source_urls"))
            if text and sources:
                claims.append(
                    {
                        "text": text,
                        "source_urls": sources,
                        "subquestion": (c.get("subquestion") or "").strip(),
                    }
                )
            elif text:
                dropped += 1
        if dropped:
            logger.warning(
                "%d/%d parsed claims had no resolvable source URL",
                dropped,
                dropped + len(claims),
            )
        covered_raw = {
            q.strip() for q in (parsed.get("covered") or []) if isinstance(q, str)
        }
    else:
        claims = []

    if not claims:
        # Crude per-source claims keep the report renderable when
        # both analysis models fail.
        logger.warning("Claim extraction failed; using deterministic per-source claims")
        claims = [
            {
                "text": f"{a.get('title', '')}: {a.get('content', '')[:400]}",
                "source_urls": [url],
                "subquestion": "",
            }
            for url, a in ranked_articles
            if isinstance(a, dict) and a.get("content")
        ]
        covered_raw = set()

    def _norm(s: str) -> str:
        return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()

    covered_norm = {_norm(q) for q in covered_raw}
    subquestions = []
    for sq in state.get("subquestions", []):
        has_claims = any(
            _norm(c["subquestion"]) == _norm(sq["question"]) for c in claims
        )
        if _norm(sq["question"]) in covered_norm or has_claims:
            sq = {**sq, "status": "covered"}
        subquestions.append(sq)

    uncovered = [sq["question"] for sq in subquestions if sq["status"] == "open"]
    logger.info(
        "Extracted %d claims; %d/%d subquestions covered",
        len(claims),
        len(subquestions) - len(uncovered),
        len(subquestions),
    )
    return {
        "claims": state.get("claims", []) + claims,
        "subquestions": subquestions,
        "research_history": state.get("research_history", []) + [research_entry],
    }


def route_after_analysis(
    state: ResearchState,
) -> Literal["refine_queries", "finalize"]:
    """Deterministic router: continue while budget remains and open subquestions exist."""
    iteration_count = state.get("iteration_count", 1)
    max_iterations = state.get("max_iterations", DEFAULT_MAX_ITERATIONS)

    if iteration_count >= max_iterations:
        logger.warning(f"Maximum iterations ({max_iterations}) reached. Finalizing.")
        return "finalize"

    if not state.get("claims"):
        logger.warning("No claims extracted. Finalizing.")
        return "finalize"

    if any(sq["status"] == "open" for sq in state.get("subquestions", [])):
        return "refine_queries"

    return "finalize"


def refine_queries(state: ResearchState) -> ResearchState:
    """Queue the next batch of open subquestions' pre-planned queries.

    No LLM call: the planner already assigned each subquestion a query, so a
    refinement round is just walking the outline.
    """
    subquestions = [dict(sq) for sq in state.get("subquestions", [])]
    batch = [sq for sq in subquestions if sq["status"] == "open"][:QUERIES_REFINE_BATCH]
    for sq in batch:
        sq["status"] = "searched"

    return {
        "queries": [sq["query"] for sq in batch],
        "subquestions": subquestions,
        "iteration_count": state.get("iteration_count", 1) + 1,
    }


def categorize_sources_node(state: ResearchState) -> ResearchState:
    """Categorize sources by type and credibility."""
    logger.info("Categorizing sources by type and credibility")

    articles = state.get("articles", {})

    source_categories = {
        "academic": [],
        "news": [],
        "blogs": [],
        "technical": [],
        "other": [],
    }

    for url in articles.keys():
        hostname = (urlparse(url).hostname or "").lower().removeprefix("www.")
        if hostname.endswith(".edu") or ".ac." in hostname:
            source_categories["academic"].append(url)
        elif any(
            news_domain in hostname
            for news_domain in [
                ".news",
                "news.",
                "reuters",
                "apnews",
                "bbc",
                "cnn",
                "nytimes",
            ]
        ):
            source_categories["news"].append(url)
        elif any(
            blog_domain in hostname
            for blog_domain in [".blog", "blog.", "medium.com", "wordpress.com"]
        ):
            source_categories["blogs"].append(url)
        elif any(
            tech_domain in hostname
            for tech_domain in [
                ".github",
                "docs.",
                "developer.",
                "api.",
                "techcrunch",
                "arxiv",
            ]
        ):
            source_categories["technical"].append(url)
        else:
            source_categories["other"].append(url)

    return {
        "source_categories": source_categories,
    }


def verify_citations_node(state: ResearchState) -> ResearchState:
    """Verify claims in the draft report against source papers."""
    logger.info("Verifying claims against source papers")

    report = state.get("report", "")
    paper_ids = state.get("paper_ids", [])

    if not report:
        logger.warning("No report to verify")
        return {
            "citation_verification": {
                "total_claims": 0,
                "verified_claims": 0,
                "report_section": "",
            }
        }

    verifier = ReportVerifier()
    verification = verifier.verify_report(report, paper_ids)
    verification["report_section"] = verifier.generate_citation_report(verification)

    paper_meta = {
        pid: analysis
        for pid, analysis in (state.get("paper_analyses") or {}).items()
        if isinstance(analysis, dict)
    }
    verification["evidence"] = build_evidence(verification, paper_meta)

    if verification["evidence"]:
        report = attach_evidence_to_report(report, verification["evidence"])
    elif verification.get("report_section"):
        report += "\n\n---\n\n" + verification["report_section"]

    logger.info(
        f"Citation verification: {verification['verified_claims']}/{verification['total_claims']} claims verified"
    )
    return {"citation_verification": verification, "report": report}


def search_academic_sources(state: ResearchState) -> ResearchState:
    """Search arXiv and Semantic Scholar in parallel; persist found papers."""
    if not state.get("use_academic_sources", False):
        logger.info("Academic sources disabled, skipping")
        return {"academic_papers": state.get("academic_papers", [])}

    queries = state.get("queries", [])[:MAX_ACADEMIC_QUERIES]
    if not queries:
        logger.warning("No queries for academic search")
        return {"academic_papers": state.get("academic_papers", [])}

    logger.info(f"Searching academic sources with {len(queries)} queries")
    try:
        papers = academic_search_parallel(queries)
        papers = [
            paper
            for paper in papers
            if academic_relevance_score(paper, state["topic"]) > 0
        ]
        papers = sorted(
            papers,
            key=lambda paper: academic_relevance_score(paper, state["topic"]),
            reverse=True,
        )[:MAX_ACADEMIC_PAPERS]
        for paper in papers:
            try:
                persist_paper.invoke({"paper_data": paper})
            except Exception as e:
                logger.warning(f"Failed to persist paper {paper.get('id')}: {e}")
        logger.info(f"Found {len(papers)} academic papers")
        previous = state.get("academic_papers", [])
        seen_ids = {p.get("id") or p.get("arxiv_id") for p in previous}
        combined = previous + [
            paper
            for paper in papers
            if (paper.get("id") or paper.get("arxiv_id")) not in seen_ids
        ]
        combined = sorted(
            combined,
            key=lambda paper: academic_relevance_score(paper, state["topic"]),
            reverse=True,
        )[:MAX_ACADEMIC_PAPERS]
        return {"academic_papers": combined}
    except Exception as e:
        logger.error(f"Academic search failed: {e}")
        return {"academic_papers": state.get("academic_papers", [])}


def extract_paper_content(state: ResearchState) -> ResearchState:
    """Download, extract, chunk, and analyze academic papers."""
    papers = state.get("academic_papers", [])
    existing = state.get("paper_analyses", {})

    if not papers:
        return {"paper_analyses": existing, "paper_ids": list(existing.keys())}

    logger.info(f"Extracting content from up to {min(len(papers), 3)} papers")
    analyses = dict(existing)
    processed_count = 0

    for paper in papers[:3]:
        pid = paper.get("arxiv_id") or paper.get("id")
        if not pid or pid in analyses:
            continue

        url = None
        if paper.get("source") == "arxiv":
            url = f"https://arxiv.org/abs/{pid}"
        elif paper.get("pdf_url"):
            url = paper.get("pdf_url")
        else:
            url = f"https://www.semanticscholar.org/paper/{pid}"

        logger.info(f"Processing paper {pid}: {paper.get('title', '')[:60]}")
        try:
            download_id = paper.get("arxiv_id")
            if paper.get("source") == "arxiv":
                download_id = pid

            pdf_result = (
                download_paper_pdf.invoke({"paper_id": download_id, "source": "arxiv"})
                if download_id
                else None
            )
            if not pdf_result or pdf_result.get("status") != "success":
                logger.warning(
                    f"No supported PDF available for {pid}, using abstract only"
                )
                pdf_text = paper.get("summary", "")
                pages = 0
            else:
                pdf_text = pdf_result.get("text", "")
                pages = pdf_result.get("pages", 0)

            if pdf_text and len(pdf_text) > 200:
                chunk_result = chunk_paper_text.invoke(
                    {"text": pdf_text, "paper_id": pid}
                )
                chunks_count = chunk_result.get("chunks_count", 0)
            else:
                chunks_count = 0

            analysis_text = pdf_text[:8000] if pdf_text else paper.get("summary", "")
            prompt = (
                f"Analyze the following academic paper.\n\n"
                f"Title: {paper.get('title', '')}\n"
                f"Authors: {', '.join(paper.get('authors', [])[:3])}\n"
                f"Summary: {paper.get('summary', '')[:500]}\n"
                f"Full text excerpt: {analysis_text[:5000]}\n\n"
                "Provide a structured analysis with:\n"
                "1. methodology: one word (empirical_experiment, theoretical_analysis, "
                "literature_survey, case_study, system_design, position_paper)\n"
                "2. key_results: list of 2-3 main findings\n"
                "3. contributions: list of 2-3 contributions\n"
                "4. limitations: list of 1-2 limitations\n\n"
                "Return ONLY a JSON object with keys: methodology, key_results, contributions, limitations"
            )
            response = llm.invoke([HumanMessage(content=prompt)])
            try:
                parsed = _parse_json_block(response.content)
            except json.JSONDecodeError:
                parsed = {
                    "methodology": "unknown",
                    "key_results": [],
                    "contributions": [],
                    "limitations": [],
                }

            analyses[pid] = {
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "summary": paper.get("summary", ""),
                "methodology": parsed.get("methodology", "unknown"),
                "key_results": parsed.get("key_results", []),
                "contributions": parsed.get("contributions", []),
                "limitations": parsed.get("limitations", []),
                "pages": pages,
                "chunks_count": chunks_count,
                "url": url,
            }
            processed_count += 1

        except Exception as e:
            logger.error(f"Failed to extract paper {pid}: {e}")
            analyses[pid] = {
                "title": paper.get("title", ""),
                "authors": paper.get("authors", []),
                "summary": paper.get("summary", ""),
                "methodology": "unknown",
                "key_results": [],
                "contributions": [],
                "limitations": [],
                "pages": 0,
                "chunks_count": 0,
                "url": url,
            }

    logger.info(f"Processed {processed_count} new papers, {len(analyses)} total")
    return {"paper_analyses": analyses, "paper_ids": list(analyses.keys())}


def generate_literature_review_node(state: ResearchState) -> ResearchState:
    """Generate a structured literature review from paper analyses."""
    analyses = state.get("paper_analyses", {})

    if len(analyses) < 2:
        logger.info("Skipping literature review: too few papers")
        return {"literature_review": ""}

    logger.info(f"Generating literature review from {len(analyses)} papers")
    paper_context = ""
    for pid, a in analyses.items():
        paper_context += (
            f"## Paper: {a.get('title', 'Unknown')} ({pid})\n"
            f"Authors: {', '.join(a.get('authors', [])[:3])}\n"
            f"Methodology: {a.get('methodology', 'N/A')}\n"
            f"Key Results: {a.get('key_results', [])}\n"
            f"Contributions: {a.get('contributions', [])}\n"
            f"Limitations: {a.get('limitations', [])}\n\n"
        )

    topic = state["topic"]
    claims_text = "\n".join(f"- {c['text']}" for c in state.get("claims", []))

    prompt = (
        f"You are writing a literature review section about: {topic}\n\n"
        f"Based on the following papers and claims:\n\n{paper_context}\n\n"
        f"Claims from analysis:\n{claims_text}\n\n"
        "Generate a structured literature review covering:\n"
        "1. **Thematic Organization** - Group papers by approach/methodology\n"
        "2. **Chronological Development** - How understanding evolved\n"
        "3. **Points of Consensus** - Where papers agree\n"
        "4. **Contradictions & Debates** - Where papers disagree\n"
        "5. **Research Gaps** - What has not been addressed\n\n"
        "For each claim about a paper, include the paper ID in brackets like [2301.07041].\n"
        "Format in markdown with clear headings."
    )
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        return {"literature_review": response.content}
    except Exception as e:
        logger.error(f"Literature review generation failed: {e}")
        return {"literature_review": ""}


def generate_report_draft(state: ResearchState) -> ResearchState:
    """Render the report from structured claims, organized by the research outline."""
    topic = state["topic"]
    claims = state.get("claims", [])
    subquestions = state.get("subquestions", [])
    articles = state.get("articles", {})
    source_credibility = state.get("source_credibility", {})
    logger.info(f"Generating report draft on: {topic}")

    grouped: Dict[str, List[Dict]] = {}
    for claim in claims:
        grouped.setdefault(claim.get("subquestion") or "General", []).append(claim)

    findings_blocks = []
    for question in [sq["question"] for sq in subquestions] + list(grouped):
        if question in findings_blocks or question not in grouped:
            continue
        lines = [f"### {question}"]
        for claim in grouped[question]:
            sources = " | ".join(claim["source_urls"])
            lines.append(f"- {claim['text']} [Sources: {sources}]")
        findings_blocks.append("\n".join(lines))
    findings_section = "\n\n".join(findings_blocks) or "No findings available."

    sources_section = (
        "\n".join(
            f"- URL: {url}"
            + (
                f" | Title: {a.get('title', '')}"
                if isinstance(a, dict) and a.get("title")
                else ""
            )
            + (
                f" | Credibility: {source_credibility.get(url, 'N/A')}"
                if source_credibility.get(url)
                else ""
            )
            for url, a in articles.items()
        )
        if articles
        else "No sources available."
    )

    outline_section = (
        "\n".join(f"- {sq['question']}" for sq in subquestions) or "- (none)"
    )

    prompt = f"""Create a comprehensive research report on the topic: {topic}

RESEARCH OUTLINE (every subquestion must be addressed — if sources left one unanswered, say so explicitly in its section rather than omitting it):
{outline_section}

EXTRACTED CLAIMS WITH SOURCES (the factual backbone — do not invent facts beyond these):
{findings_section}

SOURCES COLLECTED (use these for inline citations and the Sources section):
{sources_section}

The report should include:
1. Executive Summary
2. Introduction/Background — context, historical development, scope
3. Key Findings — one thematic section per outline subquestion, built from the extracted claims
4. Analysis and Insights — cross-source patterns, contradictions (state them explicitly), implications
5. Conclusion — summary, limitations of current research, recommendations for future work
6. Sources — ONLY sources from the SOURCES COLLECTED list, formatted as [Title](URL) (Credibility: Y)

CRITICAL RULES:
- Every factual claim in sections 2-4 MUST be followed by an inline citation in the format (Source: [Title](URL)).
- NEVER invent URLs or sources not in the SOURCES COLLECTED list.
- If sources conflict, note the contradiction explicitly rather than picking one side.
- Format in Markdown with proper heading hierarchy (## main sections, ### subsections).

Do not include any additional text beyond these sections."""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        report = response.content
    except Exception as e:
        logger.exception(f"Error generating report: {e}")
        raise RuntimeError(f"Report generation failed for topic: {topic}") from e

    literature_review = state.get("literature_review", "")
    if literature_review:
        report = literature_review + "\n\n---\n\n" + report

    research_entry = {"phase": "report_draft", "sources_count": len(articles)}
    return {
        "report": report,
        "research_history": state.get("research_history", []) + [research_entry],
    }


def critique_report_node(state: ResearchState) -> ResearchState:
    """Review the draft against the outline once; return the revised report.

    One bounded revision pass — catches unaddressed subquestions, unsupported
    generalizations, and unacknowledged contradictions before verification.
    """
    draft = state.get("report", "")
    if not draft:
        return {"report": draft}

    outline_section = (
        "\n".join(f"- {sq['question']}" for sq in state.get("subquestions", []))
        or "- (none)"
    )

    prompt = f"""Review this research report draft against its research outline.

OUTLINE:
{outline_section}

DRAFT:
{draft}

Fix only these defects, keeping everything else unchanged:
1. An outline subquestion not addressed anywhere — add a short section stating what the sources did and did not establish.
2. Unsupported superlatives or generalizations ("most important", "revolutionary") not tied to a cited source — tone them down or tie them to evidence.
3. Source disagreements stated without acknowledgment — note the conflict explicitly.

Return the FULL revised report in Markdown. If the draft has none of these defects, return it unchanged. Do not add commentary."""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        revised = response.content.strip()
        # A degenerate revision must not destroy a good draft.
        if len(revised) >= len(draft) * 0.5:
            logger.info("Report critique applied revisions")
            return {
                "report": revised,
                "research_history": state.get("research_history", [])
                + [{"phase": "critique"}],
            }
        logger.warning("Critique returned a degenerate revision; keeping draft")
    except Exception as e:
        logger.error(f"Report critique failed; keeping draft: {e}")
    return {"report": draft}


def generate_figures_node(state: ResearchState) -> ResearchState:
    """Turn extracted claims into book-style illustrations (mermaid diagrams).

    Figures are additive decoration: on any failure the report ships unchanged.
    """
    report = state.get("report", "")
    claims = state.get("claims", [])
    if not report or len(claims) < 4:
        return {"report": report}

    topic = state.get("topic", "")
    claims_text = "\n".join(
        f"- [{c.get('subquestion') or 'general'}] {c['text']}" for c in claims[:40]
    )

    prompt = f"""Decide whether the research report on "{topic}" benefits from illustrations, like diagrams accompanying a science textbook chapter. Only create a figure when it genuinely aids comprehension — a report about opinions, advice, product comparisons, or subjective topics needs NO figures, and returning [] is a valid, correct answer.

EXTRACTED CLAIMS (the only facts you may use):
{claims_text}

If and only if figures help, pick the medium that fits the content:
- "diagram": mermaid code ("timeline" for chronology, "flowchart LR"/"flowchart TD" for structures, processes, relationships). Best for architecture, history, biology, mechanisms.
- "chart": quantitative comparison found in the claims. Provide labels and one or more named series of numbers copied EXACTLY from the claims. Skip if claims contain no comparable numbers.
- "molecule": chemical structure. Only for well-known molecules; give standard SMILES. Never invent a SMILES string.
- "equation": a formula central to the topic as LaTeX between $$...$$.

Rules:
- Every label, number, and symbol must come from the claims above. NEVER invent facts.
- Diagram node labels short (< 6 words); 5-9 nodes per diagram.
- Prefer fewer, high-value figures over filling a quota.
- Return ONLY a JSON array where each item has "title", "caption", and exactly one payload key:
  {{"title": "...", "caption": "...", "diagram": "mermaid code"}}
  {{"title": "...", "caption": "...", "chart": {{"labels": ["a","b"], "series": [{{"name": "n", "data": [1, 2]}}]}}}}
  {{"title": "...", "caption": "...", "molecule": {{"name": "...", "smiles": "..."}}}}
  {{"title": "...", "caption": "...", "equation": "\\\\frac{{1}}{{2}}mv^2"}}
  Return [] when no figure would genuinely help."""

    figures = []
    for model in (gemini_llm, llm):
        try:
            response = model.invoke([HumanMessage(content=prompt)])
            parsed = _parse_json_block(response.content)
            if isinstance(parsed, list):
                for fig in parsed:
                    title = (fig.get("title") or "").strip()
                    caption = (fig.get("caption") or "").strip()
                    payload = _figure_payload(fig)
                    if title and payload:
                        figures.append(
                            {
                                "title": title,
                                "caption": caption,
                                "kind": payload[0],
                                "payload": payload[1],
                            }
                        )
            if figures:
                break
        except Exception as e:
            logger.warning("Figure generation failed: %s", e)

    if not figures:
        logger.warning("No figures generated; shipping report without illustrations")
        return {"report": report}

    lines = ["## Figures", ""]
    for i, fig in enumerate(figures[:3], start=1):
        lines.append(f"### Figure {i}. {fig['title']}")
        lines.append("")
        lines.append(_render_figure_markdown(fig))
        if fig["caption"]:
            lines.append("")
        lines.append(f"*{fig['caption']}*" if fig["caption"] else "")
        lines.append("")

    figures_section = "\n".join(lines)
    anchor = report.find("\n## 6. Sources")
    if anchor == -1:
        anchor = report.find("\n## Sources")
    if anchor != -1:
        report = report[:anchor] + "\n" + figures_section + report[anchor:]
    else:
        report = report + "\n" + figures_section

    logger.info("Embedded %d figures into the report", min(len(figures), 3))
    return {
        "report": report,
        "research_history": state.get("research_history", [])
        + [{"phase": "figures", "count": min(len(figures), 3)}],
    }


def _figure_payload(fig: Dict):
    """Return (kind, payload) for the first recognized figure payload key."""
    if fig.get("diagram"):
        return "diagram", str(fig["diagram"]).strip().strip("`")
    if isinstance(fig.get("chart"), dict):
        labels = fig["chart"].get("labels")
        series = fig["chart"].get("series")
        if labels and series:
            return "chart", {"labels": labels, "series": series}
    if isinstance(fig.get("molecule"), dict):
        smiles = (fig["molecule"].get("smiles") or "").strip()
        name = (fig["molecule"].get("name") or "").strip()
        if smiles and smiles.isascii():
            return "molecule", {"name": name, "smiles": smiles}
    if fig.get("equation"):
        return "equation", str(fig["equation"]).strip()
    return None


def _render_figure_markdown(fig: Dict) -> str:
    """Serialize one figure as a fenced block its client-side renderer picks up."""
    kind, payload = fig["kind"], fig["payload"]
    if kind == "equation":
        return f"$$\n{payload}\n$$"
    # Fence language must match the renderer's lookup (mermaid, chart, smiles).
    language = {"diagram": "mermaid", "chart": "chart", "molecule": "smiles"}[kind]
    if kind == "chart":
        body = json.dumps(payload, indent=2)
    elif kind == "molecule":
        body = f"{payload.get('name', '')} {payload['smiles']}".strip()
    else:
        body = payload
    return f"```{language}\n{body}\n```"


def create_agent():
    """Create and compile the research agent graph."""
    logger.info("Creating research agent graph")

    graph = StateGraph(ResearchState)

    graph.add_node("plan_research", plan_research)
    graph.add_node("search_information", search_information)
    graph.add_node("search_academic", search_academic_sources)
    graph.add_node("scrape_articles", scrape_articles)
    graph.add_node("categorize_sources", categorize_sources_node)
    graph.add_node("filter_and_score", filter_and_score_articles)
    graph.add_node("extract_papers", extract_paper_content)
    graph.add_node("analyze_findings", analyze_findings)
    graph.add_node("refine_queries", refine_queries)
    graph.add_node("generate_literature_review", generate_literature_review_node)
    graph.add_node("generate_report_draft", generate_report_draft)
    graph.add_node("critique_report", critique_report_node)
    graph.add_node("verify_citations", verify_citations_node)

    # Planner → parallel search
    graph.add_edge(START, "plan_research")
    graph.add_edge("plan_research", "search_information")
    graph.add_edge("plan_research", "search_academic")

    # Both searches merge into processing pipeline
    graph.add_edge("search_information", "scrape_articles")
    graph.add_edge("search_academic", "scrape_articles")

    graph.add_edge("scrape_articles", "categorize_sources")
    graph.add_edge("categorize_sources", "filter_and_score")
    graph.add_edge("filter_and_score", "extract_papers")
    graph.add_edge("extract_papers", "analyze_findings")

    # Loop while open subquestions remain; deterministic router, no LLM call
    graph.add_conditional_edges(
        "analyze_findings",
        route_after_analysis,
        {
            "refine_queries": "refine_queries",
            "finalize": "generate_literature_review",
        },
    )
    graph.add_edge("refine_queries", "search_information")

    # Outline-driven draft → one critique pass → figures → citation verification
    graph.add_node("generate_figures", generate_figures_node)
    graph.add_edge("generate_literature_review", "generate_report_draft")
    graph.add_edge("generate_report_draft", "critique_report")
    graph.add_edge("critique_report", "generate_figures")
    graph.add_edge("generate_figures", "verify_citations")
    graph.add_edge("verify_citations", END)

    compiled_graph = graph.compile()

    logger.info("Research agent graph created and compiled")
    return compiled_graph
