import logging
from typing import Annotated, Dict, List, TypedDict, Literal
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import START, END, StateGraph
from langgraph.graph.message import add_messages
from .tools import (
    search,
    scrape,
    search_parallel,
    scrape_parallel,
    filter_and_score_content,
    set_max_workers,
    assess_source_credibility,
)
from .agents.coordinator import AgentCoordinator
from .llm_config import llm
import structlog

# Configure structured logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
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

load_dotenv()

tools = [search, scrape]
model_with_tools = llm.bind_tools(tools)

RESEARCH_DEPTH = "normal"
MAX_WORKERS = 5
MIN_RELEVANCE_SCORE = 0.1
MAX_ITERATIONS = 5


def set_research_options(
    depth: str = "normal", max_workers: int = 5, min_score: float = 0.1
):
    """Set research options for the agent."""
    global RESEARCH_DEPTH, MAX_WORKERS, MIN_RELEVANCE_SCORE
    RESEARCH_DEPTH = depth
    MAX_WORKERS = max_workers
    MIN_RELEVANCE_SCORE = min_score

    set_max_workers(max_workers)

    logger.info(
        f"Set research options: depth={depth}, max_workers={max_workers}, min_score={min_score}"
    )


class ResearchState(TypedDict):
    topic: str
    queries: List[str]
    articles: Dict[str, str]
    article_summaries: Dict[str, str]
    findings: List[str]
    report: str
    messages: Annotated[List[BaseMessage], add_messages]
    research_depth: str
    max_workers: int
    min_relevance_score: float
    progress_updates: List[str]
    research_history: List[Dict]
    source_credibility: Dict[str, float]
    complexity_score: float
    research_phase: str
    error_logs: List[str]
    intermediate_results: Dict[str, any]
    needs_more_research: bool
    sufficient_findings: bool
    source_categories: Dict[str, List[str]]
    key_insights: str
    iteration_count: int


def assess_topic_complexity(topic: str) -> float:
    """Assess the complexity of a research topic to determine research depth.

    Args:
        topic (str): The research topic

    Returns:
        float: A complexity score between 0 and 1
    """
    base_score = min(len(topic) / 50, 1.0)
    technical_indicators = [
        "algorithm",
        "framework",
        "implementation",
        "architecture",
        "neural",
        "machine learning",
        "quantum",
        "blockchain",
    ]
    tech_score = sum(
        1 for indicator in technical_indicators if indicator in topic.lower()
    )

    complexity = min(base_score + (tech_score * 0.1), 1.0)
    return complexity


def determine_research_depth(complexity_score: float) -> str:
    """Determine research depth based on topic complexity.

    Args:
        complexity_score (float): Topic complexity score between 0 and 1

    Returns:
        str: Research depth ("shallow", "normal", or "deep")
    """
    if complexity_score < 0.3:
        return "shallow"
    elif complexity_score < 0.7:
        return "normal"
    else:
        return "deep"


def generate_search_queries(state: ResearchState) -> ResearchState:
    """Generate search queries based on the research topic."""
    logger.info(f"Generating search queries for topic: {state['topic']}")

    complexity_score = assess_topic_complexity(state["topic"])
    research_depth = determine_research_depth(complexity_score)

    # Use agent coordinator for specialized query generation
    agent_coordinator = AgentCoordinator()
    queries = agent_coordinator.generate_specialized_queries(
        state["topic"], research_depth
    )

    progress_update = f"Assessed topic complexity: {complexity_score:.2f}. Research depth set to: {research_depth}"

    logger.info(f"Generated queries: {queries}")
    return {
        "queries": queries,
        "complexity_score": complexity_score,
        "research_depth": research_depth,
        "progress_updates": [progress_update],
        "research_phase": "query_generation",
        "iteration_count": 0,
    }


def refine_search_queries(state: ResearchState) -> ResearchState:
    """Refine search queries based on initial findings."""
    logger.info("Refining search queries based on initial findings")

    findings = state.get("findings", [])
    topic = state["topic"]
    all_findings = " ".join(findings)
    iteration_count = state.get("iteration_count", 0) + 1

    progress_update = f"Refining search queries based on {len(findings)} findings (Iteration {iteration_count})"

    prompt = f"""Based on the research topic "{topic}" and the following findings:
    {all_findings}
    Generate 2-3 new, specific search queries that would help deepen the research 
    and address potential knowledge gaps. Focus on aspects that need more detail 
    or different perspectives.
    Return only the queries, one per line."""
    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        refined_queries = [q.strip() for q in response.content.split("\n") if q.strip()]
    except Exception as e:
        logger.error(f"Error refining search queries: {e}")
        refined_queries = []  # Return empty list if refinement fails

    logger.info(f"Refined queries: {refined_queries}")
    return {
        "queries": refined_queries,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_phase": "query_refinement",
        "iteration_count": iteration_count,
    }


def search_information(state: ResearchState) -> ResearchState:
    """Search for information using the generated queries."""
    queries = state["queries"]
    logger.info(f"Searching for information using {len(queries)} queries")

    progress_update = f"Searching for information using {len(queries)} queries"

    try:
        results = search_parallel(queries)
    except Exception as e:
        logger.error(f"Error during search: {e}")
        results = []

    # Add to research history
    research_entry = {
        "phase": "search",
        "queries": queries,
        "results_count": len(results),
    }

    logger.info(f"Found {len(results)} unique results")
    return {
        "articles": {result["url"]: result["content"] for result in results},
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_history": state.get("research_history", []) + [research_entry],
        "research_phase": "search",
    }


def scrape_articles(state: ResearchState) -> ResearchState:
    """Scrape full content from the found articles."""
    articles = state["articles"]
    logger.info(f"Scraping content from {len(articles)} articles")

    progress_update = f"Scraping content from {len(articles)} articles"

    urls = list(articles.keys())

    try:
        scraped_content = scrape_parallel(urls)
    except Exception as e:
        logger.error(f"Error during scraping: {e}")
        scraped_content = {
            url: None for url in urls
        }  # Return None for all URLs if scraping fails

    research_entry = {
        "phase": "scraping",
        "urls_count": len(urls),
        "successful_scrapes": len(
            [c for c in scraped_content.values() if c is not None]
        ),
    }

    final_content = {}
    source_credibility = {}
    for url in urls:
        if scraped_content[url] and scraped_content[url].get("content"):
            final_content[url] = scraped_content[url]
        else:
            final_content[url] = {
                "content": articles[url],
                "title": "",
                "publication_date": None,
            }
        source_credibility[url] = assess_source_credibility(url)

    logger.info(
        f"Successfully scraped {len([c for c in final_content.values() if c.get('content')])} articles"
    )
    return {
        "articles": final_content,
        "source_credibility": source_credibility,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_history": state.get("research_history", []) + [research_entry],
        "research_phase": "scraping",
    }


def filter_and_score_articles(state: ResearchState) -> ResearchState:
    """Filter and score articles based on relevance to the research topic."""
    articles = state["articles"]
    topic = state["topic"]
    source_credibility = state.get("source_credibility", {})

    logger.info(
        f"Filtering and scoring {len(articles)} articles for relevance to topic: {topic}"
    )

    progress_update = f"Filtering and scoring {len(articles)} articles for relevance"

    articles_content = {
        url: data.get("content", "") if isinstance(data, dict) else data
        for url, data in articles.items()
    }
    try:
        filtered_articles = filter_and_score_content(
            articles_content, topic, MIN_RELEVANCE_SCORE
        )
    except Exception as e:
        logger.error(f"Error during filtering and scoring: {e}")
        filtered_articles = {}  # Return empty dict if filtering fails

    filtered_content_with_metadata = {}
    for url, data in filtered_articles.items():
        original_data = articles.get(url, {})
        if isinstance(original_data, dict):
            filtered_content_with_metadata[url] = {
                "content": data["content"],
                "title": original_data.get("title", ""),
                "publication_date": original_data.get("publication_date"),
                "relevance_score": data["relevance_score"],
                "credibility_score": source_credibility.get(url, 0.5),
                "combined_score": data.get("combined_score", data["relevance_score"]),
            }
        else:
            filtered_content_with_metadata[url] = {
                "content": data["content"],
                "title": "",
                "publication_date": None,
                "relevance_score": data["relevance_score"],
                "credibility_score": source_credibility.get(url, 0.5),
                "combined_score": data.get("combined_score", data["relevance_score"]),
            }

    # Add to research history
    research_entry = {
        "phase": "filtering",
        "initial_count": len(articles),
        "filtered_count": len(filtered_content_with_metadata),
    }

    logger.info(f"Filtered to {len(filtered_content_with_metadata)} relevant articles")
    return {
        "articles": filtered_content_with_metadata,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_history": state.get("research_history", []) + [research_entry],
        "research_phase": "filtering",
    }


def summarize_article(state: ResearchState) -> ResearchState:
    """Generate summaries for scraped articles using pre-summarization."""
    articles = state["articles"]
    logger.info("Generating summaries for articles")

    progress_update = f"Generating summaries for {len(articles)} articles"

    article_summaries = {}

    for url, article in articles.items():
        if isinstance(article, dict) and article.get("content"):
            content = article["content"]
            title = article.get("title", "")

            # Skip summarization for very short content
            if len(content.strip()) < 100:
                article_summaries[url] = content
                continue

            prompt = f"""Summarize the following article about {state["topic"]}. 
            Focus on the key points and main findings.
            
            Title: {title}
            Content: {content[:8000]}  # Limit content length for summarization
            
            Provide a concise summary that captures the essential information.
            Do not include any additional text, just the summary."""

            try:
                response = llm.invoke([HumanMessage(content=prompt)])
                article_summaries[url] = response.content
            except Exception as e:
                logger.error(f"Error summarizing article {url}: {e}")
                # Fallback to original content if summarization fails
                article_summaries[url] = content

    logger.info("Article summarization completed")
    return {
        "article_summaries": article_summaries,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_phase": "summarization",
    }


def analyze_findings(state: ResearchState) -> ResearchState:
    """Analyze the scraped content to extract key findings."""
    articles = state["articles"]
    article_summaries = state.get("article_summaries", {})
    topic = state["topic"]
    logger.info("Analyzing findings from scraped articles")

    progress_update = f"Analyzing findings from {len(articles)} articles"

    all_content = []
    for url, article in articles.items():
        if url in article_summaries and article_summaries[url]:
            content = article_summaries[url]
        else:
            content = (
                article.get("content", "") if isinstance(article, dict) else article
            )

        if isinstance(article, dict):
            title = article.get("title", "")
            pub_date = article.get("publication_date", "")
            source_info = f"Source: {url}"
            if title:
                source_info += f"\nTitle: {title}"
            if pub_date:
                source_info += f"\nPublication Date: {pub_date}"
            all_content.append(f"{source_info}\n{content}")
        else:
            all_content.append(f"Source: {url}\n{content}")

    all_content_str = "\n\n".join(all_content)

    research_entry = {"phase": "analysis", "articles_analyzed": len(articles)}

    # Use agent coordinator for specialized analysis
    agent_coordinator = AgentCoordinator()
    specialized_analysis = agent_coordinator.analyze_with_specialized_agent(
        all_content_str, topic
    )

    findings = [specialized_analysis]

    logger.info("Analysis completed")
    return {
        "findings": findings,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_history": state.get("research_history", []) + [research_entry],
        "research_phase": "analysis",
    }


def generate_report(state: ResearchState) -> ResearchState:
    """Generate a comprehensive research report."""
    findings = state["findings"]
    topic = state["topic"]
    articles = state.get("articles", {})
    logger.info(f"Generating final report on: {topic}")

    # Add progress update
    progress_update = f"Generating final report on: {topic}"

    prompt = f"""Create a comprehensive research report on the topic: {topic}
    
    Based on the following findings and analysis:
    {" ".join(findings)}
    
    The report should include:
    1. Executive Summary
       - Brief overview of the topic and key findings
       - Most important insights and their implications
    2. Introduction/Background
       - Context and significance of the topic
       - Historical development or background information
       - Scope and objectives of this research
    3. Key Findings (organized by themes)
       - Group related findings under clear thematic sections
       - Use specific subheadings for each theme
       - Include supporting evidence and examples
    4. Analysis and Insights
       - In-depth interpretation of the findings
       - Connections between different aspects of the topic
       - Trends, patterns, or contradictions identified
       - Implications for practice, policy, or future research
    5. Conclusion
       - Summary of main points
       - Overall significance of the findings
       - Limitations of current research
       - Recommendations for future work
    6. Sources (include all URLs from the research with titles and publication dates when available)
       - List all sources cited in the report
       - Format each source as: [Title](URL) (Publication Date)
       - If Title or Publication Date are not available, omit them but keep the URL
    7. Appendix (if relevant)
       - Additional data, charts, or detailed information that supports the main findings
    
    Format the report in Markdown with clear headings and subheadings using proper hierarchy (## for main sections, ### for subsections).
    Use bullet points and numbered lists where appropriate to improve readability.
    Ensure each section flows logically to the next.
    Use concise, professional language throughout the report.
    
    Do not include any additional text beyond these sections."""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        report = response.content
    except Exception as e:
        logger.error(f"Error generating report: {e}")
        report = f"# Error\n\nFailed to generate report for topic: {topic}\n\nPlease try again later."

    logger.info("Final report generated")
    # Add to research history
    research_entry = {"phase": "report_generation", "sources_count": len(articles)}

    return {
        "report": report,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_history": state.get("research_history", []) + [research_entry],
        "research_phase": "report_generation",
    }


def route_after_analysis(
    state: ResearchState,
) -> Literal["refine_queries", "generate_report"]:
    """Router function to determine next step after analysis."""
    findings = state.get("findings", [])
    iteration_count = state.get("iteration_count", 0) + 1

    if iteration_count > MAX_ITERATIONS:
        logger.warning(
            f"Maximum iterations ({MAX_ITERATIONS}) reached. Terminating loop."
        )
        return "generate_report"

    if not findings or len(findings) == 0:
        logger.warning("No findings available. Terminating loop.")
        return "generate_report"

    prompt = f"""Based on the following research findings: {" ".join(findings)[:2000]} about {state["topic"]}, determine if:
    1. The research is sufficient and comprehensive - return "generate_report"
    2. More research is needed to fill gaps - return "refine_queries"
    
    Consider: Are there unanswered questions? Is the coverage comprehensive?
    Return ONLY "refine_queries" or "generate_report"."""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        decision = response.content.strip().lower()
        logger.info(
            f"Routing decision: {decision} | Iteration count: {iteration_count}"
        )
        if decision == "generate_report":
            return "generate_report"
        else:
            return "refine_queries"

    except Exception as e:
        logger.error(f"Error during routing: {e}")
        return "refine_queries"


def assess_topic_complexity_node(state: ResearchState) -> ResearchState:
    """Node to assess topic complexity."""
    logger.info(f"Assessing complexity for topic: {state['topic']}")

    complexity_score = assess_topic_complexity(state["topic"])
    research_depth = determine_research_depth(complexity_score)

    progress_update = f"Assessed topic complexity: {complexity_score:.2f}. Research depth set to: {research_depth}"

    return {
        "complexity_score": complexity_score,
        "research_depth": research_depth,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_phase": "complexity_assessment",
    }


def categorize_sources_node(state: ResearchState) -> ResearchState:
    """Categorize sources by type and credibility."""
    logger.info("Categorizing sources by type and credibility")

    articles = state.get("articles", {})
    source_credibility = state.get("source_credibility", {})

    # Categorize sources by domain type
    source_categories = {
        "academic": [],
        "news": [],
        "blogs": [],
        "technical": [],
        "other": [],
    }

    for url in articles.keys():
        credibility = source_credibility.get(url, 0.5)
        if ".edu" in url or ".ac." in url:
            source_categories["academic"].append(url)
        elif any(
            news_domain in url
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
            blog_domain in url
            for blog_domain in [".blog", "blog.", "medium.com", "wordpress.com"]
        ):
            source_categories["blogs"].append(url)
        elif any(
            tech_domain in url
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

    progress_update = f"Categorized {len(articles)} sources: {len(source_categories['academic'])} academic, {len(source_categories['news'])} news, {len(source_categories['blogs'])} blogs, {len(source_categories['technical'])} technical"

    return {
        "source_categories": source_categories,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_phase": "source_categorization",
    }


def extract_key_insights_node(state: ResearchState) -> ResearchState:
    """Extract key insights from article summaries."""
    logger.info("Extracting key insights from article summaries")

    article_summaries = state.get("article_summaries", {})
    topic = state["topic"]

    all_summaries = "\n\n".join(
        [
            f"Source: {url}\nSummary: {summary}"
            for url, summary in article_summaries.items()
        ]
    )

    prompt = f"""Extract the top 5-10 key insights from the following article summaries about {topic}.
    Focus on insights that are novel, surprising, or particularly important to understanding the topic.
    
    Article Summaries:
    {all_summaries}
    
    Format your response as a numbered list of insights, with each insight being a complete sentence.
    For each insight, reference the source URL when possible.
    Do not include any additional text, just the numbered list."""

    try:
        response = llm.invoke([HumanMessage(content=prompt)])
        key_insights = response.content
    except Exception as e:
        logger.error(f"Error extracting key insights: {e}")
        key_insights = "Error occurred during key insights extraction."

    progress_update = (
        f"Extracted key insights from {len(article_summaries)} article summaries"
    )

    return {
        "key_insights": key_insights,
        "progress_updates": state.get("progress_updates", []) + [progress_update],
        "research_phase": "insights_extraction",
    }


def create_agent():
    """Create and compile the research agent graph."""
    logger.info("Creating research agent graph")

    graph = StateGraph(ResearchState)

    # Add specialized nodes for different research functions
    graph.add_node("generate_queries", generate_search_queries)
    graph.add_node("search_information", search_information)
    graph.add_node("scrape_articles", scrape_articles)
    graph.add_node("filter_and_score", filter_and_score_articles)
    graph.add_node("summarize_articles", summarize_article)
    graph.add_node("analyze_findings", analyze_findings)
    graph.add_node("generate_report", generate_report)
    graph.add_node("refine_queries", refine_search_queries)

    # New specialized nodes for enhanced research capabilities
    graph.add_node("assess_topic_complexity", assess_topic_complexity_node)
    graph.add_node("categorize_sources", categorize_sources_node)
    graph.add_node("extract_key_insights", extract_key_insights_node)

    # Define the workflow edges
    graph.add_edge(START, "assess_topic_complexity")
    graph.add_edge("assess_topic_complexity", "generate_queries")
    graph.add_edge("generate_queries", "search_information")
    graph.add_edge("search_information", "scrape_articles")
    graph.add_edge("scrape_articles", "categorize_sources")
    graph.add_edge("categorize_sources", "filter_and_score")
    graph.add_edge("filter_and_score", "summarize_articles")
    graph.add_edge("summarize_articles", "extract_key_insights")
    graph.add_edge("extract_key_insights", "analyze_findings")
    graph.add_conditional_edges(
        "analyze_findings",
        route_after_analysis,
        {"refine_queries": "refine_queries", "generate_report": "generate_report"},
    )
    graph.add_edge("refine_queries", "search_information")
    graph.add_edge("generate_report", END)

    compiled_graph = graph.compile()

    logger.info("Research agent graph created and compiled")
    return compiled_graph
