import os
import logging
from typing import Annotated, Dict, List, TypedDict
from dotenv import load_dotenv
from langchain_core.messages import BaseMessage, HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from .tools import search, scrape

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

load_dotenv()

llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash", api_key=os.getenv("GEMINI_API_KEY")
)
tools = [search, scrape]
model_with_tools = llm.bind_tools(tools)


class ResearchState(TypedDict):
    topic: str
    queries: List[str]
    articles: Dict[str, str]
    findings: List[str]
    report: str
    messages: Annotated[List[BaseMessage], add_messages]


def generate_search_queries(state: ResearchState) -> ResearchState:
    """Generate search queries based on the research topic."""
    logger.info(f"Generating search queries for topic: {state['topic']}")

    prompt = f"""Generate 3-5 high-quality, specific search queries for researching the topic: {state['topic']}
    The queries should cover different aspects of the topic to ensure comprehensive research.
    Return only the queries, one per line."""

    response = llm.invoke([HumanMessage(content=prompt)])
    queries = [q.strip() for q in response.content.split("\n") if q.strip()]

    logger.info(f"Generated queries: {queries}")
    return {"queries": queries}


def search_information(state: ResearchState) -> ResearchState:
    """Search for information using the generated queries."""
    queries = state["queries"]
    logger.info(f"Searching for information using {len(queries)} queries")
    all_results = []
    for query in queries:
        logger.info(f"Searching for: {query}")
        results = search.invoke(query)
        all_results.extend(results)
    unique_results = []
    seen_urls = set()
    for result in all_results:
        if result["url"] not in seen_urls:
            unique_results.append(result)
            seen_urls.add(result["url"])

    logger.info(f"Found {len(unique_results)} unique results")
    return {"articles": {result["url"]: result["content"] for result in unique_results}}


def scrape_articles(state: ResearchState) -> ResearchState:
    """Scrape full content from the found articles."""
    articles = state["articles"]
    logger.info(f"Scraping content from {len(articles)} articles")

    scraped_content = {}
    for url, snippet in articles.items():
        logger.info(f"Scraping: {url}")
        content = scrape.invoke(url)
        if content:
            scraped_content[url] = content
        else:
            scraped_content[url] = snippet

    logger.info(f"Successfully scraped {len(scraped_content)} articles")
    return {"articles": scraped_content}


def analyze_findings(state: ResearchState) -> ResearchState:
    """Analyze the scraped content to extract key findings."""
    articles = state["articles"]
    logger.info("Analyzing findings from scraped articles")

    all_content = "\n\n".join(
        [f"Source: {url}\n{content}" for url, content in articles.items()]
    )

    prompt = f"""Analyze the following research content about {state['topic']} and extract the key findings,
    important points, and insights. Organize the information in a structured way.
    
    Content:
    {all_content}
    
    Provide a comprehensive analysis with clear sections and bullet points."""

    response = llm.invoke([HumanMessage(content=prompt)])
    findings = [response.content]

    logger.info("Analysis completed")
    return {"findings": findings}


def generate_report(state: ResearchState) -> ResearchState:
    """Generate a comprehensive research report."""
    findings = state["findings"]
    topic = state["topic"]
    logger.info(f"Generating final report on: {topic}")

    prompt = f"""Create a comprehensive research report on the topic: {topic}
    
    Based on the following findings and analysis:
    {' '.join(findings)}
    
    The report should include:
    1. Executive Summary
    2. Introduction/Background
    3. Key Findings (organized by themes)
    4. Analysis and Insights
    5. Conclusion
    6. Sources (include all URLs from the research)
    
    Format the report in Markdown with clear headings and subheadings.
    Don't write any thing else other then these headings.
    Don't use excessive new lines.
    For topic related to Computer science, make report more technical and detailed and information rich.
    For topic related to Business, make report more business oriented and detailed.
    For topic related to Health, make report more health oriented and detailed.
    For topic related to Science, make report more scientific and detailed.
    For topic related to Technology, make report more technology oriented and detailed.
    """

    response = llm.stream([HumanMessage(content=prompt)])
    report = ""
    for chunk in response:
        report += chunk.content
        print(chunk.content, end="")

    logger.info("Final report generated")
    return {"report": report}


def create_agent():
    """Create and compile the research agent graph."""
    logger.info("Creating research agent graph")

    graph = StateGraph(ResearchState)

    graph.add_node("generate_queries", generate_search_queries)
    graph.add_node("search_information", search_information)
    graph.add_node("scrape_articles", scrape_articles)
    graph.add_node("analyze_findings", analyze_findings)
    graph.add_node("generate_report", generate_report)

    graph.add_edge(START, "generate_queries")
    graph.add_edge("generate_queries", "search_information")
    graph.add_edge("search_information", "scrape_articles")
    graph.add_edge("scrape_articles", "analyze_findings")
    graph.add_edge("analyze_findings", "generate_report")
    graph.add_edge("generate_report", END)

    compiled_graph = graph.compile()

    logger.info("Research agent graph created and compiled")
    return compiled_graph
