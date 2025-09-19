"""Specialized research agent for technical topics."""

import logging
from typing import List
from langchain_core.messages import HumanMessage
from langgraph_deep_research.llm_config import llm

logger = logging.getLogger(__name__)


class TechnicalResearchAgent:
    """Agent specialized for technical research topics."""

    def __init__(self):
        self.name = "Technical Research Agent"
        self.domains = [
            "algorithm",
            "framework",
            "implementation",
            "architecture",
            "neural",
            "machine learning",
            "quantum",
            "blockchain",
            "api",
        ]

    def is_relevant(self, topic: str) -> bool:
        """Check if this agent is relevant for the given topic."""
        return any(domain in topic.lower() for domain in self.domains)

    def generate_technical_queries(self, topic: str, research_depth: str) -> List[str]:
        """Generate technical-specific search queries."""
        logger.info(f"Generating technical queries for topic: {topic}")

        depth_queries = {"shallow": 3, "normal": 5, "deep": 8}
        num_queries = depth_queries.get(research_depth, 5)

        prompt = f"""Generate {num_queries} high-quality, specific search queries for researching the technical topic: {topic}
        Focus on technical aspects such as:
        - Implementation details and code examples
        - Technical specifications and architecture
        - Performance benchmarks and optimization techniques
        - Comparison of different approaches or frameworks
        - Best practices and common pitfalls
        - Recent advances and cutting-edge developments
        
        Return only the queries, one per line."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            queries = [q.strip() for q in response.content.split("\n") if q.strip()]
            return queries
        except Exception as e:
            logger.error(f"Error generating technical queries: {e}")
            # Fallback queries
            return [
                f"{topic} implementation",
                f"{topic} best practices",
                f"{topic} technical specification",
            ]

    def analyze_technical_findings(self, content: str, topic: str) -> str:
        """Analyze technical findings with focus on implementation details."""
        logger.info(f"Analyzing technical findings for topic: {topic}")

        prompt = f"""Analyze the following technical content about {topic} and extract key technical insights:
        - Implementation approaches and patterns
        - Performance characteristics and benchmarks
        - Technical trade-offs and considerations
        - Code examples and pseudocode
        - Architecture diagrams or system design elements
        
        Content:
        {content}
        
        Provide a structured analysis with clear sections and technical details.
        Focus on actionable insights for developers and engineers."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as e:
            logger.error(f"Error analyzing technical findings: {e}")
            return "Error occurred during technical analysis."
