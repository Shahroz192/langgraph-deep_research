"""Specialized research agent for business and market research."""

import logging
from typing import List
from langchain_core.messages import HumanMessage
from langgraph_deep_research.llm_config import llm

logger = logging.getLogger(__name__)


class BusinessResearchAgent:
    """Agent specialized for business and market research topics."""

    def __init__(self):
        self.name = "Business Research Agent"
        self.domains = [
            "market",
            "business",
            "financial",
            "economic",
            "startup",
            "company",
            "industry",
            "revenue",
            "profit",
            "strategy",
        ]

    def is_relevant(self, topic: str) -> bool:
        """Check if this agent is relevant for the given topic."""
        return any(domain in topic.lower() for domain in self.domains)

    def generate_business_queries(self, topic: str, research_depth: str) -> List[str]:
        """Generate business-specific search queries."""
        logger.info(f"Generating business queries for topic: {topic}")

        depth_queries = {"shallow": 3, "normal": 5, "deep": 8}
        num_queries = depth_queries.get(research_depth, 5)

        prompt = f"""Generate {num_queries} high-quality, specific search queries for researching the business topic: {topic}
        Focus on business aspects such as:
        - Market analysis and size
        - Competitive landscape and key players
        - Business models and revenue streams
        - Financial performance and metrics
        - Growth strategies and expansion plans
        - Industry trends and future outlook
        - Challenges and opportunities
        
        Return only the queries, one per line."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            queries = [q.strip() for q in response.content.split("\n") if q.strip()]
            return queries
        except Exception as e:
            logger.error(f"Error generating business queries: {e}")
            # Fallback queries
            return [
                f"{topic} market analysis",
                f"{topic} business model",
                f"{topic} industry trends",
            ]

    def analyze_business_findings(self, content: str, topic: str) -> str:
        """Analyze business findings with focus on market and financial aspects."""
        logger.info(f"Analyzing business findings for topic: {topic}")

        prompt = f"""Analyze the following business content about {topic} and extract key business insights:
        - Market size and growth potential
        - Key competitors and market share
        - Business models and revenue streams
        - Financial performance and metrics
        - Strategic initiatives and partnerships
        - Industry trends and future outlook
        - SWOT analysis (strengths, weaknesses, opportunities, threats)
        
        Content:
        {content}
        
        Provide a structured analysis with clear sections and business insights.
        Focus on actionable intelligence for business decision makers."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as e:
            logger.error(f"Error analyzing business findings: {e}")
            return "Error occurred during business analysis."
