"""Specialized research agent for academic and scientific research."""

import logging
from typing import List
from langchain_core.messages import HumanMessage
from langgraph_deep_research.llm_config import llm

logger = logging.getLogger(__name__)


class AcademicResearchAgent:
    """Agent specialized for academic and scientific research topics."""

    def __init__(self):
        self.name = "Academic Research Agent"
        self.domains = [
            "research",
            "study",
            "scientific",
            "academic",
            "paper",
            "publication",
            "theory",
            "experiment",
            "hypothesis",
            "peer review",
        ]

    def is_relevant(self, topic: str) -> bool:
        """Check if this agent is relevant for the given topic."""
        return any(domain in topic.lower() for domain in self.domains)

    def generate_academic_queries(self, topic: str, research_depth: str) -> List[str]:
        """Generate academic-specific search queries."""
        logger.info(f"Generating academic queries for topic: {topic}")

        depth_queries = {"shallow": 3, "normal": 5, "deep": 8}
        num_queries = depth_queries.get(research_depth, 5)

        prompt = f"""Generate {num_queries} high-quality, specific search queries for researching the academic/scientific topic: {topic}
        Focus on academic aspects such as:
        - Peer-reviewed research papers and publications
        - Scientific theories and hypotheses
        - Experimental methods and results
        - Literature reviews and meta-analyses
        - Research gaps and future directions
        - Academic institutions and researchers
        - Citations and references
        
        Return only the queries, one per line."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            queries = [q.strip() for q in response.content.split("\n") if q.strip()]
            return queries
        except Exception as e:
            logger.error(f"Error generating academic queries: {e}")
            # Fallback queries
            return [
                f"{topic} research paper",
                f"{topic} scientific study",
                f"{topic} literature review",
            ]

    def analyze_academic_findings(self, content: str, topic: str) -> str:
        """Analyze academic findings with focus on research methods and results."""
        logger.info(f"Analyzing academic findings for topic: {topic}")

        prompt = f"""Analyze the following academic content about {topic} and extract key research insights:
        - Research questions and hypotheses
        - Methodologies and experimental designs
        - Key findings and results
        - Statistical significance and confidence intervals
        - Limitations and potential biases
        - Implications for future research
        - Connections to existing literature
        
        Content:
        {content}
        
        Provide a structured analysis with clear sections and academic insights.
        Focus on methodological rigor and research contributions."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            return response.content
        except Exception as e:
            logger.error(f"Error analyzing academic findings: {e}")
            return "Error occurred during academic analysis."
