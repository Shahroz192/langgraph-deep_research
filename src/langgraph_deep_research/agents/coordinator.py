"""Coordinator for specialized research agents."""

import logging
from typing import List, Optional
from .technical_agent import TechnicalResearchAgent
from .business_agent import BusinessResearchAgent
from .academic_agent import AcademicResearchAgent

logger = logging.getLogger(__name__)


class AgentCoordinator:
    """Coordinates multiple specialized research agents."""

    def __init__(self):
        self.agents = [
            TechnicalResearchAgent(),
            BusinessResearchAgent(),
            AcademicResearchAgent(),
        ]

    def select_agent(self, topic: str) -> Optional[object]:
        """Select the most appropriate agent for the given topic."""
        logger.info(f"Selecting agent for topic: {topic}")

        # Score each agent based on relevance
        agent_scores = []
        for agent in self.agents:
            score = sum(1 for domain in agent.domains if domain in topic.lower())
            agent_scores.append((agent, score))

        # Sort by score (descending)
        agent_scores.sort(key=lambda x: x[1], reverse=True)

        # Return the agent with the highest score, or None if no relevant agent
        if agent_scores and agent_scores[0][1] > 0:
            selected_agent = agent_scores[0][0]
            logger.info(f"Selected agent: {selected_agent.name}")
            return selected_agent

        logger.info("No specialized agent selected, using general approach")
        return None

    def generate_specialized_queries(
        self, topic: str, research_depth: str
    ) -> List[str]:
        """Generate queries using the most appropriate specialized agent."""
        agent = self.select_agent(topic)
        if agent:
            if hasattr(agent, "generate_technical_queries"):
                return agent.generate_technical_queries(topic, research_depth)
            elif hasattr(agent, "generate_business_queries"):
                return agent.generate_business_queries(topic, research_depth)
            elif hasattr(agent, "generate_academic_queries"):
                return agent.generate_academic_queries(topic, research_depth)

        # Fallback to general query generation
        return [topic]

    def analyze_with_specialized_agent(self, content: str, topic: str) -> str:
        """Analyze content using the most appropriate specialized agent."""
        agent = self.select_agent(topic)
        if agent:
            if hasattr(agent, "analyze_technical_findings"):
                return agent.analyze_technical_findings(content, topic)
            elif hasattr(agent, "analyze_business_findings"):
                return agent.analyze_business_findings(content, topic)
            elif hasattr(agent, "analyze_academic_findings"):
                return agent.analyze_academic_findings(content, topic)

        # Fallback to general analysis
        return content
