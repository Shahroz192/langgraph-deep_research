"""Coordinator for specialized research agents."""

import logging
from typing import List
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

    def select_agents(self, topic: str) -> List[object]:
        """Select the most appropriate agent(s) for the given topic using LLM."""
        logger.info(f"Selecting agents for topic: {topic}")

        from ..llm_config import llm
        from langchain_core.messages import HumanMessage

        agent_names = [agent.name for agent in self.agents]

        prompt = f"""Analyze the research topic "{topic}" and select the most appropriate research agent(s) from the following list:
        {", ".join(agent_names)}
        
        - Technical Research Agent: For technology, code, engineering, and software topics.
        - Business Research Agent: For market analysis, companies, finance, and industry trends.
        - Academic Research Agent: For scientific studies, theories, papers, and educational topics.
        
        You can select multiple agents if the topic intersects multiple domains (e.g., "AI in Healthcare" might need Technical and Academic).
        
        Return the names of the selected agents, one per line. If no specific agent is suitable, return nothing."""

        try:
            response = llm.invoke([HumanMessage(content=prompt)])
            selected_names = [
                name.strip() for name in response.content.split("\n") if name.strip()
            ]

            selected_agents = []
            for name in selected_names:
                for agent in self.agents:
                    if agent.name.lower() in name.lower():
                        selected_agents.append(agent)
                        break

            if selected_agents:
                logger.info(f"Selected agents: {[a.name for a in selected_agents]}")
                return selected_agents

        except Exception as e:
            logger.error(f"Error selecting agents with LLM: {e}")

        # Fallback to keyword matching if LLM fails or returns nothing
        logger.info("Falling back to keyword matching for agent selection")
        selected_agents = []
        for agent in self.agents:
            if any(domain in topic.lower() for domain in agent.domains):
                selected_agents.append(agent)

        if not selected_agents:
            logger.info("No specialized agent selected, using general approach")

        return selected_agents

    def generate_specialized_queries(
        self, topic: str, research_depth: str
    ) -> List[str]:
        """Generate queries using the selected specialized agent(s)."""
        agents = self.select_agents(topic)
        all_queries = []

        if agents:
            for agent in agents:
                try:
                    if hasattr(agent, "generate_technical_queries"):
                        all_queries.extend(
                            agent.generate_technical_queries(topic, research_depth)
                        )
                    elif hasattr(agent, "generate_business_queries"):
                        all_queries.extend(
                            agent.generate_business_queries(topic, research_depth)
                        )
                    elif hasattr(agent, "generate_academic_queries"):
                        all_queries.extend(
                            agent.generate_academic_queries(topic, research_depth)
                        )
                except Exception as e:
                    logger.error(
                        f"Error generating queries with agent {agent.name}: {e}"
                    )

        # If no queries generated (no agent or error), use fallback
        if not all_queries:
            return [topic]

        # Deduplicate while preserving order
        return list(dict.fromkeys(all_queries))

    def analyze_with_specialized_agent(self, content: str, topic: str) -> str:
        """Analyze content using the selected specialized agent(s)."""
        agents = self.select_agents(topic)
        analyses = []

        if agents:
            for agent in agents:
                try:
                    if hasattr(agent, "analyze_technical_findings"):
                        analyses.append(
                            f"--- {agent.name} Analysis ---\n"
                            + agent.analyze_technical_findings(content, topic)
                        )
                    elif hasattr(agent, "analyze_business_findings"):
                        analyses.append(
                            f"--- {agent.name} Analysis ---\n"
                            + agent.analyze_business_findings(content, topic)
                        )
                    elif hasattr(agent, "analyze_academic_findings"):
                        analyses.append(
                            f"--- {agent.name} Analysis ---\n"
                            + agent.analyze_academic_findings(content, topic)
                        )
                except Exception as e:
                    logger.error(f"Error analyzing with agent {agent.name}: {e}")

        if analyses:
            return "\n\n".join(analyses)

        # Fallback to general analysis
        return content
