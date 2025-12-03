"""Fact checking agent for verifying research findings."""

import logging
from typing import List
from langchain_core.messages import HumanMessage
from ..llm_config import llm

logger = logging.getLogger(__name__)


class FactChecker:
    """Agent responsible for verifying facts and claims in the research."""

    def __init__(self):
        self.name = "Fact Checker"

    def verify_findings(self, findings: List[str], topic: str) -> str:
        """
        Verify the key claims in the findings.

        Args:
            findings: List of research findings/analyses
            topic: The research topic

        Returns:
            Verified and annotated findings
        """
        logger.info(f"Verifying findings for topic: {topic}")

        combined_findings = "\n\n".join(findings)

        # Step 1: Extract key claims that need verification
        claims_prompt = f"""Identify 3-5 critical factual claims from the following research findings about "{topic}" that should be verified.
        Focus on statistics, dates, specific events, or controversial statements.
        
        Findings:
        {combined_findings[:5000]}
        
        Return ONLY the claims, one per line."""

        try:
            response = llm.invoke([HumanMessage(content=claims_prompt)])
            claims = [c.strip() for c in response.content.split("\n") if c.strip()]
        except Exception as e:
            logger.error(f"Error extracting claims: {e}")
            return combined_findings

        if not claims:
            return combined_findings

        # Step 2: Verify claims (simplified for now, using LLM knowledge + search if needed)
        # In a full implementation, this would trigger new searches.
        # For now, we'll use a "self-correction" prompt which is often effective.

        verification_prompt = f"""Review the following claims from research about "{topic}". 
        For each claim, assess its accuracy based on general knowledge and logical consistency.
        If a claim seems doubtful or contradicts well-known facts, add a [Verification Needed] note.
        
        Claims:
        {chr(10).join(claims)}
        
        Original Findings:
        {combined_findings[:5000]}
        
        Return the Original Findings text, but append a "### Fact Check Report" section at the end 
        listing the claims and their verification status."""

        try:
            response = llm.invoke([HumanMessage(content=verification_prompt)])
            verified_content = response.content
            return verified_content
        except Exception as e:
            logger.error(f"Error verifying claims: {e}")
            return combined_findings
