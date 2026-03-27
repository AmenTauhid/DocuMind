"""Analysis Agent — cross-document analysis, contradictions, and recommendations."""

import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.researcher import ResearchResult
from src.core.prompts import ANALYST_PROMPT
from src.models.schemas import AnalysisResult, ExtractionResult

logger = logging.getLogger(__name__)


class AnalystAgent:
    """Performs deep analysis on research findings and extracted data."""

    def __init__(self, llm: ChatAnthropic) -> None:
        """Initialize with an LLM client."""
        self.llm = llm

    async def analyze(
        self,
        research_output: ResearchResult,
        extraction_output: ExtractionResult | None = None,
        query: str = "",
    ) -> AnalysisResult:
        """Analyze research findings and optionally extracted data.

        Args:
            research_output: Output from the researcher agent.
            extraction_output: Optional output from the extractor agent.
            query: The original user query for context.

        Returns:
            AnalysisResult with themes, contradictions, and recommendations.
        """
        # Build input for the analyst
        input_parts = [f"Original Query: {query}"]
        input_parts.append(f"\n## Research Findings\n{research_output.answer}")

        if extraction_output and extraction_output.extracted_data:
            import json
            data_str = json.dumps(extraction_output.extracted_data, indent=2)
            input_parts.append(f"\n## Extracted Data\n{data_str}")

        # List source documents
        source_files = list({s.file for s in research_output.sources})
        input_parts.append(f"\n## Source Documents\n{', '.join(source_files)}")

        combined_input = "\n".join(input_parts)

        messages = [
            SystemMessage(content=ANALYST_PROMPT),
            HumanMessage(content=combined_input),
        ]

        response = await self.llm.ainvoke(messages)
        analysis_text = response.content if isinstance(response.content, str) else str(response.content)

        # Parse structured sections from the analysis
        key_themes = _extract_section_items(analysis_text, "Key Themes")
        contradictions = _extract_section_items(analysis_text, "Contradictions")
        recommendations = _extract_section_items(analysis_text, "Actionable Recommendations")

        logger.info("Analyst agent completed analysis")

        return AnalysisResult(
            analysis=analysis_text,
            key_themes=key_themes,
            contradictions=contradictions,
            recommendations=recommendations,
        )


def _extract_section_items(text: str, section_name: str) -> list[str]:
    """Extract bullet-point items from a named section in markdown text."""
    import re

    # Find the section header and capture content until next header or end
    pattern = rf"(?:\*\*{section_name}\*\*|#{1,3}\s*{section_name})\s*:?\s*\n(.*?)(?=\n(?:\*\*|#{1,3}\s)|\Z)"
    match = re.search(pattern, text, re.DOTALL | re.IGNORECASE)

    if not match:
        return []

    section_text = match.group(1)
    # Extract bullet points (lines starting with - or * or numbered)
    items = re.findall(r"^\s*[-*\d.]+\s+(.+)$", section_text, re.MULTILINE)
    return [item.strip() for item in items if item.strip()]
