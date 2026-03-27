"""Report Writer Agent — generates structured markdown reports."""

import json
import logging

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.researcher import ResearchResult
from src.core.prompts import REPORT_WRITER_PROMPT
from src.models.schemas import AnalysisResult, ExtractionResult, ReportResult

logger = logging.getLogger(__name__)


class ReportWriterAgent:
    """Generates comprehensive markdown reports from all agent outputs."""

    def __init__(self, llm: ChatAnthropic) -> None:
        """Initialize with an LLM client."""
        self.llm = llm

    async def write_report(
        self,
        research: ResearchResult,
        analysis: AnalysisResult,
        extraction: ExtractionResult | None = None,
    ) -> ReportResult:
        """Generate a structured markdown report.

        Args:
            research: Output from the researcher agent.
            analysis: Output from the analyst agent.
            extraction: Optional output from the extractor agent.

        Returns:
            ReportResult with the full markdown report.
        """
        # Assemble all inputs
        input_parts = ["## Research Findings", research.answer]

        input_parts.append("\n## Analysis")
        input_parts.append(analysis.analysis)

        if analysis.key_themes:
            input_parts.append("\n### Key Themes")
            for theme in analysis.key_themes:
                input_parts.append(f"- {theme}")

        if analysis.contradictions:
            input_parts.append("\n### Contradictions")
            for c in analysis.contradictions:
                input_parts.append(f"- {c}")

        if analysis.recommendations:
            input_parts.append("\n### Recommendations")
            for r in analysis.recommendations:
                input_parts.append(f"- {r}")

        if extraction and extraction.extracted_data:
            input_parts.append("\n## Extracted Data")
            input_parts.append(json.dumps(extraction.extracted_data, indent=2))

        # Source list
        source_files = list({s.file for s in research.sources})
        input_parts.append("\n## Source Documents")
        for f in source_files:
            input_parts.append(f"- {f}")

        combined_input = "\n".join(input_parts)

        messages = [
            SystemMessage(content=REPORT_WRITER_PROMPT),
            HumanMessage(content=combined_input),
        ]

        response = await self.llm.ainvoke(messages)
        report_md = response.content if isinstance(response.content, str) else str(response.content)

        # Extract section headers from the generated report
        import re
        sections = re.findall(r"^#{1,3}\s+(.+)$", report_md, re.MULTILINE)

        logger.info("Report writer generated report with %d sections", len(sections))

        return ReportResult(
            report_markdown=report_md,
            sections=sections,
        )
