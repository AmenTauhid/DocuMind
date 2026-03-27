"""Evaluation suite — measures retrieval quality and answer correctness."""

import json
import logging
import re
from pathlib import Path

from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.researcher import ResearcherAgent
from src.core.prompts import EVAL_JUDGE_PROMPT
from src.core.vector_store import VectorStoreManager
from src.models.schemas import (
    EvaluationCase,
    EvaluationResponse,
    EvaluationResult,
)

logger = logging.getLogger(__name__)


class EvaluationSuite:
    """Runs evaluation cases through the RAG pipeline and scores results."""

    def __init__(
        self,
        llm: ChatAnthropic,
        vector_store: VectorStoreManager,
        researcher: ResearcherAgent,
    ) -> None:
        """Initialize with LLM, vector store, and researcher agent."""
        self.llm = llm
        self.vector_store = vector_store
        self.researcher = researcher

    async def run(self, cases: list[EvaluationCase]) -> EvaluationResponse:
        """Run all evaluation cases and return aggregate + per-question metrics.

        Args:
            cases: List of test cases with questions, expected answers, and expected sources.

        Returns:
            EvaluationResponse with aggregate and per-question results.
        """
        results: list[EvaluationResult] = []

        for case in cases:
            result = await self._evaluate_single(case)
            results.append(result)

        # Aggregate metrics
        if results:
            avg_precision = sum(r.retrieval_precision for r in results) / len(results)
            avg_recall = sum(r.retrieval_recall for r in results) / len(results)
            avg_f1 = (
                2 * avg_precision * avg_recall / (avg_precision + avg_recall)
                if (avg_precision + avg_recall) > 0
                else 0.0
            )
            avg_score = sum(r.answer_score for r in results) / len(results)
        else:
            avg_precision = avg_recall = avg_f1 = avg_score = 0.0

        return EvaluationResponse(
            aggregate_precision=round(avg_precision, 4),
            aggregate_recall=round(avg_recall, 4),
            aggregate_f1=round(avg_f1, 4),
            average_answer_score=round(avg_score, 2),
            per_question=results,
        )

    async def _evaluate_single(self, case: EvaluationCase) -> EvaluationResult:
        """Evaluate a single test case."""
        # Run the RAG pipeline
        research = await self.researcher.research(case.question)

        # Get actual sources (by filename, for robust matching)
        actual_sources = [
            Path(s.file).stem for s in research.sources
        ]
        expected_stems = [Path(s).stem for s in case.expected_sources]

        # Compute retrieval metrics
        precision = self._compute_precision(actual_sources, expected_stems)
        recall = self._compute_recall(actual_sources, expected_stems)

        # LLM-as-judge scoring
        score, rationale = await self._llm_judge_score(
            question=case.question,
            expected=case.expected_answer,
            actual=research.answer,
        )

        return EvaluationResult(
            question=case.question,
            retrieval_precision=round(precision, 4),
            retrieval_recall=round(recall, 4),
            answer_score=score,
            judge_rationale=rationale,
            actual_sources=[s.file for s in research.sources],
        )

    @staticmethod
    def _compute_precision(retrieved: list[str], expected: list[str]) -> float:
        """What fraction of retrieved sources were expected."""
        if not retrieved:
            return 0.0
        relevant = set(retrieved) & set(expected)
        return len(relevant) / len(retrieved)

    @staticmethod
    def _compute_recall(retrieved: list[str], expected: list[str]) -> float:
        """What fraction of expected sources were retrieved."""
        if not expected:
            return 1.0  # If no sources expected, recall is perfect
        relevant = set(retrieved) & set(expected)
        return len(relevant) / len(expected)

    async def _llm_judge_score(
        self, question: str, expected: str, actual: str
    ) -> tuple[int, str]:
        """Use Claude to score answer correctness on a 1-5 scale.

        Returns:
            Tuple of (score, rationale).
        """
        messages = [
            SystemMessage(content=EVAL_JUDGE_PROMPT),
            HumanMessage(
                content=(
                    f"Question: {question}\n\n"
                    f"Expected Answer: {expected}\n\n"
                    f"Actual Answer: {actual}"
                )
            ),
        ]

        response = await self.llm.ainvoke(messages)
        raw = response.content if isinstance(response.content, str) else str(response.content)

        # Parse JSON response
        cleaned = re.sub(r"^```(?:json)?\s*\n?", "", raw.strip())
        cleaned = re.sub(r"\n?```\s*$", "", cleaned.strip())

        try:
            result = json.loads(cleaned)
            score = int(result.get("score", 3))
            score = max(1, min(5, score))  # Clamp to 1-5
            rationale = result.get("rationale", "No rationale provided.")
        except (json.JSONDecodeError, ValueError):
            logger.warning("Judge returned invalid JSON: %s", raw[:200])
            score = 3
            rationale = f"Could not parse judge response: {raw[:200]}"

        return score, rationale
