"""Evaluation endpoint: run the evaluation suite against test cases."""

import logging

from fastapi import APIRouter, Request

from src.models.schemas import EvaluationRequest, EvaluationResponse

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/run", response_model=EvaluationResponse)
async def run_evaluation(body: EvaluationRequest, request: Request) -> EvaluationResponse:
    """Run the evaluation suite against provided question-answer pairs."""
    eval_suite = request.app.state.eval_suite
    return await eval_suite.run(body.cases)
