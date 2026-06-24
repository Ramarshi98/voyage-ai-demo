"""
Scorecard endpoint: runs eval/scorecard.py's labeled-query evaluation live
and returns hit-rate / MRR / latency per model configuration. This is the
quantified "why Voyage" number for director-level audiences — computed
against the data in data/ on every call, not cached or hand-picked.
"""
from fastapi import APIRouter, HTTPException

from api.schemas import ScorecardResponseOut
from eval.scorecard import SCENARIOS, run_scorecard

router = APIRouter(prefix="/v1/comparison", tags=["Model Comparison"])


@router.get(
    "/scorecard/{scenario}",
    response_model=ScorecardResponseOut,
    summary="Run the labeled-query scorecard for a scenario, live",
)
def scorecard(scenario: str, top_k: int = 5) -> ScorecardResponseOut:
    if scenario not in SCENARIOS:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown scenario '{scenario}'. Choose one of: {list(SCENARIOS)}",
        )
    report = run_scorecard(scenario, top_k=top_k)
    return ScorecardResponseOut(**report)
