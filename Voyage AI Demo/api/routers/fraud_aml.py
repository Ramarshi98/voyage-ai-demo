"""
Fraud/AML case-similarity endpoints. Same shape as api/routers/doc_qa.py —
POST /search for one model configuration, POST /compare for all of them
side by side.
"""
from fastapi import APIRouter

from api.schemas import CompareResponseOut, FraudSearchRequest, SearchResponseOut
from api.utils import config_by_slug, to_search_response_out
from config import COMPARISON_CONFIGS
from scenarios import fraud_search

router = APIRouter(prefix="/v1/fraud-aml", tags=["Fraud / AML Case Search"])


@router.post(
    "/search",
    response_model=SearchResponseOut,
    summary="Find similar past fraud/AML cases with one model configuration",
)
def search(req: FraudSearchRequest) -> SearchResponseOut:
    cfg = config_by_slug(req.config)
    response = fraud_search.search(req.query, cfg, top_k=req.top_k, typology=req.typology)
    return to_search_response_out(response)


@router.post(
    "/compare",
    response_model=CompareResponseOut,
    summary="Run the same case narrative through every configured model side by side",
)
def compare(req: FraudSearchRequest) -> CompareResponseOut:
    by_config = [
        to_search_response_out(
            fraud_search.search(req.query, cfg, top_k=req.top_k, typology=req.typology)
        )
        for cfg in COMPARISON_CONFIGS
    ]
    return CompareResponseOut(query=req.query, scenario="fraud_aml", by_config=by_config)
