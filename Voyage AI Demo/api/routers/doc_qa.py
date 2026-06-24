"""
Document Q&A endpoints. POST /search runs one model configuration (pick
via `config` in the request body — see GET /v1/configs for valid slugs).
POST /compare runs every configured model side by side, which is what the
Model Comparison panel in the UI calls.

This router + scenarios/doc_qa.py is a worked example of the pattern to
copy when you add a new use case — see api/routers/template_example.py for
an annotated, runnable starting point.
"""
from fastapi import APIRouter

from api.schemas import CompareResponseOut, DocQASearchRequest, SearchResponseOut
from api.utils import config_by_slug, to_search_response_out
from config import COMPARISON_CONFIGS
from scenarios import doc_qa

router = APIRouter(prefix="/v1/doc-qa", tags=["Document Q&A"])


@router.post(
    "/search",
    response_model=SearchResponseOut,
    summary="Search financial documents with one model configuration",
)
def search(req: DocQASearchRequest) -> SearchResponseOut:
    cfg = config_by_slug(req.config)
    response = doc_qa.search(
        req.query, cfg, top_k=req.top_k, doc_type=req.doc_type, ticker=req.ticker
    )
    return to_search_response_out(response)


@router.post(
    "/compare",
    response_model=CompareResponseOut,
    summary="Run the same query through every configured model side by side",
)
def compare(req: DocQASearchRequest) -> CompareResponseOut:
    by_config = [
        to_search_response_out(
            doc_qa.search(
                req.query, cfg, top_k=req.top_k, doc_type=req.doc_type, ticker=req.ticker
            )
        )
        for cfg in COMPARISON_CONFIGS
    ]
    return CompareResponseOut(query=req.query, scenario="doc_qa", by_config=by_config)
