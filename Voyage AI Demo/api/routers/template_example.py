"""
TEMPLATE — copy this file when you add a new financial use case as an API
endpoint. This router intentionally has ZERO external dependencies (no
Voyage API key, no MongoDB Atlas) so you can open /docs right now, click
"Try it out" on POST /v1/template/search, and see a working endpoint with
no setup. It fakes "semantic search" with substring overlap scoring over a
5-item in-memory list — obviously not real retrieval, just a stand-in so
this specific endpoint runs standalone.

To turn this into a REAL scenario, backed by Voyage AI + MongoDB Atlas like
Document Q&A and Fraud/AML Search (see scenarios/doc_qa.py and
scenarios/fraud_search.py — both are ~30 lines because all the real work
lives in scenarios/base.run_vector_search):

  1. Put your records in data/<your_scenario>/documents.json (or copy the
     shape of data/fraud_aml/cases.json if you don't need chunk grouping).
  2. Write ingest/ingest_<your_scenario>.py — copy ingest/ingest_fraud_aml.py,
     it's the simplest of the two existing ones.
  3. Write scenarios/<your_scenario>.py with a search() function that calls
     scenarios.base.run_vector_search() against your new collection — this
     replaces _fake_semantic_score() below entirely.
  4. Replace the body of search() in this file with a call to your new
     scenarios.<your_scenario>.search(), rename this file, and give it its
     own tag in api/main.py.
  5. Register the router in api/main.py the same way doc_qa/fraud_aml are.
  6. Optional: add a tab to app.py if you want it in the Streamlit UI too.

Steps 1-3 are exactly what doc_qa and fraud_aml already do — this template
exists so the pattern is obvious without reverse-engineering it from two
fuller examples. See README.md > "Adding a new financial use case" for the
same steps with more detail.
"""
from typing import List

from fastapi import APIRouter
from pydantic import BaseModel, Field

router = APIRouter(
    prefix="/v1/template", tags=["Template — copy this for a new use case"]
)

# Stand-in for "records in MongoDB Atlas". In a real scenario this data
# lives in data/<scenario>/documents.json and gets embedded once by
# ingest/ingest_<scenario>.py (steps 1-2 above) rather than recomputed on
# every request.
_TOY_ITEMS = [
    {
        "id": "tmpl-1",
        "title": "Sample item 1",
        "text": "Wire transfer limits require dual approval above $25,000.",
    },
    {
        "id": "tmpl-2",
        "title": "Sample item 2",
        "text": "KYC refresh is due annually for high-risk commercial accounts.",
    },
    {
        "id": "tmpl-3",
        "title": "Sample item 3",
        "text": "Sanctions screening runs against OFAC and EU consolidated lists.",
    },
    {
        "id": "tmpl-4",
        "title": "Sample item 4",
        "text": "Suspicious activity reports must be filed within 30 days of detection.",
    },
    {
        "id": "tmpl-5",
        "title": "Sample item 5",
        "text": "Cross-border payments above $10,000 trigger enhanced due diligence.",
    },
]


def _fake_semantic_score(query: str, text: str) -> float:
    """Stand-in for provider.embed_query() + a vector similarity score (see
    providers/voyage_provider.py and db/atlas_client.vector_search()). Real
    scenarios never do this — they always go through
    scenarios.base.run_vector_search(), which is the one place embedding +
    search + rerank are wired together."""
    query_words = set(query.lower().split())
    text_words = set(text.lower().split())
    if not query_words or not text_words:
        return 0.0
    return len(query_words & text_words) / len(query_words)


class TemplateSearchRequest(BaseModel):
    query: str = Field(
        ..., description="Try: 'wire transfer approval' or 'sanctions screening'."
    )
    top_k: int = Field(3, ge=1, le=5)


class TemplateSearchResult(BaseModel):
    id: str
    title: str
    text: str
    score: float


class TemplateSearchResponse(BaseModel):
    query: str
    note: str
    results: List[TemplateSearchResult]


@router.post(
    "/search",
    response_model=TemplateSearchResponse,
    summary="Runnable example of the search-endpoint pattern (no API key required)",
)
def search(req: TemplateSearchRequest) -> TemplateSearchResponse:
    scored = sorted(
        (
            TemplateSearchResult(
                id=item["id"],
                title=item["title"],
                text=item["text"],
                score=round(_fake_semantic_score(req.query, item["text"]), 3),
            )
            for item in _TOY_ITEMS
        ),
        key=lambda r: r.score,
        reverse=True,
    )
    return TemplateSearchResponse(
        query=req.query,
        note=(
            "This endpoint uses toy keyword overlap, not real embeddings, so it "
            "runs with zero setup. See the module docstring in "
            "api/routers/template_example.py for the 6 steps to make this a real "
            "Voyage AI + MongoDB Atlas-backed scenario."
        ),
        results=scored[: req.top_k],
    )
