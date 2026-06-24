"""
Pydantic request/response models shared across api/routers/*.py. These are
what Swagger UI (/docs) renders as the request/response schema for every
endpoint — keep field descriptions accurate, since they double as the
live API documentation.
"""
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(..., description="Natural-language search query.", min_length=1)
    top_k: int = Field(5, description="Number of results to return.", ge=1, le=20)
    config: str = Field(
        "voyage_tuned",
        description="Which model configuration to search with — see GET /v1/configs for valid slugs.",
    )


class DocQASearchRequest(SearchRequest):
    doc_type: Optional[str] = Field(
        None, description="Optional filter, e.g. '10-Q Excerpt', 'Earnings Call Transcript Excerpt', 'Equity Research Note'."
    )
    ticker: Optional[str] = Field(None, description="Optional filter, e.g. 'HBC'.")


class FraudSearchRequest(SearchRequest):
    typology: Optional[str] = Field(
        None, description="Optional filter, e.g. 'structuring', 'account_takeover'."
    )


class SearchResultOut(BaseModel):
    id: str
    score: float = Field(..., description="Raw MongoDB Atlas $vectorSearch relevance score.")
    rerank_score: Optional[float] = Field(
        None, description="Voyage reranker relevance score — present only for configs with a rerank_model."
    )
    title: str
    snippet: str
    metadata: Dict[str, Any] = {}


class SearchResponseOut(BaseModel):
    config_slug: str
    config_name: str
    embed_latency_ms: float
    search_latency_ms: float
    rerank_latency_ms: float
    total_latency_ms: float
    results: List[SearchResultOut]


class CompareResponseOut(BaseModel):
    query: str
    scenario: str
    by_config: List[SearchResponseOut]


class ScorecardResponseOut(BaseModel):
    scenario: str
    top_k: int
    configs: List[Dict[str, Any]]


class HealthOut(BaseModel):
    status: str
    mongodb_connected: bool
    voyage_api_key_configured: bool
