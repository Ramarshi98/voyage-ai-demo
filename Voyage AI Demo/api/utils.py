"""Small shared helpers used by api/routers/*.py — config lookup and the
scenarios.base.SearchResponse -> api.schemas.SearchResponseOut conversion."""
from fastapi import HTTPException

from api.schemas import SearchResponseOut, SearchResultOut
from config import COMPARISON_CONFIGS, EmbeddingConfig
from scenarios.base import SearchResponse

_CONFIGS_BY_SLUG = {cfg.slug: cfg for cfg in COMPARISON_CONFIGS}


def config_by_slug(slug: str) -> EmbeddingConfig:
    cfg = _CONFIGS_BY_SLUG.get(slug)
    if cfg is None:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown config '{slug}'. Choose one of: {list(_CONFIGS_BY_SLUG)}",
        )
    return cfg


def to_search_response_out(resp: SearchResponse) -> SearchResponseOut:
    return SearchResponseOut(
        config_slug=resp.config_slug,
        config_name=resp.config_name,
        embed_latency_ms=round(resp.embed_latency_ms, 1),
        search_latency_ms=round(resp.search_latency_ms, 1),
        rerank_latency_ms=round(resp.rerank_latency_ms, 1),
        total_latency_ms=round(resp.total_latency_ms, 1),
        results=[SearchResultOut(**vars(r)) for r in resp.results],
    )
