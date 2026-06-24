"""
Shared retrieval pipeline used by every scenario: embed the query with a
given EmbeddingConfig's provider, run a MongoDB Atlas $vectorSearch, and
(if the config has a reranker) rerank a larger candidate pool down to
top_k. scenarios/doc_qa.py and scenarios/fraud_search.py are both thin
wrappers around run_vector_search() — that's the pattern to copy when you
add a new scenario.
"""
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from pymongo.collection import Collection

from config import DEFAULT_NUM_CANDIDATES, DEFAULT_TOP_K, EmbeddingConfig
from db.atlas_client import vector_search
from providers.factory import build_provider


@dataclass
class SearchResult:
    id: str
    score: float
    rerank_score: Optional[float]
    title: str
    snippet: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class SearchResponse:
    config_slug: str
    config_name: str
    embed_latency_ms: float
    search_latency_ms: float
    rerank_latency_ms: float
    results: List[SearchResult]

    @property
    def total_latency_ms(self) -> float:
        return self.embed_latency_ms + self.search_latency_ms + self.rerank_latency_ms


def run_vector_search(
    query: str,
    cfg: EmbeddingConfig,
    collection: Collection,
    id_field: str,
    text_field: str = "text",
    title_field: str = "title",
    top_k: int = DEFAULT_TOP_K,
    num_candidates: int = DEFAULT_NUM_CANDIDATES,
    extra_filter: Optional[Dict[str, Any]] = None,
    rerank_pool_multiplier: int = 4,
) -> SearchResponse:
    provider = build_provider(cfg)

    t0 = time.perf_counter()
    query_vector = provider.embed_query(query)
    embed_ms = (time.perf_counter() - t0) * 1000

    # When this config has a reranker, fetch a wider candidate pool from
    # vector search so the reranker has something meaningful to re-sort.
    fetch_k = top_k * rerank_pool_multiplier if cfg.rerank_model else top_k
    t0 = time.perf_counter()
    docs = vector_search(
        collection,
        query_vector,
        top_k=fetch_k,
        num_candidates=max(num_candidates, fetch_k * 10),
        extra_filter=extra_filter,
    )
    search_ms = (time.perf_counter() - t0) * 1000

    rerank_ms = 0.0
    if cfg.rerank_model and docs:
        t0 = time.perf_counter()
        rerank_results = provider.rerank(
            query, [d.get(text_field, "") for d in docs], top_k=top_k
        )
        rerank_ms = (time.perf_counter() - t0) * 1000
        ordered = [(docs[r.index], r.score) for r in rerank_results]
    else:
        ordered = [(d, d.get("score")) for d in docs[:top_k]]

    skip_fields = {"_id", id_field, text_field, title_field, "score"}
    results = [
        SearchResult(
            id=str(d.get(id_field)),
            score=float(d.get("score") or 0.0),
            rerank_score=float(rscore) if rscore is not None else None,
            title=str(d.get(title_field, "")),
            snippet=str(d.get(text_field, "")),
            metadata={k: v for k, v in d.items() if k not in skip_fields},
        )
        for d, rscore in ordered
    ]

    return SearchResponse(
        config_slug=cfg.slug,
        config_name=cfg.name,
        embed_latency_ms=embed_ms,
        search_latency_ms=search_ms,
        rerank_latency_ms=rerank_ms,
        results=results,
    )
