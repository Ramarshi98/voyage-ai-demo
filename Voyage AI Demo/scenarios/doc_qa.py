"""
Document Q&A scenario: retrieval over synthetic 10-K / earnings-call /
research-note chunks (data/doc_qa/documents.json). Returns ranked, cited
chunks rather than a generated answer — the point of this demo is retrieval
quality, and staying retrieval-only avoids depending on an LLM API key.
Add a generation step on top of this if you want a synthesized answer.
"""
from typing import Any, Dict, Optional

from config import DOC_QA_COLLECTION, EmbeddingConfig, collection_name
from db.atlas_client import get_collection
from scenarios.base import SearchResponse, run_vector_search


def search(
    query: str,
    cfg: EmbeddingConfig,
    top_k: int = 5,
    doc_type: Optional[str] = None,
    ticker: Optional[str] = None,
) -> SearchResponse:
    collection = get_collection(collection_name(DOC_QA_COLLECTION, cfg))

    extra_filter: Dict[str, Any] = {}
    if doc_type:
        extra_filter["doc_type"] = {"$eq": doc_type}
    if ticker:
        extra_filter["ticker"] = {"$eq": ticker}

    return run_vector_search(
        query=query,
        cfg=cfg,
        collection=collection,
        id_field="chunk_id",
        text_field="text",
        title_field="title",
        top_k=top_k,
        extra_filter=extra_filter or None,
    )
