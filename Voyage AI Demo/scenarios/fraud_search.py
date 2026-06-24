"""
Fraud/AML case-similarity scenario: retrieval over synthetic case
narratives (data/fraud_aml/cases.json). An analyst pastes a description of
a new suspicious-activity pattern; this returns the most similar historical
cases, surfacing matching typology even when the wording doesn't overlap —
the thing keyword search structurally can't do.
"""
from typing import Any, Dict, Optional

from config import FRAUD_AML_COLLECTION, EmbeddingConfig, collection_name
from db.atlas_client import get_collection
from scenarios.base import SearchResponse, run_vector_search


def search(
    query: str,
    cfg: EmbeddingConfig,
    top_k: int = 5,
    typology: Optional[str] = None,
) -> SearchResponse:
    collection = get_collection(collection_name(FRAUD_AML_COLLECTION, cfg))

    extra_filter: Dict[str, Any] = {}
    if typology:
        extra_filter["typology"] = {"$eq": typology}

    return run_vector_search(
        query=query,
        cfg=cfg,
        collection=collection,
        id_field="case_id",
        text_field="text",
        title_field="title",
        top_k=top_k,
        extra_filter=extra_filter or None,
    )
