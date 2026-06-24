"""
MongoDB Atlas connection + Vector Search helpers.

Everything here is plain pymongo — there's no MongoDB-specific magic beyond
the $vectorSearch aggregation stage and the Atlas Search index management
calls. If you've used pymongo before, this file should look familiar.
"""
import time
from typing import Any, Dict, List, Optional

from pymongo import MongoClient
from pymongo.collection import Collection
from pymongo.operations import SearchIndexModel

from config import MONGODB_DB_NAME, MONGODB_URI, VECTOR_INDEX_NAME, VECTOR_SIMILARITY

_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    global _client
    if _client is None:
        if not MONGODB_URI:
            raise RuntimeError(
                "MONGODB_URI is not set. Copy .env.example to .env and fill "
                "in your Atlas connection string (free M0 cluster: "
                "https://cloud.mongodb.com)."
            )
        _client = MongoClient(MONGODB_URI)
    return _client


def get_db():
    return get_client()[MONGODB_DB_NAME]


def get_collection(name: str) -> Collection:
    return get_db()[name]


def ensure_vector_index(
    collection: Collection,
    num_dimensions: int,
    embedding_field: str = "embedding",
    filter_fields: Optional[List[str]] = None,
    index_name: str = VECTOR_INDEX_NAME,
    wait: bool = True,
    timeout_seconds: int = 120,
) -> None:
    """
    Create an Atlas Vector Search index on `collection` if one with this
    name doesn't already exist, then (optionally) block until Atlas reports
    it as queryable. Safe to call every time you run ingest — it's a no-op
    if the index is already there.
    """
    existing = {idx["name"] for idx in collection.list_search_indexes()}
    if index_name in existing:
        return

    fields: List[Dict[str, Any]] = [
        {
            "type": "vector",
            "path": embedding_field,
            "numDimensions": num_dimensions,
            "similarity": VECTOR_SIMILARITY,
        }
    ]
    for field in filter_fields or []:
        fields.append({"type": "filter", "path": field})

    model = SearchIndexModel(
        definition={"fields": fields},
        name=index_name,
        type="vectorSearch",
    )
    collection.create_search_index(model=model)

    if not wait:
        return

    deadline = time.time() + timeout_seconds
    while time.time() < deadline:
        indexes = list(collection.list_search_indexes(index_name))
        if indexes and indexes[0].get("queryable"):
            return
        time.sleep(2)
    raise TimeoutError(
        f"Vector index '{index_name}' on '{collection.name}' did not become "
        f"queryable within {timeout_seconds}s. It may still be building — "
        f"check the Atlas UI (Atlas Search tab) before re-running."
    )


def vector_search(
    collection: Collection,
    query_vector: List[float],
    top_k: int,
    num_candidates: int,
    embedding_field: str = "embedding",
    index_name: str = VECTOR_INDEX_NAME,
    extra_filter: Optional[Dict[str, Any]] = None,
    projection: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """
    Run a $vectorSearch query and return matching documents with a
    `score` field (Atlas's vectorSearchScore) attached.
    """
    vector_search_stage: Dict[str, Any] = {
        "index": index_name,
        "path": embedding_field,
        "queryVector": query_vector,
        "numCandidates": num_candidates,
        "limit": top_k,
    }
    if extra_filter:
        vector_search_stage["filter"] = extra_filter

    project_stage = dict(projection or {})
    project_stage.setdefault("score", {"$meta": "vectorSearchScore"})
    project_stage.setdefault(embedding_field, 0)

    pipeline = [
        {"$vectorSearch": vector_search_stage},
        {"$project": project_stage},
    ]
    return list(collection.aggregate(pipeline))


def ping() -> bool:
    """Quick connectivity check used by the API's /health endpoint."""
    get_client().admin.command("ping")
    return True
