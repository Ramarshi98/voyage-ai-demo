"""Small shared helpers used by both ingest scripts."""
import json
from pathlib import Path
from typing import Any, Dict, List

from pymongo import UpdateOne
from pymongo.collection import Collection


def load_json(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def upsert_many(collection: Collection, records: List[Dict[str, Any]], key_field: str) -> None:
    """Idempotent load: re-running ingest overwrites existing records keyed
    on `key_field` instead of duplicating them."""
    if not records:
        return
    ops = [
        UpdateOne({key_field: rec[key_field]}, {"$set": rec}, upsert=True)
        for rec in records
    ]
    collection.bulk_write(ops)
