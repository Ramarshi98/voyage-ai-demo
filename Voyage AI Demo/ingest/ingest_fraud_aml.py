"""
Embeds data/fraud_aml/cases.json under every config in
config.COMPARISON_CONFIGS and loads the result into MongoDB Atlas — one
collection per config (see config.collection_name). Upserts are keyed on
case_id so this is safe to re-run after editing cases.json.

Usage:
    python -m ingest.ingest_fraud_aml
"""
from pathlib import Path

from config import COMPARISON_CONFIGS, FRAUD_AML_COLLECTION, collection_name
from db.atlas_client import ensure_vector_index, get_collection
from ingest._common import load_json, upsert_many
from providers.factory import build_provider

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "fraud_aml" / "cases.json"


def main() -> None:
    data = load_json(DATA_PATH)
    cases = data["cases"]

    for cfg in COMPARISON_CONFIGS:
        print(f"\n=== Embedding fraud/AML cases with: {cfg.name} ===")
        provider = build_provider(cfg)
        # Each case narrative is a single self-contained chunk, so the
        # contextualized/non-contextualized branch is handled internally by
        # the provider (see VoyageProvider.embed_documents).
        vectors = provider.embed_documents([c["text"] for c in cases])

        if len(vectors) != len(cases):
            raise RuntimeError(
                f"Embedded {len(vectors)} vectors but have {len(cases)} cases "
                f"for config '{cfg.slug}'."
            )

        records = [
            {
                "case_id": case["case_id"],
                "typology": case["typology"],
                "title": case["title"],
                "text": case["text"],
                "embedding": vector,
            }
            for case, vector in zip(cases, vectors)
        ]

        coll_name = collection_name(FRAUD_AML_COLLECTION, cfg)
        collection = get_collection(coll_name)
        upsert_many(collection, records, key_field="case_id")
        ensure_vector_index(
            collection,
            num_dimensions=len(vectors[0]),
            filter_fields=["typology"],
        )
        print(
            f"Loaded {len(records)} cases into '{coll_name}' "
            f"({len(vectors[0])}-dim vectors)."
        )

    print(
        "\nDone. Run `python -m eval.scorecard fraud_aml` to check retrieval "
        "quality, or start the API + UI to query interactively."
    )


if __name__ == "__main__":
    main()
