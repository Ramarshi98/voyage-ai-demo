"""
Embeds data/doc_qa/documents.json under every config in
config.COMPARISON_CONFIGS and loads the result into MongoDB Atlas — one
collection per config (see config.collection_name). Re-run any time you add
documents to documents.json or change a model in config.py; upserts are
keyed on chunk_id so this is safe to run repeatedly.

Usage:
    python -m ingest.ingest_doc_qa
"""
from pathlib import Path

from config import COMPARISON_CONFIGS, DOC_QA_COLLECTION, collection_name
from db.atlas_client import ensure_vector_index, get_collection
from ingest._common import load_json, upsert_many
from providers.factory import build_provider

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "doc_qa" / "documents.json"


def main() -> None:
    data = load_json(DATA_PATH)
    documents = data["documents"]

    # Flat chunk metadata, built in the same order chunks are grouped below —
    # that's what lets us zip flat embedding vectors back onto records,
    # whether or not the provider used cross-chunk document context.
    flat_chunks = []
    chunks_by_document = []
    for doc in documents:
        doc_chunk_texts = []
        for chunk in doc["chunks"]:
            flat_chunks.append(
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": doc["doc_id"],
                    "company": doc["company"],
                    "ticker": doc["ticker"],
                    "doc_type": doc["doc_type"],
                    "period": doc["period"],
                    "title": doc["title"],
                    "section": chunk["section"],
                    "text": chunk["text"],
                }
            )
            doc_chunk_texts.append(chunk["text"])
        chunks_by_document.append(doc_chunk_texts)

    for cfg in COMPARISON_CONFIGS:
        print(f"\n=== Embedding doc_qa chunks with: {cfg.name} ===")
        provider = build_provider(cfg)

        if cfg.contextualized:
            # Embeds each document's chunks together so the model can fold
            # whole-document context (company, period, doc type) into every
            # chunk's vector — see data/doc_qa/documents.json's _comment.
            vectors = provider.embed_documents_contextualized(chunks_by_document)
        else:
            vectors = provider.embed_documents([c["text"] for c in flat_chunks])

        if len(vectors) != len(flat_chunks):
            raise RuntimeError(
                f"Embedded {len(vectors)} vectors but have {len(flat_chunks)} "
                f"chunks for config '{cfg.slug}' — check chunk grouping logic."
            )

        records = [
            {**chunk, "embedding": vector} for chunk, vector in zip(flat_chunks, vectors)
        ]

        coll_name = collection_name(DOC_QA_COLLECTION, cfg)
        collection = get_collection(coll_name)
        upsert_many(collection, records, key_field="chunk_id")
        ensure_vector_index(
            collection,
            num_dimensions=len(vectors[0]),
            filter_fields=["doc_type", "ticker"],
        )
        print(
            f"Loaded {len(records)} chunks into '{coll_name}' "
            f"({len(vectors[0])}-dim vectors)."
        )

    print(
        "\nDone. Run `python -m eval.scorecard doc_qa` to check retrieval "
        "quality, or start the API + UI to query interactively."
    )


if __name__ == "__main__":
    main()
