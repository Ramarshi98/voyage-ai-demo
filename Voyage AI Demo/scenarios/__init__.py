"""One module per financial use case (doc_qa, fraud_search, ...), each
exposing a `search(query, cfg, top_k, ...)` function that returns a
scenarios.base.SearchResponse. base.py holds the shared retrieval pipeline
(embed -> $vectorSearch -> optional rerank) so a new scenario is usually
~30 lines: pick a collection, pick filter fields, call run_vector_search."""
