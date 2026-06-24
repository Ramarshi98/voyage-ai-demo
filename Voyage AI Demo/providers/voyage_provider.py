"""
Wraps the Voyage AI SDK behind the common EmbeddingProvider interface.

Construct one instance per config.EmbeddingConfig — e.g. a "baseline"
instance pointed at voyage-4 with no rerank, and a "tuned" instance pointed
at voyage-4-large + voyage-context-4 + rerank-2.5. Scenarios and
eval/scorecard.py run the same query through both and compare results.

NOTE on contextualized_embed(): this calls Voyage's contextualized-chunk-
embeddings endpoint with chunks you've already split yourself (no chunk_fn
is passed, so each string you provide is treated as one chunk — see
https://docs.voyageai.com/docs/contextualized-chunk-embeddings). If Voyage
changes that default behavior, this is the one place to adjust it.
"""
import time
from typing import Callable, List, Optional, Sequence, Tuple

import voyageai

from config import VOYAGE_API_KEY
from providers.base import EmbeddingProvider, RerankResult


class VoyageProvider(EmbeddingProvider):
    def __init__(
        self,
        name: str,
        embed_model: str,
        contextualized: bool = False,
        rerank_model: Optional[str] = None,
        contextual_embed_model: str = "voyage-context-4",
        output_dimension: Optional[int] = None,
        api_key: Optional[str] = None,
    ):
        self.name = name
        self.embed_model = embed_model
        self.contextualized = contextualized
        self.rerank_model = rerank_model
        # Used INSTEAD OF embed_model whenever contextualized=True (see
        # embed_query/embed_documents below) — Voyage's contextualized_embed()
        # endpoint only accepts voyage-context-3/voyage-context-4 as a model
        # id, regardless of what embed_model is set to.
        self.contextual_embed_model = contextual_embed_model
        self.output_dimension = output_dimension
        self._client = voyageai.Client(api_key=api_key or VOYAGE_API_KEY)

    # -- embeddings -----------------------------------------------------

    def embed_query(self, text: str) -> List[float]:
        if self.contextualized:
            result = self._client.contextualized_embed(
                model=self.contextual_embed_model,
                inputs=[[text]],
                input_type="query",
            )
            return result.embeddings[0][0]
        result = self._client.embed(
            [text],
            model=self.embed_model,
            input_type="query",
            output_dimension=self.output_dimension,
        )
        return result.embeddings[0]

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed standalone chunks with no grouping/context information.
        Prefer embed_documents_contextualized() when you know which chunks
        belong to the same parent document."""
        if self.contextualized:
            result = self._client.contextualized_embed(
                model=self.contextual_embed_model,
                inputs=[[t] for t in texts],
                input_type="document",
            )
            return [doc_chunks[0] for doc_chunks in result.embeddings]
        result = self._client.embed(
            list(texts),
            model=self.embed_model,
            input_type="document",
            output_dimension=self.output_dimension,
        )
        return result.embeddings

    def embed_documents_contextualized(
        self, chunks_by_document: Sequence[Sequence[str]]
    ) -> List[List[float]]:
        if not self.contextualized:
            flat = [c for doc in chunks_by_document for c in doc]
            return self.embed_documents(flat)
        result = self._client.contextualized_embed(
            model=self.contextual_embed_model,
            inputs=[list(doc) for doc in chunks_by_document],
            input_type="document",
        )
        flat: List[List[float]] = []
        for doc_chunk_embeddings in result.embeddings:
            flat.extend(doc_chunk_embeddings)
        return flat

    # -- reranking --------------------------------------------------------

    def rerank(
        self, query: str, documents: Sequence[str], top_k: Optional[int] = None
    ) -> List[RerankResult]:
        if not self.rerank_model or not documents:
            results = [RerankResult(index=i, score=1.0) for i in range(len(documents))]
            return results[:top_k] if top_k is not None else results
        result = self._client.rerank(
            query=query,
            documents=list(documents),
            model=self.rerank_model,
            top_k=top_k,
        )
        return [
            RerankResult(index=r.index, score=r.relevance_score) for r in result.results
        ]


def timed(fn: Callable, *args, **kwargs) -> Tuple[object, float]:
    """Run fn and return (result, elapsed_ms) — used by scenarios/eval code
    so the UI and API can surface live latency, not just accuracy."""
    start = time.perf_counter()
    out = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - start) * 1000
    return out, elapsed_ms
