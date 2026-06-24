"""
Common interface every embedding/rerank backend implements.

Add a new vendor (OpenAI, Cohere, a local model, ...) by subclassing
EmbeddingProvider and filling in the methods below — nothing in scenarios/,
api/, or app.py needs to know which provider it's talking to. See
providers/openai_provider.py for a ready-to-finish stub, and
providers/factory.py for where a new provider gets registered.
"""
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Optional, Sequence


@dataclass
class RerankResult:
    index: int      # index into the original `documents` list passed to rerank()
    score: float    # higher = more relevant


class EmbeddingProvider(ABC):
    name: str  # human-readable label, shown in the UI and API responses

    @abstractmethod
    def embed_query(self, text: str) -> List[float]:
        """Embed a single search query."""
        raise NotImplementedError

    @abstractmethod
    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        """Embed a batch of standalone chunks, with no cross-chunk context."""
        raise NotImplementedError

    def embed_documents_contextualized(
        self, chunks_by_document: Sequence[Sequence[str]]
    ) -> List[List[float]]:
        """
        Embed chunks grouped by parent document, so a model that supports it
        can fold whole-document context into each chunk's vector (this is
        what voyage-context-4 is for — see providers/voyage_provider.py).

        Providers without contextualized support can leave this unoverridden:
        the default just flattens and calls embed_documents().
        """
        flat = [chunk for doc in chunks_by_document for chunk in doc]
        return self.embed_documents(flat)

    def rerank(
        self, query: str, documents: Sequence[str], top_k: Optional[int] = None
    ) -> List[RerankResult]:
        """
        Re-score `documents` against `query`. Providers without a reranker
        can leave this as the no-op passthrough below (original order
        preserved, every item scored 1.0).
        """
        results = [RerankResult(index=i, score=1.0) for i in range(len(documents))]
        return results[:top_k] if top_k is not None else results
