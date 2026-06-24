"""
Stub provider — finish this to add OpenAI (or any other vendor) as a third
column in the Model Comparison panel, e.g. to show Voyage vs. OpenAI
head-to-head rather than just Voyage-generic vs. Voyage-tuned.

Steps to finish wiring this up:
  1. `pip install openai` and add OPENAI_API_KEY to .env
  2. Implement embed_query() / embed_documents() below using
     openai.OpenAI().embeddings.create(...)
  3. Add a new EmbeddingConfig in config.py (vendor="openai") and append it
     to COMPARISON_CONFIGS
  4. Register it in providers/factory.py's build_provider() — there's a TODO
     marking exactly where

Until step 2 is done, this class raises on use instead of silently
returning empty/garbage results.
"""
from typing import List, Optional, Sequence

from providers.base import EmbeddingProvider, RerankResult


class OpenAIProvider(EmbeddingProvider):
    def __init__(
        self,
        name: str = "OpenAI (stub — not yet implemented)",
        embed_model: str = "text-embedding-3-large",
        api_key: Optional[str] = None,
    ):
        self.name = name
        self.embed_model = embed_model
        self.api_key = api_key

    def embed_query(self, text: str) -> List[float]:
        raise NotImplementedError(
            "OpenAIProvider.embed_query is a stub. See the module docstring "
            "in providers/openai_provider.py for the 4 steps to finish it."
        )

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        raise NotImplementedError(
            "OpenAIProvider.embed_documents is a stub. See the module "
            "docstring in providers/openai_provider.py for the 4 steps to "
            "finish it."
        )

    def rerank(
        self, query: str, documents: Sequence[str], top_k: Optional[int] = None
    ) -> List[RerankResult]:
        # OpenAI has no first-party reranker — fall back to the base class's
        # no-op passthrough (original order) unless you wire one up.
        return super().rerank(query, documents, top_k)
