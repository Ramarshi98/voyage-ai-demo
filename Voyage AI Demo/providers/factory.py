"""
Single place that maps a config.EmbeddingConfig to a concrete provider
instance. Scenarios and the API only ever call build_provider() — they
never import VoyageProvider/OpenAIProvider directly, so adding a vendor
here is a one-function change.
"""
from config import CONTEXTUAL_EMBED_MODEL, EmbeddingConfig
from providers.base import EmbeddingProvider
from providers.voyage_provider import VoyageProvider

# When OpenAIProvider (or any other vendor) is ready, import it here and
# branch below — e.g. add a `vendor: str = "voyage"` field to
# EmbeddingConfig and switch on it.
# from providers.openai_provider import OpenAIProvider


def build_provider(cfg: EmbeddingConfig) -> EmbeddingProvider:
    # TODO(new vendor): branch on cfg.vendor (add the field to
    # config.EmbeddingConfig) and return e.g. OpenAIProvider(...) here.
    return VoyageProvider(
        name=cfg.name,
        embed_model=cfg.embed_model,
        contextualized=cfg.contextualized,
        rerank_model=cfg.rerank_model,
        contextual_embed_model=CONTEXTUAL_EMBED_MODEL,
        output_dimension=cfg.output_dimension,
    )
