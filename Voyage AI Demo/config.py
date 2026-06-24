"""
Central configuration for the Voyage AI x MongoDB financial-services demo.

Edit this file to swap models, dimensions, or collection names — nothing
else in the codebase should need to change. This is the file to touch when
you want to:
  - point the "Model Comparison" panel at a different baseline/challenger
  - change which Voyage models power a scenario
  - rename a MongoDB Atlas collection or vector index

See providers/ for how these configs get turned into actual API calls, and
README.md > "Adding a new financial use case" for how to extend this file
when you add a new scenario.
"""
import os
from dataclasses import dataclass
from typing import Optional

from dotenv import load_dotenv

load_dotenv()


# ---------------------------------------------------------------------------
# Credentials / connection (set these in a local .env — see .env.example)
# ---------------------------------------------------------------------------
VOYAGE_API_KEY = os.getenv("VOYAGE_API_KEY", "")
MONGODB_URI = os.getenv("MONGODB_URI", "")
MONGODB_DB_NAME = os.getenv("MONGODB_DB_NAME", "voyage_jpmc_demo")

# Optional — only needed if you wire up providers/openai_provider.py for a
# 3-way comparison later. Unused by default and safe to leave blank.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")

API_HOST = os.getenv("API_HOST", "0.0.0.0")
API_PORT = int(os.getenv("API_PORT", "8000"))
API_BASE_URL = os.getenv("API_BASE_URL", "http://localhost:8000")
STREAMLIT_PORT = int(os.getenv("STREAMLIT_PORT", "8501"))


# ---------------------------------------------------------------------------
# Voyage AI model configs
#
# Every scenario and the eval scorecard run the SAME query through both of
# these configs side by side. That comparison — not any single screen — is
# the actual demo.
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EmbeddingConfig:
    slug: str                       # short id used in collection names, e.g. "baseline"
    name: str                       # human-readable label shown in the UI
    embed_model: str                # Voyage embedding model id
    contextualized: bool            # True => vo.contextualized_embed(); False => vo.embed()
    rerank_model: Optional[str]     # Voyage rerank model id, or None to skip reranking
    output_dimension: Optional[int] = None   # None = model default dimension


# "Before": a generic, general-purpose embedding model with no reranking —
# stand-in for "what most teams ship on day one" with any vendor's base model.
BASELINE_CONFIG = EmbeddingConfig(
    slug="baseline",
    name="Generic embeddings (voyage-4, no rerank)",
    embed_model="voyage-4",
    contextualized=False,
    rerank_model=None,
)

# "After": Voyage's flagship embedding model (voyage-4-large, the
# mixture-of-experts model topping the public RTEB leaderboard) + MongoDB-
# native contextualized chunk embeddings + a reranking pass. This is the
# differentiation story.
#
# NOTE: when contextualized=True, providers/voyage_provider.py routes every
# embed call through Voyage's contextualized_embed() endpoint instead of
# embed_model — that endpoint only accepts voyage-context-3/voyage-context-4
# as a model id, so embed_model below has no effect on the actual API calls
# made for this config. It's kept so (a) the field is accurate/live if you
# ever flip contextualized to False, and (b) the UI/API can label this
# config by its flagship embedding model. See CONTEXTUAL_EMBED_MODEL below
# for the model that's actually called.
VOYAGE_TUNED_CONFIG = EmbeddingConfig(
    slug="voyage_tuned",
    name="Voyage-4-large + context-aware + rerank",
    embed_model="voyage-4-large",
    contextualized=True,
    rerank_model="rerank-2.5",
)

# Model used specifically for contextualized chunk embeddings in
# VOYAGE_TUNED_CONFIG. voyage-context-4 is the current generation;
# voyage-context-3 is the originally-benchmarked model and also works fine.
# These are a separate model family from voyage-4/voyage-4-large/etc. —
# contextualized chunk embeddings ship as their own dedicated models.
CONTEXTUAL_EMBED_MODEL = "voyage-context-4"

# The comparison panel and eval/scorecard.py iterate over this list. Append a
# third EmbeddingConfig (backed by providers/openai_provider.py, or any new
# provider you add) to turn the 2-way comparison into a 3-way one — no other
# code changes required.
COMPARISON_CONFIGS = [BASELINE_CONFIG, VOYAGE_TUNED_CONFIG]


# ---------------------------------------------------------------------------
# MongoDB Atlas collections + vector index settings
# ---------------------------------------------------------------------------
DOC_QA_COLLECTION = "doc_qa_chunks"
FRAUD_AML_COLLECTION = "fraud_aml_cases"

VECTOR_INDEX_NAME = "vector_index"
VECTOR_SIMILARITY = "cosine"

# Default retrieval params (overridable per-request via the API)
DEFAULT_TOP_K = 5
DEFAULT_NUM_CANDIDATES = 100


def collection_name(base: str, cfg: EmbeddingConfig) -> str:
    """Each EmbeddingConfig gets its own collection (different model =
    different vector space / dimensionality), e.g. 'doc_qa_chunks__baseline'
    and 'doc_qa_chunks__voyage_tuned'. Ingest scripts and scenarios both call
    this so the naming can never drift apart."""
    return f"{base}__{cfg.slug}"
