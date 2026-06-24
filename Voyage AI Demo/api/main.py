"""
FastAPI service for the Voyage AI x MongoDB financial-services demo.

This is the real product surface: the Streamlit app (app.py) is just one
client of this API, calling it over HTTP exactly like a JPMC engineer
integrating it into their own system would. Browse the interactive docs at
/docs (Swagger UI) or /redoc once this is running.

Run with:
    uvicorn api.main:app --reload --port 8000
or via the bundled launcher, which also starts the Streamlit UI:
    python run.py
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import comparison, doc_qa, fraud_aml, health, meta, template_example

DESCRIPTION = """
**Voyage AI embeddings + rerankers, served natively on MongoDB Atlas —
demonstrated on two financial-services use cases.**

This API is the backend for a sales-engineering demo showing how Voyage
AI's flagship embeddings (voyage-4-large), contextualized chunk embeddings,
and rerankers improve retrieval quality over generic embeddings —
specifically for financial document Q&A and fraud/AML case search.

### How this is organized

Every scenario below follows the same pattern: a query comes in, gets
embedded with one of the model configurations, MongoDB Atlas Vector Search
finds candidates, and (for the tuned configuration) a Voyage reranker
re-sorts them.

| Config slug | What it represents |
|---|---|
| `baseline` | A generic, general-purpose embedding model with no reranking — what most teams ship on day one. |
| `voyage_tuned` | Voyage's flagship embedding model (`voyage-4-large`) + contextualized chunk embeddings + a reranking pass. |

Call `GET /v1/configs` to fetch this list programmatically instead of
hardcoding it. `GET /v1/comparison/scorecard/{scenario}` runs the labeled
eval set for a scenario live and returns hit-rate / MRR / latency per
config — the quantified version of "why Voyage."

### Adding your own use case

`POST /v1/template/search` is a runnable, dependency-free example of this
exact endpoint pattern — open its docstring in
`api/routers/template_example.py` for the 6 steps to turn it into a real,
Atlas-backed scenario. Document Q&A and Fraud/AML Search were both built by
following those same steps, so the pattern is proven twice already in this
codebase.
"""

app = FastAPI(
    title="Voyage AI x MongoDB — Financial Services Demo API",
    description=DESCRIPTION,
    version="0.1.0",
    contact={"name": "MongoDB Solutions Engineering"},
    openapi_tags=[
        {
            "name": "Document Q&A",
            "description": "Retrieval over synthetic 10-Q / earnings-call / research-note excerpts.",
        },
        {
            "name": "Fraud / AML Case Search",
            "description": "Semantic similarity search over synthetic fraud/AML case narratives.",
        },
        {
            "name": "Model Comparison",
            "description": "Live hit-rate / MRR / latency scorecards comparing model configurations.",
        },
        {
            "name": "Template — copy this for a new use case",
            "description": "A runnable, zero-setup example of the endpoint pattern — start here to add a new scenario.",
        },
        {"name": "Meta", "description": "Introspection endpoints (available model configs, etc.)."},
        {"name": "Health", "description": "Connectivity checks."},
    ],
)

# Wide-open CORS — this is a local demo tool, not a production deployment.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(meta.router)
app.include_router(doc_qa.router)
app.include_router(fraud_aml.router)
app.include_router(comparison.router)
app.include_router(template_example.router)
