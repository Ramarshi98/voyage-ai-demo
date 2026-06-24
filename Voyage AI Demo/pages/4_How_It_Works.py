"""
How It Works page: architecture walkthrough for an engineer-level
audience, plus the extensibility story (the same one in the README and in
api/routers/template_example.py).
"""
import streamlit as st

from config import API_BASE_URL
from ui_common import set_page

set_page("How It Works")

st.title("How It Works")

st.header("Architecture")
st.write("Five layers, each one swappable without touching the others:")
st.markdown(
    "- **data/** — synthetic financial documents and fraud/AML cases, plus "
    "labeled eval_queries.json files for the scorecard\n"
    "- **providers/** — an `EmbeddingProvider` abstraction (`VoyageProvider` "
    "is implemented; `OpenAIProvider` is a documented stub) so adding a new "
    "vendor doesn't touch scenario or API code\n"
    "- **db/** — MongoDB Atlas client and vector index management\n"
    "- **scenarios/** — one module per use case, each a thin wrapper around "
    "`scenarios.base.run_vector_search()`\n"
    "- **api/** — a FastAPI service exposing every scenario as a REST API, "
    "documented live at `/docs`\n"
    "- **app.py + pages/** — this Streamlit app, a pure HTTP client of the API"
)

st.header("Why the UI calls the API instead of scenario functions directly")
st.write(
    "This Streamlit app talks to the FastAPI service over HTTP, the same "
    "way an external system at JPMC would integrate it. That keeps the API "
    "a real, independently testable product surface — try it yourself at:"
)
st.code(f"{API_BASE_URL}/docs", language=None)

st.header("Adding a new financial use case")
st.write(
    "Both Document Q&A and Fraud/AML Search were built by following the "
    "same 6 steps, written out in full in `api/routers/template_example.py` "
    "and in the README:"
)
st.markdown(
    "1. Add a `data/<scenario>/documents.json`\n"
    "2. Write `ingest/ingest_<scenario>.py` (copy `ingest_fraud_aml.py`)\n"
    "3. Write `scenarios/<scenario>.py` calling `scenarios.base.run_vector_search()`\n"
    "4. Add `api/routers/<scenario>.py` (copy `template_example.py`)\n"
    "5. Register the router in `api/main.py`\n"
    "6. Optional: add a page under `pages/` for this Streamlit UI"
)
st.write("Try the live template endpoint now, with no setup required:")
st.code(f"POST {API_BASE_URL}/v1/template/search", language=None)

st.header("Swapping in a different embedding/rerank vendor")
st.write(
    "`config.py` defines each model configuration (`EmbeddingConfig`); "
    "`providers/factory.py` maps a config to a concrete provider. Add a new "
    "provider class implementing `providers.base.EmbeddingProvider`, "
    "register it in the factory, and every scenario, the API, and this UI "
    "pick it up automatically — see `providers/openai_provider.py` for a "
    "documented starting point."
)
