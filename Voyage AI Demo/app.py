"""
Home page: the story, in about 60 seconds, for a director-level audience.

Run with `streamlit run app.py` (the API must be running separately at
API_BASE_URL — `uvicorn api.main:app --reload`), or run `python run.py` to
start both together.
"""
import streamlit as st

from config import API_BASE_URL
from ui_common import api_available, set_page

set_page("Home")

st.title("Voyage AI x MongoDB — Financial Services Demo")
st.caption(
    "A live, runnable demo of Voyage AI's embeddings and rerankers on "
    "MongoDB Atlas, applied to two financial-services use cases."
)

if not api_available():
    st.warning(
        f"The API isn't reachable at {API_BASE_URL} yet. Start it with "
        "`uvicorn api.main:app --reload`, or run `python run.py` to start "
        "both the API and this UI together."
    )

st.header("The problem")
st.write(
    "Generic, general-purpose embedding models are trained on broad web "
    "text. They don't know that 'overdraft protection' and 'NSF fee waiver' "
    "describe related risk, or that a chunk reading 'net interest margin "
    "compressed 40bps' needs the surrounding 10-Q to know which bank and "
    "which quarter it's talking about. In financial services, that gap "
    "shows up as missed search results, false negatives in fraud/AML case "
    "search, and RAG answers that cite the wrong document."
)

st.header("What Voyage AI adds")
col1, col2, col3 = st.columns(3)
with col1:
    st.subheader("Flagship embeddings")
    st.write(
        "voyage-4-large is Voyage's flagship model — a mixture-of-experts "
        "architecture that tops the public RTEB retrieval benchmark, at "
        "roughly 40% lower serving cost than comparable dense models."
    )
with col2:
    st.subheader("Contextualized chunking")
    st.write(
        "voyage-context-4 folds document-level context into every chunk's "
        "vector, so a chunk can be retrieved correctly even when the chunk "
        "text itself never repeats the company name or period."
    )
with col3:
    st.subheader("Reranking")
    st.write(
        "rerank-2.5 re-scores a wider candidate pool against the literal "
        "query, recovering relevant results that first-pass vector search "
        "ranked lower."
    )

st.header("Try it")
st.write(
    "Use the pages in the sidebar. Document Q&A and Fraud/AML Search let "
    "you run your own queries against a generic baseline and the "
    "Voyage-tuned configuration side by side. Model Comparison shows the "
    "same gap quantified across a labeled query set. How It Works walks "
    "through the architecture and how to extend it."
)

st.header("Under the hood")
st.write(
    "Every page in this app is a thin client of a FastAPI service. The "
    "same functionality is available as a REST API, with interactive docs "
    "at:"
)
st.code(f"{API_BASE_URL}/docs", language=None)
st.write(
    "...including a template endpoint showing exactly how to add a new "
    "use case without changing anything else."
)
