"""
Document Q&A page: search the synthetic financial document set with one
or both model configurations and inspect cited chunks side by side.
"""
import streamlit as st

from ui_common import api_get, api_post, render_latency_caption, render_result_card, set_page

set_page("Document Q&A")

st.title("Document Q&A")
st.write(
    "Search synthetic 10-Q excerpts, earnings-call transcripts, and equity "
    "research notes. Company identity is deliberately withheld from most "
    "chunks (see data/doc_qa/documents.json) so you can see whether a model "
    "retrieves the right chunk for the right company even without an "
    "explicit name match — the value of contextualized chunk embeddings."
)

try:
    configs = api_get("/v1/configs")
except Exception as exc:
    st.error(f"Could not reach the API: {exc}")
    st.stop()

mode = st.radio("Mode", ["Compare both configs", "Single config"], horizontal=True)

col_a, col_b = st.columns([3, 1])
with col_a:
    query = st.text_input(
        "Query", placeholder="e.g. What changed in Helios Bancorp's net interest margin?"
    )
with col_b:
    top_k = st.slider("Results", 1, 10, 5)

doc_type = st.selectbox(
    "Filter: document type (optional)",
    ["(any)", "10-Q Excerpt", "Earnings Call Transcript Excerpt", "Equity Research Note"],
)
doc_type = None if doc_type == "(any)" else doc_type

slug = None
if mode == "Single config":
    slugs = [c["slug"] for c in configs]
    names = {c["slug"]: c["name"] for c in configs}
    slug = st.selectbox("Config", slugs, format_func=lambda s: names[s])

run = st.button("Search", type="primary", disabled=not query)

if run and query:
    payload = {"query": query, "top_k": top_k, "doc_type": doc_type}
    if mode == "Single config":
        payload["config"] = slug
        with st.spinner("Searching..."):
            resp = api_post("/v1/doc-qa/search", payload)
        st.subheader(resp["config_name"])
        render_latency_caption(resp)
        for i, r in enumerate(resp["results"], start=1):
            render_result_card(r, i)
    else:
        with st.spinner("Searching with every configured model..."):
            resp = api_post("/v1/doc-qa/compare", payload)
        cols = st.columns(len(resp["by_config"]))
        for col, cfg_resp in zip(cols, resp["by_config"]):
            with col:
                st.subheader(cfg_resp["config_name"])
                render_latency_caption(cfg_resp)
                for i, r in enumerate(cfg_resp["results"], start=1):
                    render_result_card(r, i)
