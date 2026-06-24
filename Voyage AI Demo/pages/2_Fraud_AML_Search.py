"""
Fraud/AML Search page: paste a new suspicious-activity description and
find similar historical cases. Cases within a typology deliberately avoid
shared phrasing (see data/fraud_aml/cases.json) so you can see whether a
model finds them on meaning alone, not keyword overlap.
"""
import streamlit as st

from ui_common import api_get, api_post, render_latency_caption, render_result_card, set_page

set_page("Fraud / AML Search")

st.title("Fraud / AML Case Search")
st.write(
    "Paste an investigator's description of a new suspicious-activity "
    "pattern and find similar historical cases by meaning, not keyword "
    "overlap. Each of the 8 typologies below has 3 cases written with "
    "different analyst wording for the same pattern, plus cross-typology "
    "decoys that share vocabulary but describe a different typology."
)

try:
    configs = api_get("/v1/configs")
except Exception as exc:
    st.error(f"Could not reach the API: {exc}")
    st.stop()

TYPOLOGIES = [
    "structuring",
    "account_takeover",
    "synthetic_identity",
    "money_mule",
    "card_testing",
    "trade_based_money_laundering",
    "elder_financial_exploitation",
    "business_email_compromise",
]

mode = st.radio("Mode", ["Compare both configs", "Single config"], horizontal=True)

col_a, col_b = st.columns([3, 1])
with col_a:
    query = st.text_area(
        "Case narrative",
        placeholder=(
            "e.g. Customer made six cash deposits just under $10,000 across "
            "three branches in one week."
        ),
        height=100,
    )
with col_b:
    top_k = st.slider("Results", 1, 10, 5)

typology = st.selectbox("Filter: typology (optional)", ["(any)"] + TYPOLOGIES)
typology = None if typology == "(any)" else typology

slug = None
if mode == "Single config":
    slugs = [c["slug"] for c in configs]
    names = {c["slug"]: c["name"] for c in configs}
    slug = st.selectbox("Config", slugs, format_func=lambda s: names[s])

run = st.button("Search", type="primary", disabled=not query)

if run and query:
    payload = {"query": query, "top_k": top_k, "typology": typology}
    if mode == "Single config":
        payload["config"] = slug
        with st.spinner("Searching..."):
            resp = api_post("/v1/fraud-aml/search", payload)
        st.subheader(resp["config_name"])
        render_latency_caption(resp)
        for i, r in enumerate(resp["results"], start=1):
            render_result_card(r, i)
    else:
        with st.spinner("Searching with every configured model..."):
            resp = api_post("/v1/fraud-aml/compare", payload)
        cols = st.columns(len(resp["by_config"]))
        for col, cfg_resp in zip(cols, resp["by_config"]):
            with col:
                st.subheader(cfg_resp["config_name"])
                render_latency_caption(cfg_resp)
                for i, r in enumerate(cfg_resp["results"], start=1):
                    render_result_card(r, i)
