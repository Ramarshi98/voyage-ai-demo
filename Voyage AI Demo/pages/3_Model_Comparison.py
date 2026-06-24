"""
Model Comparison page: runs the labeled eval set for a scenario through
every configured model and shows hit-rate / MRR / latency side by side —
the quantified version of "why Voyage" for a director-level audience.
"""
import pandas as pd
import streamlit as st

from ui_common import api_get, set_page

set_page("Model Comparison")

st.title("Model Comparison")
st.write(
    "Each scenario ships a labeled query set (data/<scenario>/eval_queries.json) "
    "with a known-correct answer per query, plus 'near miss' decoys designed "
    "to be hard. This runs every query through every configured model and "
    "reports hit-rate (did the correct result land in the top K), MRR (how "
    "high it ranked when found), and latency."
)

SCENARIO_LABELS = {"doc_qa": "Document Q&A", "fraud_aml": "Fraud / AML Case Search"}
scenario = st.selectbox(
    "Scenario", list(SCENARIO_LABELS), format_func=lambda s: SCENARIO_LABELS[s]
)
top_k = st.slider("Top K", 1, 10, 5)

if st.button("Run scorecard", type="primary"):
    with st.spinner("Running every labeled query through every configured model..."):
        try:
            report = api_get(f"/v1/comparison/scorecard/{scenario}", top_k=top_k)
        except Exception as exc:
            st.error(f"Could not reach the API: {exc}")
            st.stop()

    summary_rows = [
        {
            "Config": c["name"],
            f"Hit rate @ {top_k}": f"{c['hit_rate']:.0%}",
            "MRR": c["mrr"],
            "Avg latency (ms)": c["avg_latency_ms"],
        }
        for c in report["configs"]
    ]
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

    with st.expander("Per-query detail"):
        for c in report["configs"]:
            st.subheader(c["name"])
            st.dataframe(pd.DataFrame(c["per_query"]), use_container_width=True, hide_index=True)
