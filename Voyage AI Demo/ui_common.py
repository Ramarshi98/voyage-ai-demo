"""
Shared helpers for the Streamlit app (app.py + pages/*.py). Every page is a
thin HTTP client of the FastAPI service in api/ — pages call the API the
same way an external integration would, rather than importing scenario
code directly. That keeps the API a real, independently testable product
surface instead of just UI plumbing.
"""
from typing import Any, Dict, Optional

import httpx
import streamlit as st

from config import API_BASE_URL

PAGE_TITLE = "Voyage AI x MongoDB — Financial Services Demo"


def set_page(title: str) -> None:
    st.set_page_config(page_title=f"{title} | {PAGE_TITLE}", layout="wide")


def api_get(path: str, **params: Any) -> Dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=30) as client:
        resp = client.get(path, params={k: v for k, v in params.items() if v is not None})
        resp.raise_for_status()
        return resp.json()


def api_post(path: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    with httpx.Client(base_url=API_BASE_URL, timeout=60) as client:
        resp = client.post(path, json=payload)
        resp.raise_for_status()
        return resp.json()


def api_available() -> bool:
    try:
        api_get("/health")
        return True
    except Exception:
        return False


def render_latency_caption(resp: Dict[str, Any]) -> None:
    st.caption(
        f"embed {resp['embed_latency_ms']:.0f}ms · "
        f"search {resp['search_latency_ms']:.0f}ms · "
        f"rerank {resp['rerank_latency_ms']:.0f}ms · "
        f"total {resp['total_latency_ms']:.0f}ms"
    )


def render_result_card(result: Dict[str, Any], rank: int) -> None:
    score_bits = f"score {result['score']:.3f}"
    if result.get("rerank_score") is not None:
        score_bits += f" · rerank {result['rerank_score']:.3f}"
    with st.container(border=True):
        st.markdown(f"**{rank}. {result['title']}**  \n*{score_bits}*")
        st.write(result["snippet"])
        if result.get("metadata"):
            st.caption(" · ".join(f"{k}: {v}" for k, v in result["metadata"].items()))
