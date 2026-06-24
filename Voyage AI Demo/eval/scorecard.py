"""
Computes hit-rate / MRR / latency for every EmbeddingConfig in
config.COMPARISON_CONFIGS against a scenario's labeled eval_queries.json.
This is what powers the Model Comparison panel in the API and the
Streamlit UI — the numbers are computed live against your Atlas data, not
hand-picked. Add a new scenario by adding an entry to SCENARIOS below.

Usage:
    python -m eval.scorecard doc_qa
    python -m eval.scorecard fraud_aml
"""
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List

from config import COMPARISON_CONFIGS, DEFAULT_TOP_K
from ingest._common import load_json
from scenarios import doc_qa, fraud_search

ROOT = Path(__file__).resolve().parent.parent

# To add a new scenario to the comparison panel: add an entry here pointing
# at its eval_queries.json, its search() function, and the field name in
# that JSON that holds the ground-truth id(s) (a string for a single
# relevant id, or a list of strings for several).
SCENARIOS = {
    "doc_qa": {
        "eval_path": ROOT / "data" / "doc_qa" / "eval_queries.json",
        "search_fn": doc_qa.search,
        "ground_truth_field": "relevant_chunk_id",
    },
    "fraud_aml": {
        "eval_path": ROOT / "data" / "fraud_aml" / "eval_queries.json",
        "search_fn": fraud_search.search,
        "ground_truth_field": "relevant_case_ids",
    },
}


def _as_list(value: Any) -> List[str]:
    return value if isinstance(value, list) else [value]


def run_scorecard(scenario: str, top_k: int = DEFAULT_TOP_K) -> Dict[str, Any]:
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario '{scenario}'. Choose one of: {list(SCENARIOS)}")

    spec = SCENARIOS[scenario]
    queries = load_json(spec["eval_path"])["queries"]
    search_fn = spec["search_fn"]
    gt_field = spec["ground_truth_field"]

    report: Dict[str, Any] = {"scenario": scenario, "top_k": top_k, "configs": []}

    for cfg in COMPARISON_CONFIGS:
        hits = 0
        reciprocal_ranks: List[float] = []
        latencies: List[float] = []
        per_query: List[Dict[str, Any]] = []

        for q in queries:
            relevant_ids = set(_as_list(q[gt_field]))
            response = search_fn(q["query"], cfg, top_k=top_k)
            result_ids = [r.id for r in response.results]
            latencies.append(response.total_latency_ms)

            rank = next(
                (i + 1 for i, rid in enumerate(result_ids) if rid in relevant_ids), None
            )
            hit = rank is not None
            hits += int(hit)
            reciprocal_ranks.append(1.0 / rank if hit else 0.0)

            per_query.append(
                {
                    "query_id": q["query_id"],
                    "query": q["query"],
                    "hit": hit,
                    "rank": rank,
                    "result_ids": result_ids,
                    "latency_ms": round(response.total_latency_ms, 1),
                }
            )

        report["configs"].append(
            {
                "slug": cfg.slug,
                "name": cfg.name,
                "hit_rate": round(hits / len(queries), 3),
                "mrr": round(statistics.mean(reciprocal_ranks), 3),
                "avg_latency_ms": round(statistics.mean(latencies), 1),
                "num_queries": len(queries),
                "per_query": per_query,
            }
        )

    return report


def print_report(report: Dict[str, Any]) -> None:
    print(f"\nScorecard — {report['scenario']} (top_k={report['top_k']})")
    print("-" * 72)
    for cfg_report in report["configs"]:
        print(
            f"{cfg_report['name']:<48} "
            f"hit@{report['top_k']}={cfg_report['hit_rate']:.0%}  "
            f"MRR={cfg_report['mrr']:.3f}  "
            f"avg latency={cfg_report['avg_latency_ms']:.0f}ms"
        )
    print()


if __name__ == "__main__":
    scenario_arg = sys.argv[1] if len(sys.argv) > 1 else "doc_qa"
    print_report(run_scorecard(scenario_arg))
