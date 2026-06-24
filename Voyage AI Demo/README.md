# Voyage AI x MongoDB — Financial Services Demo

A runnable, laptop-sized demo of Voyage AI's embeddings and rerankers, served natively on MongoDB Atlas, applied to two financial-services use cases: **document Q&A** (10-Q excerpts, earnings calls, research notes) and **fraud/AML case search**. Built to show technical and business audiences why Voyage's flagship embeddings, contextualized chunking, and reranking outperform a generic baseline — with numbers, not just slides.

All data is synthetic and fictional (made-up companies, made-up fraud cases) — safe to demo without using any real client or case data.

## The story in short

A chunk reading "net interest margin compressed 40bps" needs the surrounding 10-Q to know which bank and which quarter it's about. A first-pass vector search ranks some true positives below noisy near-misses. This demo makes those gaps visible and measurable:

- **`voyage-4-large`** — Voyage's flagship embedding model: a mixture-of-experts architecture that's currently the top-ranked model on the public RTEB retrieval benchmark, at roughly 40% lower serving cost than comparable dense models. This is the embedding backbone behind the `voyage_tuned` config.
- **`voyage-context-4`** (in preview) — contextualized chunk embeddings: document-level context gets folded into every chunk's vector, so a chunk is retrievable even when it never repeats the company name or period. The demo's document set is deliberately built so most chunks never mention the company name, specifically to make this difference observable.
- **`rerank-2.5`** — reranks a wider first-pass candidate pool against the literal query, recovering relevant results that vector search alone ranked lower.

Every scenario runs the same query through a **`baseline`** config (plain `voyage-4` embeddings, no contextualization, no rerank) and a **`voyage_tuned`** config (the three things above) side by side, plus a **Model Comparison** scorecard that runs both configs against a labeled query set and reports hit-rate, MRR, and latency — the quantified version of the story for a director-level audience.

Note on naming: `voyage-context-4` is a separate model family from `voyage-4`/`voyage-4-large` — contextualized chunk embeddings ship as their own dedicated models, not size variants of the standard embedding line. `config.py` documents exactly where that distinction matters in code.

## Architecture

```
data/        synthetic documents + fraud cases, plus labeled eval_queries.json files
providers/   EmbeddingProvider abstraction — VoyageProvider is implemented;
             OpenAIProvider is a documented stub for adding a second vendor
db/          MongoDB Atlas client + vector index management
ingest/      one-time scripts that embed data/ and load it into Atlas
scenarios/   one module per use case, each a thin wrapper around
             scenarios.base.run_vector_search() (embed -> $vectorSearch -> rerank)
eval/        scorecard.py — runs eval_queries.json through every config,
             computes hit-rate / MRR / latency
api/         FastAPI service exposing every scenario as a REST API,
             documented live at /docs (Swagger UI)
app.py,      Streamlit UI — a pure HTTP client of the API, the same way
pages/       an external integration would consume it
run.py       starts the API and the UI together with one command
```

Five independently swappable layers. The Streamlit UI never imports scenario code directly — it calls the FastAPI service over HTTP, so the API is a real, independently testable product surface and not just UI plumbing. Browse it yourself at `http://localhost:8000/docs` once running.

## Setup

### Prerequisites

- Python 3.10+
- A MongoDB Atlas cluster with Vector Search. Any tier works for testing vector search queries, including the free **M0** cluster; MongoDB recommends a **Flex** or **M10+** dedicated cluster once you're running a full application against it rather than just testing queries. Create one at [cloud.mongodb.com](https://cloud.mongodb.com).
- A Voyage AI API key from [dashboard.voyageai.com](https://dashboard.voyageai.com) — the `voyage-4` series (including `voyage-4-large`) includes a 200M free token tier and `rerank-2.5` includes its own free tier, so running this demo end to end is free.

### 1. Install

```bash
git clone <this repo>
cd voyage-jpmc-demo
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure

```bash
cp .env.example .env
```

Fill in `.env`:

| Variable | Where to get it |
|---|---|
| `MONGODB_URI` | Atlas → Connect → Drivers, after adding your IP to the access list and creating a database user |
| `VOYAGE_API_KEY` | dashboard.voyageai.com → API Keys |

The rest of `.env.example` has working defaults (ports, database name).

### 3. Ingest the synthetic data

This embeds every document/case with both configs (`baseline` and `voyage_tuned`) and creates a MongoDB Atlas Vector Search index for each resulting collection:

```bash
python -m ingest.ingest_all
```

Index creation polls until the index reports `queryable`, which usually takes under a minute per collection. If `create_search_index` errors on a free/shared-tier cluster, create the index manually in the Atlas UI (Search → Create Search Index → JSON Editor) using the same `fields` definition the ingest script logs.

### 4. Run

```bash
python run.py
```

This starts the FastAPI service at `http://localhost:8000` (docs at `/docs`) and the Streamlit UI at `http://localhost:8501`, waits for the API to report healthy, and shuts both down on Ctrl+C. To run them separately instead:

```bash
uvicorn api.main:app --reload --port 8000
streamlit run app.py
```

### 5. (Optional) Run the scorecard from the CLI

```bash
python -m eval.scorecard doc_qa
python -m eval.scorecard fraud_aml
```

## Using the demo

- **Home** — the 60-second story, for any audience.
- **Document Q&A** — search synthetic 10-Q/earnings-call/research-note chunks; compare `baseline` vs. `voyage_tuned` side by side or run one config at a time.
- **Fraud / AML Search** — paste an investigator's description of a suspicious-activity pattern and find similar historical cases by meaning, not keyword overlap. 8 typologies, 3 cases each, written in deliberately non-overlapping wording.
- **Model Comparison** — runs the labeled `eval_queries.json` for a scenario through every config and reports hit-rate@K, MRR, and latency.
- **How It Works** — the architecture and extensibility walkthrough below, inside the app.
- **`/docs`** — the same functionality as a REST API, with a runnable template endpoint (`POST /v1/template/search`) showing the pattern to copy for a new use case, with zero setup required to try it.

## Adding a new financial use case

Document Q&A and Fraud/AML Search were both built by following these same six steps — copy them for a third use case (claims triage, KYC document review, covenant monitoring, anything):

1. Add `data/<scenario>/documents.json` (and an `eval_queries.json` with ground-truth ids if you want it in the scorecard).
2. Write `ingest/ingest_<scenario>.py` — copy `ingest/ingest_fraud_aml.py`, the simpler of the two existing scripts.
3. Write `scenarios/<scenario>.py` with a `search()` function that calls `scenarios.base.run_vector_search()` against your new collection. This is usually ~30 lines.
4. Add `api/routers/<scenario>.py` — copy `api/routers/template_example.py`, which is a zero-dependency, runnable stub already written for exactly this purpose.
5. Register the router in `api/main.py` the same way the others are registered.
6. Optional: add a page under `pages/` for the Streamlit UI, and an entry to `eval/scorecard.py`'s `SCENARIOS` dict to include it in the comparison panel.

## Swapping in a different embedding/rerank vendor

`config.py` defines each model configuration as an `EmbeddingConfig`; `providers/factory.py` maps a config to a concrete provider class. To add a vendor: implement `providers.base.EmbeddingProvider` (see `providers/openai_provider.py` for a documented stub), register it in the factory, and every scenario, the API, and the UI pick it up automatically — none of them import a vendor SDK directly.

## Notes on the data

All documents, companies, tickers, and fraud/AML cases are fully synthetic and fictional — built specifically to make the embedding-model differences observable:

- `data/doc_qa/documents.json` — company identity appears only in each document's first chunk, never repeated in the "Financial Highlights" or "Risk Factors" chunks, so contextualized embeddings can be shown correctly attributing a chunk to its parent company even without an explicit name match.
- `data/fraud_aml/cases.json` — cases in the same typology are written with deliberately non-overlapping vocabulary; cross-typology "near miss" cases share vocabulary but describe a different pattern. This is what makes semantic vs. keyword search a visible, not just asserted, difference.
- `data/*/eval_queries.json` — ground-truth labeled queries powering the Model Comparison scorecard, each with a `why_it_s_hard` note explaining the specific confusion it's designed to surface.

Extend either dataset by following the existing 3-chunk (doc_qa) or single-narrative (fraud_aml) pattern, then re-run `python -m ingest.ingest_all`.
