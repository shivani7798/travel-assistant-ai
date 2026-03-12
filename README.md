# AI Travel Assistant

RAG-first AI assistant for Trainline-style policy Q&A and travel planning.
Built as a production-style backend system with retrieval, tool calling, API serving, evaluation, and tracking.

## Table of Contents

- [Project Summary](#project-summary)
- [What This Demonstrates](#what-this-demonstrates)
- [Architecture](#architecture)
- [Capabilities](#capabilities)
- [Tech Stack](#tech-stack)
- [Repository Layout](#repository-layout)
- [Quick Start](#quick-start)
- [Configuration](#configuration)
- [API Endpoints](#api-endpoints)
- [Sample Requests and Responses](#sample-requests-and-responses)
- [Demo Output](#demo-output)
- [Evaluation and MLflow Tracking](#evaluation-and-mlflow-tracking)
- [Testing](#testing)
- [Production Notes](#production-notes)
- [Roadmap](#roadmap)

## Project Summary

This project implements an LLM travel assistant with strict grounding behavior for policy answers.

- Policy questions are answered from retrieved documents with source citations.
- Travel planning is handled through dedicated tools (flights, hotels, budget, itinerary).
- Evaluation is automated and logged to MLflow for reproducibility.
- Runtime outputs are tracked locally for debugging and analysis.

## What This Demonstrates

- End-to-end AI system design: ingestion, retrieval, orchestration, serving, and evaluation.
- RAG grounding practices: hybrid retrieval, source attribution, fallback detection.
- Product-ready API patterns: auth, rate limiting, caching, health checks.
- Local and cloud model flexibility: Ollama and OpenAI support.

## Architecture

```text
Policy Docs (.txt)
      |
      v
Ingestion Pipeline (chunk + embed)
      |
      v
FAISS Vector Store + BM25 Index
      |
      v
LangGraph Agent Orchestration
  - Policy tool: search_policy_docs
  - Travel tools: flights/hotels/budget/itinerary
      |
      v
FastAPI Endpoints (/ask, /travel-plan, /health)
      |
      +--> Runtime logs (logs/agent_runs.jsonl)
      +--> Evaluation logs (logs/evaluation_runs.jsonl)
      +--> MLflow metrics/artifacts (mlruns)
```

## Capabilities

1. Train policy Q&A with citations via `POST /ask`.
2. Travel plan generation via `POST /travel-plan`.
3. Hybrid retrieval (semantic FAISS + BM25 keyword retrieval).
4. Response caching and optional session memory.
5. Guardrails for off-topic and non-task prompts.

## Tech Stack

- Python 3.11+
- FastAPI, Pydantic
- LangChain, LangGraph
- FAISS, sentence-transformers
- MLflow
- structlog, slowapi
- pytest

## Repository Layout

```text
travel-assist/
  agents/                     # Agent graph, tools, guardrails
  api/                        # FastAPI service layer
  data/trainline_policies/    # RAG source documents
  ingestion/                  # Document chunking + embedding pipeline
  rag/                        # Retrieval logic
  evaluation/                 # Eval dataset, metrics, MLflow logging
  logs/                       # Runtime and eval tracking logs
  results/                    # Timestamped eval artifacts
  tests/                      # Test suite
```

## Quick Start

1. Install dependencies.

```bash
pip install -r requirements.txt
```

2. Create environment file.

```bash
cp .env.example .env
```

3. Configure model provider in `.env`.

```bash
# OpenAI
LLM_PROVIDER=openai
OPENAI_API_KEY=your_key
LLM_MODEL=gpt-4o-mini

# OR Ollama
LLM_PROVIDER=ollama
OLLAMA_MODEL=llama3.2
OLLAMA_BASE_URL=http://localhost:11434
```

4. Build the vector store from policy documents.

```bash
python -m ingestion.embed_documents
```

5. Start the API.

```bash
uvicorn api.fastapi_server:app --host 0.0.0.0 --port 8000 --reload
```

6. Open service docs.

- Swagger UI: http://localhost:8000/docs
- Health check: http://localhost:8000/health

## Configuration

Common environment variables:

- `LLM_PROVIDER`: `openai` or `ollama`
- `LLM_MODEL`: model name for selected provider
- `TRAVEL_FLIGHTS_MODE`: `demo` (default) or `live`
- `AVIATIONSTACK_API_KEY`: required only for live flights mode
- `API_KEY`: optional request authentication key for API endpoints
- `VECTOR_STORE_PATH`: vector index directory (default `./vector_store`)
- `MLFLOW_TRACKING_URI`: MLflow backend (default `./mlruns`)

Travel provider behavior:

- `TRAVEL_FLIGHTS_MODE=demo`: deterministic demo data (stable for tests and demos)
- `TRAVEL_FLIGHTS_MODE=live`: live schedule lookup via Aviationstack
- If live mode fails or key is missing, response auto-falls back to demo with a note

## API Endpoints

- `POST /ask` for policy Q&A
- `POST /travel-plan` for structured travel planning
- `GET /health` for readiness and model status

## Sample Requests and Responses

### Health

```bash
curl -s http://localhost:8000/health
```

```json
{
  "status": "ok",
  "model": "gpt-4o-mini",
  "vector_store_ready": true
}
```

### Policy Q&A (`/ask`)

```bash
curl -s -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"Can I refund my advance ticket?"}'
```

```json
{
  "answer": "Advance tickets are generally non-refundable. You can usually change before departure for a GBP 10 admin fee plus any fare difference. If your train is delayed 15+ minutes, Delay Repay may apply.",
  "sources": ["refund_policy", "fare_conditions", "delay_repay_policy"],
  "latency_ms": 401.2,
  "cached": false,
  "session_id": null
}
```

### Cached Repeat Q&A (`/ask`)

```bash
curl -s -X POST "http://localhost:8000/ask" \
  -H "Content-Type: application/json" \
  -d '{"question":"Can I refund my advance ticket?"}'
```

```json
{
  "answer": "Advance tickets are generally non-refundable, but may be exchanged before departure for an admin fee plus fare difference.",
  "sources": ["refund_policy", "fare_conditions"],
  "latency_ms": 8.4,
  "cached": true,
  "session_id": null
}
```

### Travel Plan (`/travel-plan`)

```bash
curl -s -X POST "http://localhost:8000/travel-plan" \
  -H "Content-Type: application/json" \
  -d '{
    "city":"Paris",
    "days":4,
    "budget":1000,
    "origin":"London",
    "interests":"museums, food"
  }'
```

```json
{
  "city": "Paris",
  "days": 4,
  "budget": 1000.0,
  "flights": "FLIGHTS FROM LONDON TO PARIS ON 2026-03-18:\nMode: DEMO\n\n1. Air France (AF 123)\n   Departs: 08:00  Arrives: 10:30  Duration: 2h 30m\n   Price: GBP 185 per person (one-way)",
  "hotels": "HOTELS IN PARIS (budget: GBP 100/night, 4 nights):\n\n1. Hotel du Marais\n   Area: Le Marais\n   Price: GBP 95/night (Total for 4 nights: GBP 380)",
  "budget_breakdown": "BUDGET BREAKDOWN:\n  Flights (return): GBP 250.00\n  Hotel (4 nights x GBP 100/night): GBP 400.00\n  Daily extras (4 days x GBP 88/day): GBP 350.00\n  TOTAL (inc. contingency): GBP 1100.00",
  "itinerary": "4-DAY ITINERARY: PARIS\nDAY 1 ...\nDAY 2 ...\nDAY 3 ...\nDAY 4 ...",
  "summary": "A practical 4-day Paris plan within a GBP 1000 budget, balancing museums, food, and efficient daily travel.",
  "latency_ms": 612.4
}
```

## Demo Output

A live benchmark report is available in [demo_results.md](demo_results.md).

Quick benchmark snapshot (from [demo_results.md](demo_results.md)):

| Metric | Value |
|---|---:|
| Total questions | 18 |
| RAG questions | 12 |
| LLM questions | 6 |
| Avg first-call latency (RAG) | 513.1 ms |
| Avg cached latency | 0.1 ms |
| Cache speedup | ~5131x |

What this demonstrates:

- First call is cold (`miss`) and does full work (retrieval/tooling/model warm-up).
- Second call is cached (`hit`) and near-instant.
- LLM planning prompts include Amsterdam, Barcelona, Paris, Rome, and London.

Direct report sections:

- [Summary tables](demo_results.md#summary-tables)
- [System metrics](demo_results.md#system-metrics)
- [Detailed answers](demo_results.md#detailed-answers)

To regenerate it yourself:

```bash
# Start Ollama
ollama serve &

# Start the API
uvicorn api.fastapi_server:app --host 0.0.0.0 --port 8000

# Clear cache and run demo
curl -s -X POST http://localhost:8000/admin/cache/clear
./generate_demo_md.sh
```

The report includes real first-call latencies (cold) and near-zero second-call latencies (cached), demonstrating the caching system's effectiveness.

## Evaluation and MLflow Tracking

Run evaluation:

```bash
python -m evaluation.evaluate_responses --run-name ollama32-fresh-rebuild
```

Open MLflow UI:

```bash
mlflow ui --host 0.0.0.0 --port 5000
```

Latest strong run metrics (strict mode behavior, 30 questions):

| Metric | Value | Interpretation |
|---|---:|---|
| `retrieval_accuracy` | `1.0` | Expected sources consistently retrieved |
| `answer_quality` | `0.943` | Strong combined grounding + relevance |
| `answer_relevance` | `0.906` | Mostly aligned answer content |
| `hallucination_rate` | `0.094` | Low hallucination proxy |
| `refusal_rate` | `1.0` | Correct off-topic refusals |
| `fallback_rate` | `0.0` | No degraded retrieval fallback responses |
| `avg_latency_cold_ms` | `192.8` | Fast first response time |
| `avg_latency_cached_ms` | `0.033` | Very fast cache retrieval |
| `cache_hit_rate` | `0.833` | High cache utilization |

Tracking artifacts:

- `results/latest_eval.json` (latest run snapshot)
- `results/eval_YYYYMMDD_HHMMSS_<run_name>.json` (timestamped run history)
- `logs/evaluation_runs.jsonl` (append-only summary log)
- `logs/agent_runs.jsonl` (per-question runtime outputs with trace metadata)

## Testing

```bash
pytest tests -v
```

If test collection fails due to missing packages:

```bash
pip install -r requirements.txt
```

## Production Notes

- Guardrails are enabled for off-topic and non-task prompts.
- Policy answers are expected to be grounded in retrieval context.
- Strict evaluation penalizes degraded/no-index fallback answers.
- Current MLflow file backend works locally; consider moving to SQLite for long-term maintenance.

## Roadmap

1. Add CI (lint + tests + eval smoke checks).
2. Add latency benchmarking (p50/p95 under concurrent load).
3. Add tracing (LangSmith or OpenTelemetry) for deeper tool-call observability.
4. Add retrieval quality diagnostics per source document and question class.
