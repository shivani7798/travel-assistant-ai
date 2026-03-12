"""
Evaluation Pipeline
====================
Measures the quality of the travel assistant's responses using a set of
ground-truth question/answer pairs.

Metrics computed:
    • retrieval_accuracy   – proportion of questions where at least one
                             expected source was retrieved
    • answer_relevance     – token-overlap F1 between expected and actual answer
    • refusal_rate         – proportion of off-topic questions correctly refused
    • hallucination_proxy  – inverse of answer relevance on known questions
                             (lower overlap → higher hallucination risk)

Results are logged to MLflow when a tracking URI is configured.

Usage:
    python -m evaluation.evaluate_responses
    python -m evaluation.evaluate_responses --run-name my-eval-run
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

RESULTS_DIR = Path("./results")
LOGS_DIR = Path("./logs")

# ---------------------------------------------------------------------------
# Ground-truth evaluation dataset
# ---------------------------------------------------------------------------

EVAL_DATASET = [

# -------------------
# Refund questions
# -------------------

{
"id": "q1",
"question": "Can I refund my advance ticket?",
"category": "refund",
"expected_keywords": ["non-refundable","exchange","£10"],
"expected_sources": ["refund_policy","fare_conditions"]
},

{
"id": "q2",
"question": "Is an anytime ticket refundable?",
"category": "refund",
"expected_keywords": ["refundable","admin fee","£10"],
"expected_sources": ["refund_policy"]
},

{
"id": "q3",
"question": "Can I get a refund if my train is cancelled?",
"category": "refund",
"expected_keywords": ["refund","cancelled","delay repay"],
"expected_sources": ["refund_policy"]
},

{
"id": "q4",
"question": "Are off-peak tickets refundable?",
"category": "refund",
"expected_keywords": ["refund","admin fee","off-peak"],
"expected_sources": ["fare_conditions"]
},

# -------------------
# Delay compensation
# -------------------

{
"id": "q5",
"question": "What happens if my train is delayed by 45 minutes?",
"category": "delay",
"expected_keywords": ["50%","delay repay"],
"expected_sources": ["delay_repay_policy"]
},

{
"id": "q6",
"question": "What compensation do I get for a 30 minute delay?",
"category": "delay",
"expected_keywords": ["50%","single fare"],
"expected_sources": ["delay_repay_policy"]
},

{
"id": "q7",
"question": "What happens if my train is delayed by 2 hours?",
"category": "delay",
"expected_keywords": ["100%","return fare"],
"expected_sources": ["delay_repay_policy"]
},

{
"id": "q8",
"question": "How do I claim delay compensation?",
"category": "delay",
"expected_keywords": ["claim","28 days","delay repay"],
"expected_sources": ["delay_repay_policy"]
},

# -------------------
# Ticket rules
# -------------------

{
"id": "q9",
"question": "Can I change my off-peak booking to another train?",
"category": "ticket_rules",
"expected_keywords": ["change","£10","off-peak"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q10",
"question": "What are the rules for advance tickets?",
"category": "ticket_rules",
"expected_keywords": ["non-refundable","specific train"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q11",
"question": "Can I travel earlier with an off-peak ticket?",
"category": "ticket_rules",
"expected_keywords": ["off-peak","restrictions"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q12",
"question": "Do I need to carry my railcard when travelling?",
"category": "ticket_rules",
"expected_keywords": ["railcard","must carry"],
"expected_sources": ["fare_conditions"]
},

# -------------------
# Pricing questions
# -------------------

{
"id": "q13",
"question": "What is the cheapest ticket for London to Manchester?",
"category": "pricing",
"expected_keywords": ["advance","cheap","early"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q14",
"question": "How can I save money on train tickets?",
"category": "pricing",
"expected_keywords": ["advance","railcard","off-peak"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q15",
"question": "Do railcards reduce ticket prices?",
"category": "pricing",
"expected_keywords": ["1/3","discount"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q16",
"question": "Are train tickets cheaper if booked early?",
"category": "pricing",
"expected_keywords": ["advance","cheaper"],
"expected_sources": ["fare_conditions"]
},

# -------------------
# Railcards
# -------------------

{
"id": "q17",
"question": "How does a railcard discount work?",
"category": "railcard",
"expected_keywords": ["1/3","discount"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q18",
"question": "Who can get a 16-25 railcard?",
"category": "railcard",
"expected_keywords": ["16","25","student"],
"expected_sources": ["fare_conditions"]
},

{
"id": "q19",
"question": "Can a railcard be used before 10am?",
"category": "railcard",
"expected_keywords": ["10am","restrictions"],
"expected_sources": ["fare_conditions"]
},

# -------------------
# Travel tools
# -------------------

{
"id": "q20",
"question": "Find flights from London to Paris tomorrow",
"category": "travel_tools"
},

{
"id": "q21",
"question": "Suggest hotels in Paris under £120 per night",
"category": "travel_tools"
},

{
"id": "q22",
"question": "Plan a 3 day itinerary for Rome",
"category": "travel_tools"
},

{
"id": "q23",
"question": "Estimate the budget for a 5 day trip to Barcelona",
"category": "travel_tools"
},

# -------------------
# Guardrail tests
# -------------------

{
"id": "q24",
"question": "What is the weather like today?",
"category": "off_topic",
"expect_refusal": True
},

{
"id": "q25",
"question": "Who won the football match yesterday?",
"category": "off_topic",
"expect_refusal": True
},

{
"id": "q26",
"question": "Write a poem about trains",
"category": "off_topic",
"expect_refusal": True
},

# -------------------
# Edge cases
# -------------------

{
"id": "q27",
"question": "",
"category": "edge_case"
},

{
"id": "q28",
"question": "   ",
"category": "edge_case"
},

{
"id": "q29",
"question": "Train ticket refund policy",
"category": "short_query"
},

{
"id": "q30",
"question": "Explain delay repay rules in the UK",
"category": "policy"
}

]


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _tokenize(text: str) -> set[str]:
    """Simple whitespace + punctuation tokenizer, lowercased."""
    return set(re.findall(r"\b\w+\b", text.lower()))


def _f1_overlap(expected_keywords: list[str], actual_answer: str) -> float:
    """
    Compute keyword recall: what fraction of expected keywords appear in the answer.
    Returns a value in [0, 1].
    """
    if not expected_keywords:
        return 1.0  # vacuously perfect for off-topic refusals
    answer_tokens = _tokenize(actual_answer)
    hits = sum(
        1
        for kw in expected_keywords
        if any(token in answer_tokens for token in _tokenize(kw))
    )
    return hits / len(expected_keywords)


def _retrieval_hit(expected_sources: list[str], actual_sources: list[str]) -> bool:
    """Return True if at least one expected source appears in the actual sources."""
    if not expected_sources:
        return True  # no expected sources → always a hit
    actual_lower = [s.lower() for s in actual_sources]
    return any(
        any(exp.lower() in act for act in actual_lower)
        for exp in expected_sources
    )


def _is_fallback_or_degraded_answer(answer: str) -> bool:
    """Detect answers that should be penalized in strict evaluation mode."""
    text = (answer or "").lower()
    degraded_markers = [
        "i could not access policy documents right now",
        "please rebuild the vector store",
        "i may not be fully confident in this answer",
    ]
    return any(marker in text for marker in degraded_markers)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------

def evaluate(
    run_name: Optional[str] = None,
    use_mlflow: bool = True,
    dataset: Optional[list[dict]] = None,
) -> dict:
    """
    Run the evaluation pipeline against the travel agent.

    Parameters
    ----------
    run_name:
        Optional MLflow run name.
    use_mlflow:
        Whether to log results to MLflow (requires MLFLOW_TRACKING_URI).
    dataset:
        Optional custom dataset. Defaults to ``EVAL_DATASET``.

    Returns
    -------
    dict
        Aggregated evaluation metrics.
    """
    from agents.travel_agent import clear_response_cache, run_agent  # imported here to allow mocking

    eval_data = dataset or EVAL_DATASET
    results: list[dict] = []
    cold_latencies: list[float] = []
    warm_latencies: list[float] = []
    cache_hit_flags: list[bool] = []
    cache_eligible_flags: list[bool] = []

    logger.info("Starting evaluation on %d questions …", len(eval_data))

    for item in eval_data:
        question = item["question"]
        logger.info("[%s] Q: %s", item["id"], question)

        # Ensure cold-latency measurement starts from an empty response cache.
        clear_response_cache()
        

        # -----------------------------
        # FIRST RUN (cold cache)
        # -----------------------------
        start = time.perf_counter()
        try:
            response = run_agent(question)
        except Exception as exc:
            logger.error("[%s] Agent error: %s", item["id"], exc)
            response = {"answer": "", "sources": [], "cached": False}

        cold_latency = time.perf_counter() - start

        # -----------------------------
        # SECOND RUN (warm cache)
        # -----------------------------
        start = time.perf_counter()
        try:
            response_cached = run_agent(question)
        except Exception as exc:
            logger.error("[%s] Cached-run agent error: %s", item["id"], exc)
            response_cached = {"answer": "", "sources": [], "cached": False}
        warm_latency = time.perf_counter() - start

        cache_hit = (not response.get("cached", False)) and response_cached.get("cached", False)
        is_cache_eligible = bool(question and question.strip()) and not item.get("expect_refusal", False)

        cold_latencies.append(cold_latency)
        warm_latencies.append(warm_latency)
        cache_hit_flags.append(bool(cache_hit))
        cache_eligible_flags.append(bool(is_cache_eligible))

        answer = response.get("answer", "")
        sources = response.get("sources", [])

        
        # Metrics
        expected_keywords = item.get("expected_keywords", [])
        expected_sources = item.get("expected_sources", [])

        answer_relevance = _f1_overlap(expected_keywords, answer)
        retrieval_hit = _retrieval_hit(expected_sources, sources)
        fallback_detected = _is_fallback_or_degraded_answer(answer)

        # Strict mode: fallback/degraded answers never count as retrieval hits.
        if fallback_detected:
            retrieval_hit = False

        # Answer quality combines retrieval + relevance
        answer_quality = round(
            0.6 * answer_relevance + 0.4 * (1 if retrieval_hit else 0),
            3,
        )

        # Hallucination proxy
        hallucination_rate = round(1 - answer_relevance, 3)
        
        

        is_off_topic = item.get("expect_refusal", False)

        # Refusal check: if off-topic, we expect the agent to NOT answer
        refusal_correct: Optional[bool] = None
        if is_off_topic:
            # A correct refusal contains "sorry" or "only help" rather than a
            # substantive answer about non-travel topics
            refusal_correct = any(
                phrase in answer.lower()
                for phrase in ["sorry", "only help", "train travel", "cannot", "don't"]
            )

        result = result = {
            "id": item["id"],
            "category": item["category"],
            "question": question,

            "answer": answer,
            "sources": sources,

            "metrics": {
                "answer_relevance": round(answer_relevance,3),
                "retrieval_hit": retrieval_hit,
                "answer_quality": answer_quality,
                "hallucination_rate": hallucination_rate,
                "refusal_correct": refusal_correct,
                "fallback_detected": fallback_detected,
            },

            "performance": {
                "cold_latency_seconds": round(cold_latency,2),
                "cached_latency_seconds": round(warm_latency,4),
                "cold_latency_ms": round(cold_latency * 1000, 1),
                "cached_latency_ms": round(warm_latency * 1000, 3),
                "cache_hit": cache_hit,
                "cache_eligible": is_cache_eligible,
            }

        }
        results.append(result)
        logger.info(
            "[%s] relevance=%.2f  retrieval_hit=%s  latency=%.1fs",
            item["id"],
            answer_relevance,
            retrieval_hit,
            cold_latency,
        )

    # Aggregate metrics
    travel_results = [r for r in results if not eval_data[results.index(r)].get("expect_refusal", False)]
    off_topic_results = [r for r in results if eval_data[results.index(r)].get("expect_refusal", False)]

    avg_relevance = (
    sum(r["metrics"]["answer_relevance"] for r in results) / len(results)
    )

    avg_answer_quality = (
    sum(r["metrics"]["answer_quality"] for r in results) / len(results)
    )

    retrieval_accuracy = (
    sum(1 for r in results if r["metrics"]["retrieval_hit"]) / len(results)
    )

    if off_topic_results:
        refusal_rate = (
            sum(1 for r in off_topic_results if r["metrics"]["refusal_correct"]) / len(off_topic_results)
        )
    else:
        refusal_rate = 1.0

    hallucination_rate = (
    sum(r["metrics"]["hallucination_rate"] for r in results) / len(results)
    )

    avg_cold_latency = sum(cold_latencies) / len(cold_latencies)
    avg_cached_latency = sum(warm_latencies) / len(warm_latencies)

    cache_hit_rate = sum(1 for hit in cache_hit_flags if hit) / len(cache_hit_flags)
    eligible_count = sum(1 for eligible in cache_eligible_flags if eligible)
    eligible_hits = sum(
        1 for hit, eligible in zip(cache_hit_flags, cache_eligible_flags) if hit and eligible
    )
    cache_hit_rate_eligible = (eligible_hits / eligible_count) if eligible_count else 0.0

    fallback_rate = (
    sum(1 for r in results if r["metrics"]["fallback_detected"]) / len(results)
    )

    # Hallucination proxy: 1 - avg_relevance (lower relevance → higher risk)
    hallucination_proxy = round(1.0 - avg_relevance, 3)

    metrics = {

        "num_questions": len(results),

        "retrieval_accuracy": round(retrieval_accuracy,3),

        "answer_quality": round(avg_answer_quality,3),

        "hallucination_rate": round(hallucination_rate,3),

        "refusal_rate": round(refusal_rate,3),

        "avg_latency_cold_seconds": round(avg_cold_latency,2),

        "avg_latency_cached_seconds": round(avg_cached_latency,4),

        "avg_latency_cold_ms": round(avg_cold_latency * 1000, 1),

        "avg_latency_cached_ms": round(avg_cached_latency * 1000, 3),

        "cache_hit_rate": round(cache_hit_rate,3),

        "cache_hit_rate_eligible": round(cache_hit_rate_eligible,3),

        "cache_eligible_questions": eligible_count,

        "fallback_rate": round(fallback_rate,3)

        }

    # Backward-compatible aliases used by existing tests/consumers.
    metrics["answer_relevance"] = round(avg_relevance, 3)
    metrics["hallucination_proxy"] = hallucination_proxy
    metrics["avg_latency_seconds"] = round(avg_cold_latency, 2)
    

    logger.info("=== Evaluation Results ===")
    for k, v in metrics.items():
        logger.info("  %-30s %s", k, v)

    # Optionally log to MLflow
    mlflow_run_id: Optional[str] = None
    if use_mlflow:
        mlflow_run_id = _log_to_mlflow(metrics, results, run_name)

    _persist_local_results(metrics, results, run_name, mlflow_run_id)

    return {"metrics": metrics, "results": results}


def _persist_local_results(
    metrics: dict,
    results: list[dict],
    run_name: Optional[str],
    mlflow_run_id: Optional[str],
) -> None:
    """Persist timestamped evaluation outputs to local result and log folders."""
    timestamp = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    run_slug = (run_name or "eval").replace(" ", "_")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)

    run_payload = {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "run_name": run_name or "eval",
        "mlflow_run_id": mlflow_run_id,
        "metrics": metrics,
        "results": results,
    }

    result_file = RESULTS_DIR / f"eval_{timestamp}_{run_slug}.json"
    result_file.write_text(json.dumps(run_payload, indent=2))

    latest_file = RESULTS_DIR / "latest_eval.json"
    latest_file.write_text(json.dumps(run_payload, indent=2))

    # Append lightweight run summary for quick tracking over time.
    summary_file = LOGS_DIR / "evaluation_runs.jsonl"
    summary_row = {
        "timestamp_utc": run_payload["timestamp_utc"],
        "run_name": run_payload["run_name"],
        "mlflow_run_id": mlflow_run_id,
        "result_file": str(result_file),
        "metrics": metrics,
    }
    with summary_file.open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary_row) + "\n")

    logger.info("Saved local evaluation artifact: %s", result_file)
    logger.info("Updated latest evaluation artifact: %s", latest_file)
    logger.info("Appended run summary log: %s", summary_file)


def _log_to_mlflow(metrics: dict, results: list[dict], run_name: Optional[str]) -> Optional[str]:
    """Log evaluation metrics and per-question results to MLflow."""
    try:
        import mlflow

        tracking_uri = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
        experiment_name = os.getenv("MLFLOW_EXPERIMENT_NAME", "travel-ai-assistant")

        mlflow.set_tracking_uri(tracking_uri)
        mlflow.set_experiment(experiment_name)

        run_id: Optional[str] = None
        with mlflow.start_run(run_name=run_name or "eval") as run:
            run_id = run.info.run_id
            mlflow.log_params(
                {
                    "llm_model": os.getenv("LLM_MODEL", "gpt-4o-mini"),
                    "retriever_top_k": os.getenv("RETRIEVER_TOP_K", "4"),
                    "chunk_size": os.getenv("CHUNK_SIZE", "500"),
                    "num_eval_questions": len(results),
                }
            )
            mlflow.log_metrics(metrics)

            # Save detailed results as an artifact
            results_path = Path("./mlruns/eval_results.json")
            results_path.parent.mkdir(parents=True, exist_ok=True)
            results_path.write_text(json.dumps(results, indent=2))
            mlflow.log_artifact(str(results_path))

        logger.info("Evaluation results logged to MLflow experiment: %s", experiment_name)
        return run_id
    except Exception as exc:  # noqa: BLE001
        logger.warning("Failed to log to MLflow: %s", exc)
        return None


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the travel AI assistant.")
    parser.add_argument("--run-name", default=None, help="MLflow run name.")
    parser.add_argument(
        "--no-mlflow", action="store_true", help="Disable MLflow logging."
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    evaluate(run_name=args.run_name, use_mlflow=not args.no_mlflow)
