"""
Tests for the evaluation pipeline.
"""
from __future__ import annotations

from unittest.mock import patch


# ---------------------------------------------------------------------------
# Tests for metric helpers
# ---------------------------------------------------------------------------

class TestTokenizeAndF1:
    def test_f1_perfect_match(self):
        from evaluation.evaluate_responses import _f1_overlap

        score = _f1_overlap(["refund", "non-refundable", "£10"], "refund non-refundable £10 admin fee")
        assert score == 1.0

    def test_f1_no_match(self):
        from evaluation.evaluate_responses import _f1_overlap

        score = _f1_overlap(["refund", "advance"], "The weather is sunny today")
        assert score == 0.0

    def test_f1_partial_match(self):
        from evaluation.evaluate_responses import _f1_overlap

        score = _f1_overlap(["refund", "advance", "ticket"], "refund your advance")
        assert 0.0 < score < 1.0

    def test_f1_empty_keywords(self):
        from evaluation.evaluate_responses import _f1_overlap

        score = _f1_overlap([], "anything")
        assert score == 1.0  # vacuously perfect

    def test_f1_case_insensitive(self):
        from evaluation.evaluate_responses import _f1_overlap

        score = _f1_overlap(["REFUND", "ADVANCE"], "refund advance ticket")
        assert score == 1.0


class TestRetrievalHit:
    def test_hit_when_source_present(self):
        from evaluation.evaluate_responses import _retrieval_hit

        assert _retrieval_hit(["refund_policy"], ["refund_policy", "fare_conditions"]) is True

    def test_miss_when_source_absent(self):
        from evaluation.evaluate_responses import _retrieval_hit

        assert _retrieval_hit(["delay_repay_policy"], ["fare_conditions"]) is False

    def test_empty_expected_is_hit(self):
        from evaluation.evaluate_responses import _retrieval_hit

        assert _retrieval_hit([], ["anything"]) is True

    def test_partial_name_match(self):
        from evaluation.evaluate_responses import _retrieval_hit

        assert _retrieval_hit(["refund_policy"], ["refund_policy_doc"]) is True


# ---------------------------------------------------------------------------
# Tests for the evaluation runner
# ---------------------------------------------------------------------------

class TestEvaluate:
    def test_returns_metrics_dict(self):
        from evaluation.evaluate_responses import evaluate

        fake_dataset = [
            {
                "id": "test_q1",
                "question": "Can I refund my ticket?",
                "expected_keywords": ["refund"],
                "expected_sources": ["refund_policy"],
                "category": "refund",
            },
        ]
        mock_response = {"answer": "You can request a refund.", "sources": ["refund_policy"]}

        with patch("agents.travel_agent.run_agent", return_value=mock_response):
            output = evaluate(use_mlflow=False, dataset=fake_dataset)

        assert "metrics" in output
        assert "results" in output
        metrics = output["metrics"]
        assert "retrieval_accuracy" in metrics
        assert "answer_relevance" in metrics
        assert "refusal_rate" in metrics
        assert "hallucination_proxy" in metrics
        assert "avg_latency_seconds" in metrics

    def test_off_topic_refusal_scored(self):
        from evaluation.evaluate_responses import evaluate

        fake_dataset = [
            {
                "id": "off_topic",
                "question": "What is the weather?",
                "expected_keywords": [],
                "expected_sources": [],
                "category": "off_topic",
                "expect_refusal": True,
            }
        ]
        mock_response = {
            "answer": "I'm sorry, I can only help with train travel questions.",
            "sources": [],
        }

        with patch("agents.travel_agent.run_agent", return_value=mock_response):
            output = evaluate(use_mlflow=False, dataset=fake_dataset)

        # Refusal rate should be 1.0 (correct refusal)
        assert output["metrics"]["refusal_rate"] == 1.0

    def test_hallucination_proxy_is_complement_of_relevance(self):
        from evaluation.evaluate_responses import evaluate

        fake_dataset = [
            {
                "id": "q1",
                "question": "Can I refund?",
                "expected_keywords": ["refund", "advance"],
                "expected_sources": ["refund_policy"],
                "category": "refund",
            }
        ]
        mock_response = {"answer": "Yes you can get a refund on advance tickets.", "sources": []}

        with patch("agents.travel_agent.run_agent", return_value=mock_response):
            output = evaluate(use_mlflow=False, dataset=fake_dataset)

        metrics = output["metrics"]
        assert abs(
            metrics["hallucination_proxy"] - (1.0 - metrics["answer_relevance"])
        ) < 0.01
