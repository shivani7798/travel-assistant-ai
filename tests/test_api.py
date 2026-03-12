"""
Tests for the FastAPI server endpoints.
"""
from __future__ import annotations

from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    """Return a FastAPI test client with the app."""
    from api.fastapi_server import app

    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


# ---------------------------------------------------------------------------
# Health endpoint
# ---------------------------------------------------------------------------

class TestHealthEndpoint:
    def test_health_returns_200(self, client):
        response = client.get("/health")
        assert response.status_code == 200

    def test_health_response_structure(self, client):
        response = client.get("/health")
        data = response.json()
        assert "status" in data
        assert "model" in data
        assert "vector_store_ready" in data
        assert data["status"] == "ok"


# ---------------------------------------------------------------------------
# Ask endpoint - happy paths
# ---------------------------------------------------------------------------

class TestAskEndpoint:
    def test_ask_valid_question(self, client):
        """A valid travel question should return a 200 with answer and sources."""
        mock_result = {
            "answer": "Advance tickets are non-refundable. You can exchange for £10.",
            "sources": ["refund_policy"],
        }
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "Can I refund my advance ticket?"})

        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert isinstance(data["sources"], list)

    def test_ask_response_contains_latency(self, client):
        mock_result = {"answer": "Some answer.", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "What is a railcard?"})

        data = response.json()
        assert "latency_ms" in data
        assert data["latency_ms"] >= 0

    def test_ask_off_topic_returns_refusal(self, client):
        """Off-topic questions should be politely refused."""
        mock_result = {
            "answer": "I'm sorry, I can only help with train travel questions.",
            "sources": [],
        }
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "What is the weather today?"})

        assert response.status_code == 200
        data = response.json()
        assert "sorry" in data["answer"].lower() or "only help" in data["answer"].lower()


# ---------------------------------------------------------------------------
# Ask endpoint - validation
# ---------------------------------------------------------------------------

class TestAskValidation:
    def test_missing_question_field(self, client):
        response = client.post("/ask", json={})
        assert response.status_code == 422

    def test_question_too_short(self, client):
        response = client.post("/ask", json={"question": "Hi"})
        assert response.status_code == 422

    def test_question_too_long(self, client):
        response = client.post("/ask", json={"question": "x" * 501})
        assert response.status_code == 422

    def test_non_json_body(self, client):
        response = client.post("/ask", content="not json", headers={"Content-Type": "application/json"})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# OpenAPI docs
# ---------------------------------------------------------------------------

class TestOpenAPIDocs:
    def test_openapi_schema_accessible(self, client):
        response = client.get("/openapi.json")
        assert response.status_code == 200

    def test_docs_page_accessible(self, client):
        response = client.get("/docs")
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Travel plan endpoint
# ---------------------------------------------------------------------------

class TestTravelPlanEndpoint:
    def test_returns_200_with_valid_request(self, client):
        """A valid travel plan request should return 200 with all expected fields."""
        mock_agent_result = {
            "answer": "A 4-day trip to Paris with a £1000 budget is very doable.",
            "sources": [],
        }
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Paris", "days": 4, "budget": 1000},
            )

        assert response.status_code == 200
        data = response.json()
        assert data["city"] == "Paris"
        assert data["days"] == 4
        assert data["budget"] == 1000.0

    def test_response_has_all_required_fields(self, client):
        """Response must include flights, hotels, budget_breakdown, itinerary, summary."""
        mock_agent_result = {"answer": "Great trip ahead!", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Rome", "days": 3, "budget": 800},
            )

        data = response.json()
        for field in ("flights", "hotels", "budget_breakdown", "itinerary", "summary", "latency_ms"):
            assert field in data, f"Missing field: {field}"

    def test_flights_field_contains_destination(self, client):
        mock_agent_result = {"answer": "Enjoy Rome!", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Rome", "days": 3, "budget": 700},
            )

        data = response.json()
        assert "ROME" in data["flights"].upper()

    def test_itinerary_field_has_day_structure(self, client):
        mock_agent_result = {"answer": "Barcelona is wonderful!", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Barcelona", "days": 2, "budget": 600},
            )

        data = response.json()
        assert "DAY 1" in data["itinerary"]
        assert "DAY 2" in data["itinerary"]

    def test_budget_breakdown_contains_total(self, client):
        mock_agent_result = {"answer": "Budget breakdown done.", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Amsterdam", "days": 3, "budget": 900},
            )

        data = response.json()
        assert "TOTAL" in data["budget_breakdown"].upper()

    def test_optional_fields_have_defaults(self, client):
        """Origin and interests have defaults and are not required."""
        mock_agent_result = {"answer": "Paris awaits.", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Paris", "days": 2, "budget": 500},
            )
        assert response.status_code == 200

    def test_custom_origin_and_interests(self, client):
        """Custom origin and interests should be accepted."""
        mock_agent_result = {"answer": "Great plan!", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={
                    "city": "Paris",
                    "days": 3,
                    "budget": 800,
                    "origin": "Manchester",
                    "interests": "art, food",
                },
            )
        assert response.status_code == 200

    def test_latency_present_and_non_negative(self, client):
        mock_agent_result = {"answer": "Done.", "sources": []}
        with patch("agents.travel_agent.run_agent", return_value=mock_agent_result):
            response = client.post(
                "/travel-plan",
                json={"city": "Paris", "days": 1, "budget": 300},
            )
        data = response.json()
        assert data["latency_ms"] >= 0


class TestTravelPlanValidation:
    def test_missing_city_returns_422(self, client):
        response = client.post("/travel-plan", json={"days": 3, "budget": 800})
        assert response.status_code == 422

    def test_missing_days_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "Paris", "budget": 800})
        assert response.status_code == 422

    def test_missing_budget_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "Paris", "days": 3})
        assert response.status_code == 422

    def test_days_below_minimum_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "Paris", "days": 0, "budget": 800})
        assert response.status_code == 422

    def test_days_above_maximum_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "Paris", "days": 31, "budget": 800})
        assert response.status_code == 422

    def test_negative_budget_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "Paris", "days": 3, "budget": -100})
        assert response.status_code == 422

    def test_zero_budget_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "Paris", "days": 3, "budget": 0})
        assert response.status_code == 422

    def test_city_too_short_returns_422(self, client):
        response = client.post("/travel-plan", json={"city": "P", "days": 3, "budget": 800})
        assert response.status_code == 422


# ---------------------------------------------------------------------------
# Authentication tests
# ---------------------------------------------------------------------------

class TestAuthentication:
    def test_no_api_key_required_when_unset(self, client):
        """When API_KEY env var is empty, requests without a key are accepted."""
        mock_result = {"answer": "No auth needed.", "sources": [], "cached": False}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "What is a railcard?"})
        assert response.status_code == 200

    def test_valid_api_key_accepted(self, client):
        """A request with a matching API key should succeed."""
        mock_result = {"answer": "OK", "sources": [], "cached": False}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            with patch("api.fastapi_server._API_KEY", "secret-key"):
                response = client.post(
                    "/ask",
                    json={"question": "What is an advance ticket?"},
                    headers={"X-API-Key": "secret-key"},
                )
        assert response.status_code == 200

    def test_wrong_api_key_returns_401(self, client):
        """A request with an incorrect API key should be rejected with 401."""
        with patch("api.fastapi_server._API_KEY", "correct-key"):
            response = client.post(
                "/ask",
                json={"question": "What is an advance ticket?"},
                headers={"X-API-Key": "wrong-key"},
            )
        assert response.status_code == 401

    def test_missing_api_key_returns_401_when_configured(self, client):
        """A request with no API key should return 401 when auth is configured."""
        with patch("api.fastapi_server._API_KEY", "my-secret"):
            response = client.post(
                "/ask",
                json={"question": "What is a railcard?"},
            )
        assert response.status_code == 401

    def test_health_endpoint_does_not_require_auth(self, client):
        """The /health endpoint should always be accessible without authentication."""
        with patch("api.fastapi_server._API_KEY", "secret"):
            response = client.get("/health")
        assert response.status_code == 200


# ---------------------------------------------------------------------------
# Response cache tests
# ---------------------------------------------------------------------------

class TestResponseCache:
    def test_ask_response_includes_cached_field(self, client):
        """The /ask response should always include a 'cached' boolean field."""
        mock_result = {"answer": "Cached test.", "sources": [], "cached": False}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "Tell me about refunds."})
        data = response.json()
        assert "cached" in data
        assert isinstance(data["cached"], bool)

    def test_cached_field_false_on_first_call(self, client):
        """First call for a question should return cached=False."""
        mock_result = {"answer": "First call.", "sources": [], "cached": False}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "What is an off-peak ticket?"})
        assert response.json()["cached"] is False


# ---------------------------------------------------------------------------
# Conversation session tests
# ---------------------------------------------------------------------------

class TestConversationSession:
    def test_session_id_echoed_in_response(self, client):
        """The response should echo back the session_id from the request."""
        mock_result = {"answer": "Session answer.", "sources": [], "cached": False}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post(
                "/ask",
                json={"question": "What is a railcard?", "session_id": "test-session-1"},
            )
        data = response.json()
        assert data.get("session_id") == "test-session-1"

    def test_session_id_optional(self, client):
        """Requests without a session_id should still work."""
        mock_result = {"answer": "Stateless answer.", "sources": [], "cached": False}
        with patch("agents.travel_agent.run_agent", return_value=mock_result):
            response = client.post("/ask", json={"question": "Can I get a refund?"})
        assert response.status_code == 200

    def test_session_id_too_long_returns_422(self, client):
        """session_id exceeding max_length should be rejected."""
        response = client.post(
            "/ask",
            json={"question": "What is a railcard?", "session_id": "x" * 129},
        )
        assert response.status_code == 422
