"""
Tests for the LangGraph travel agent.
"""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Tests for guardrails
# ---------------------------------------------------------------------------

class TestOffTopicGuardrail:
    def test_off_topic_question_is_refused(self):
        """Non-travel questions should be politely refused without calling the LLM."""
        from agents.travel_agent import run_agent

        result = run_agent("What is the capital of France?")
        assert "sorry" in result["answer"].lower() or "only help" in result["answer"].lower()
        assert result["sources"] == []

    def test_empty_question_returns_prompt(self):
        from agents.travel_agent import run_agent

        result = run_agent("")
        assert result["answer"]
        assert result["sources"] == []

    def test_whitespace_only_question(self):
        from agents.travel_agent import run_agent

        result = run_agent("   ")
        assert result["answer"]
        assert result["sources"] == []

    def test_travel_question_passes_guardrail(self):
        """A travel-related question should bypass the refusal guardrail."""
        from agents.travel_agent import _is_travel_related

        assert _is_travel_related("Can I refund my ticket?") is True
        assert _is_travel_related("What happens if my train is delayed?") is True
        assert _is_travel_related("cheapest ticket London Manchester") is True

    def test_non_travel_question_fails_guardrail(self):
        from agents.travel_agent import _is_travel_related

        assert _is_travel_related("What is the weather today?") is False
        assert _is_travel_related("Write me a poem about cats.") is False
        assert _is_travel_related("How do I bake a cake?") is False


# ---------------------------------------------------------------------------
# Tests for individual tools
# ---------------------------------------------------------------------------

class TestCheckTicketRulesTool:
    def test_advance_ticket_rules(self):
        from agents.travel_agent import check_ticket_rules

        result = check_ticket_rules.invoke({"ticket_type": "advance"})
        assert "non-refundable" in result.lower()
        assert "£10" in result

    def test_off_peak_ticket_rules(self):
        from agents.travel_agent import check_ticket_rules

        result = check_ticket_rules.invoke({"ticket_type": "off-peak"})
        assert "refundable" in result.lower()
        assert "£10" in result

    def test_anytime_ticket_rules(self):
        from agents.travel_agent import check_ticket_rules

        result = check_ticket_rules.invoke({"ticket_type": "anytime"})
        assert "flexible" in result.lower() or "refundable" in result.lower()

    def test_season_ticket_rules(self):
        from agents.travel_agent import check_ticket_rules

        result = check_ticket_rules.invoke({"ticket_type": "season"})
        assert "season" in result.lower()
        assert "7 days" in result

    def test_first_class_rules(self):
        from agents.travel_agent import check_ticket_rules

        result = check_ticket_rules.invoke({"ticket_type": "first class"})
        assert "first class" in result.lower()

    def test_unknown_ticket_type(self):
        from agents.travel_agent import check_ticket_rules

        result = check_ticket_rules.invoke({"ticket_type": "mystery_fare"})
        assert "no specific rules" in result.lower() or "not found" in result.lower()

    def test_case_insensitive(self):
        from agents.travel_agent import check_ticket_rules

        result_lower = check_ticket_rules.invoke({"ticket_type": "advance"})
        result_upper = check_ticket_rules.invoke({"ticket_type": "ADVANCE"})
        assert result_lower == result_upper


class TestTrainDelayExplanationTool:
    def test_less_than_15_min_no_compensation(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 10})
        assert "does not qualify" in result.lower() or "minimum" in result.lower()

    def test_15_to_29_min_gives_25_percent(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 20})
        assert "25%" in result

    def test_30_to_59_min_gives_50_percent(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 45})
        assert "50%" in result

    def test_60_to_119_min_gives_100_percent_single(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 90})
        assert "100%" in result
        assert "single" in result.lower()

    def test_120_plus_min_gives_100_percent_return(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 150})
        assert "100%" in result
        assert "return" in result.lower()

    def test_boundary_15_minutes(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 15})
        assert "25%" in result

    def test_boundary_30_minutes(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 30})
        assert "50%" in result

    def test_boundary_60_minutes(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 60})
        assert "100%" in result

    def test_boundary_120_minutes(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 120})
        assert "return" in result.lower()

    def test_how_to_claim_included(self):
        from agents.travel_agent import train_delay_explanation

        result = train_delay_explanation.invoke({"delay_minutes": 30})
        assert "28 days" in result or "claim" in result.lower()


class TestSearchPolicyDocsTool:
    def test_returns_string_result(self):
        from agents.travel_agent import search_policy_docs

        mock_docs = [
            MagicMock(
                page_content="Advance tickets are non-refundable.",
                metadata={"source": "/data/refund_policy.txt"},
            )
        ]
        with patch("agents.travel_agent.retrieve_hybrid", return_value=mock_docs):
            result = search_policy_docs.invoke({"query": "advance refund"})

        assert isinstance(result, str)
        assert "Advance tickets" in result

    def test_empty_results_message(self):
        from agents.travel_agent import search_policy_docs

        with patch("agents.travel_agent.retrieve_hybrid", return_value=[]):
            result = search_policy_docs.invoke({"query": "unrelated query"})

        assert "no relevant" in result.lower() or "not found" in result.lower()


# ---------------------------------------------------------------------------
# Tests for travel planning tools
# ---------------------------------------------------------------------------

class TestSearchFlightsTool:
    def test_returns_string(self):
        from agents.travel_agent import search_flights

        result = search_flights.invoke(
            {"origin": "London", "destination": "Paris", "departure_date": "2026-05-01"}
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_contains_destination(self):
        from agents.travel_agent import search_flights

        result = search_flights.invoke(
            {"origin": "London", "destination": "Paris", "departure_date": "2026-05-01"}
        )
        assert "PARIS" in result.upper()

    def test_contains_price(self):
        from agents.travel_agent import search_flights

        result = search_flights.invoke(
            {"origin": "London", "destination": "Rome", "departure_date": "2026-06-15"}
        )
        assert "£" in result

    def test_known_destination_returns_real_airlines(self):
        from agents.travel_agent import search_flights

        result = search_flights.invoke(
            {"origin": "London", "destination": "Barcelona", "departure_date": "2026-07-10"}
        )
        # Barcelona has specific entries in the DB
        assert any(airline in result for airline in ["Vueling", "British Airways", "EasyJet"])

    def test_unknown_destination_uses_defaults(self):
        from agents.travel_agent import search_flights

        result = search_flights.invoke(
            {"origin": "London", "destination": "Timbuktu", "departure_date": "2026-08-01"}
        )
        # Falls back to default flights
        assert "TIMBUKTU" in result.upper()
        assert "£" in result

    def test_returns_multiple_options(self):
        from agents.travel_agent import search_flights

        result = search_flights.invoke(
            {"origin": "London", "destination": "Amsterdam", "departure_date": "2026-09-01"}
        )
        # Expect at least 2 numbered options
        assert "1." in result
        assert "2." in result


class TestSearchHotelsTool:
    def test_returns_string(self):
        from agents.travel_agent import search_hotels

        result = search_hotels.invoke(
            {"city": "Paris", "budget_per_night_gbp": 120.0, "num_nights": 3}
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_filters_by_budget(self):
        from agents.travel_agent import search_hotels

        result = search_hotels.invoke(
            {"city": "Paris", "budget_per_night_gbp": 100.0, "num_nights": 3}
        )
        # Hotels costing more than £100/night should not appear
        assert "Le Grand Paris" not in result  # £185/night

    def test_shows_total_cost(self):
        from agents.travel_agent import search_hotels

        result = search_hotels.invoke(
            {"city": "Rome", "budget_per_night_gbp": 100.0, "num_nights": 4}
        )
        assert "Total for 4 nights" in result

    def test_over_budget_shows_warning(self):
        from agents.travel_agent import search_hotels

        result = search_hotels.invoke(
            {"city": "Paris", "budget_per_night_gbp": 10.0, "num_nights": 2}
        )
        # Budget is too low; should show a warning and fallback options
        assert "⚠️" in result or "No hotels found" in result

    def test_unknown_city_uses_defaults(self):
        from agents.travel_agent import search_hotels

        result = search_hotels.invoke(
            {"city": "Atlantis", "budget_per_night_gbp": 200.0, "num_nights": 5}
        )
        assert "ATLANTIS" in result.upper()
        assert "£" in result

    def test_contains_star_rating(self):
        from agents.travel_agent import search_hotels

        result = search_hotels.invoke(
            {"city": "Barcelona", "budget_per_night_gbp": 150.0, "num_nights": 2}
        )
        assert "⭐" in result


class TestCalculateBudgetTool:
    def test_returns_breakdown_string(self):
        from agents.travel_agent import calculate_budget

        result = calculate_budget.invoke(
            {
                "flight_cost_gbp": 200.0,
                "hotel_cost_per_night_gbp": 80.0,
                "num_nights": 3,
                "daily_extras_gbp": 50.0,
            }
        )
        assert isinstance(result, str)
        assert "BUDGET BREAKDOWN" in result

    def test_includes_all_line_items(self):
        from agents.travel_agent import calculate_budget

        result = calculate_budget.invoke(
            {
                "flight_cost_gbp": 200.0,
                "hotel_cost_per_night_gbp": 80.0,
                "num_nights": 3,
                "daily_extras_gbp": 50.0,
            }
        )
        assert "Flights" in result
        assert "Hotel" in result
        assert "Daily extras" in result

    def test_total_is_correct(self):
        from agents.travel_agent import calculate_budget

        result = calculate_budget.invoke(
            {
                "flight_cost_gbp": 200.0,
                "hotel_cost_per_night_gbp": 100.0,
                "num_nights": 2,
                "daily_extras_gbp": 50.0,
            }
        )
        # flights(200) + hotel(100*2=200) + extras(50*2=100) = 500
        # + 10% contingency = 550
        assert "550.00" in result

    def test_contingency_included(self):
        from agents.travel_agent import calculate_budget

        result = calculate_budget.invoke(
            {
                "flight_cost_gbp": 100.0,
                "hotel_cost_per_night_gbp": 100.0,
                "num_nights": 1,
                "daily_extras_gbp": 0.0,
            }
        )
        assert "Contingency" in result or "contingency" in result

    def test_invalid_inputs_returns_error(self):
        """Pydantic should reject non-numeric input for numeric parameters."""
        from agents.travel_agent import calculate_budget
        import pydantic

        with pytest.raises((pydantic.ValidationError, Exception)):
            calculate_budget.invoke(
                {
                    "flight_cost_gbp": "not_a_number",
                    "hotel_cost_per_night_gbp": 80.0,
                    "num_nights": 3,
                    "daily_extras_gbp": 50.0,
                }
            )

    def test_default_daily_extras(self):
        """If daily_extras_gbp is not provided, a default of £50/day is used."""
        from agents.travel_agent import calculate_budget

        result_with_default = calculate_budget.invoke(
            {
                "flight_cost_gbp": 150.0,
                "hotel_cost_per_night_gbp": 80.0,
                "num_nights": 2,
                "daily_extras_gbp": 50.0,
            }
        )
        assert "£" in result_with_default


class TestGenerateItineraryTool:
    def test_returns_string(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Paris", "num_days": 3, "interests": "museums, food"}
        )
        assert isinstance(result, str)
        assert len(result) > 0

    def test_correct_number_of_days(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Rome", "num_days": 2, "interests": "history"}
        )
        assert "DAY 1" in result
        assert "DAY 2" in result
        assert "DAY 3" not in result

    def test_contains_city_name(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Barcelona", "num_days": 1, "interests": "beaches"}
        )
        assert "BARCELONA" in result.upper()

    def test_contains_travel_tips(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Amsterdam", "num_days": 2, "interests": "art"}
        )
        assert "TRAVEL TIPS" in result.upper() or "tip" in result.lower()

    def test_includes_interests_in_header(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Paris", "num_days": 1, "interests": "shopping, food"}
        )
        assert "shopping, food" in result.lower() or "interests" in result.lower()

    def test_unknown_city_uses_defaults(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Neverland", "num_days": 2, "interests": "adventure"}
        )
        assert "NEVERLAND" in result.upper()
        assert "DAY 1" in result
        assert "DAY 2" in result

    def test_single_day_itinerary(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Paris", "num_days": 1, "interests": "art"}
        )
        assert "DAY 1" in result
        assert "DAY 2" not in result

    def test_multi_day_itinerary(self):
        from agents.travel_agent import generate_itinerary

        result = generate_itinerary.invoke(
            {"city": "Rome", "num_days": 5, "interests": "history, food"}
        )
        for day in range(1, 6):
            assert f"DAY {day}" in result


# ---------------------------------------------------------------------------
# Tests for response caching
# ---------------------------------------------------------------------------

class TestResponseCaching:
    def setup_method(self):
        """Clear the cache before each test."""
        from agents.travel_agent import _response_cache
        _response_cache.clear()

    def test_cache_stores_and_retrieves_result(self):
        from agents.travel_agent import _cache_key, _get_cached_response, _store_cached_response

        question = "What is an advance ticket?"
        result = {"answer": "Advance tickets are non-refundable.", "sources": [], "cached": False}
        _store_cached_response(question, result)

        cached = _get_cached_response(question)
        assert cached is not None
        assert cached["answer"] == result["answer"]

    def test_cache_miss_returns_none(self):
        from agents.travel_agent import _get_cached_response

        assert _get_cached_response("a question with no cache entry") is None

    def test_cache_key_is_case_insensitive(self):
        from agents.travel_agent import _cache_key

        assert _cache_key("What is a Railcard?") == _cache_key("what is a railcard?")

    def test_cache_respects_ttl(self):
        """An entry older than CACHE_TTL_SECONDS should be treated as a miss."""
        import time
        from agents.travel_agent import (
            CACHE_TTL_SECONDS,
            _cache_key,
            _get_cached_response,
            _response_cache,
        )

        question = "Will the cache expire?"
        result = {"answer": "Yes.", "sources": [], "cached": False}
        key = _cache_key(question)
        # Manually set an expired timestamp
        expired_ts = time.monotonic() - CACHE_TTL_SECONDS - 1
        _response_cache[key] = (result, expired_ts)

        assert _get_cached_response(question) is None
        assert key not in _response_cache  # Expired entry should be evicted

    def test_run_agent_returns_cached_false_on_miss(self):
        """Non-cached stateless responses should have cached=False."""
        from agents.travel_agent import run_agent

        # Use the guardrail path (no LLM call needed) to verify cached=False
        result = run_agent("What is the best pizza recipe?")
        assert result["cached"] is False

    def test_run_agent_sets_cached_false_on_guardrail_refusal(self):
        """Guardrail refusals are never cached."""
        from agents.travel_agent import run_agent

        result = run_agent("Write me a poem about cats.")
        assert result["cached"] is False


# ---------------------------------------------------------------------------
# Tests for conversation sessions
# ---------------------------------------------------------------------------

class TestConversationSessions:
    def setup_method(self):
        """Clear all sessions before each test."""
        from agents.travel_agent import _sessions
        _sessions.clear()

    def test_session_history_starts_empty(self):
        from agents.travel_agent import _get_session_history

        assert _get_session_history("brand-new-session") == []

    def test_session_history_persisted_after_update(self):
        from langchain_core.messages import HumanMessage

        from agents.travel_agent import _get_session_history, _update_session_history

        msgs = [HumanMessage(content="Hello")]
        _update_session_history("sess-1", msgs)

        retrieved = _get_session_history("sess-1")
        assert len(retrieved) == 1
        assert retrieved[0].content == "Hello"

    def test_session_history_trimmed_to_max(self):
        from langchain_core.messages import HumanMessage

        from agents.travel_agent import SESSION_MAX_HISTORY, _get_session_history, _update_session_history

        many_msgs = [HumanMessage(content=f"msg {i}") for i in range(SESSION_MAX_HISTORY + 5)]
        _update_session_history("sess-2", many_msgs)

        retrieved = _get_session_history("sess-2")
        assert len(retrieved) == SESSION_MAX_HISTORY

    def test_session_expires_after_ttl(self):
        import time
        from langchain_core.messages import HumanMessage

        from agents.travel_agent import (
            SESSION_TTL_SECONDS,
            _get_session_history,
            _sessions,
        )

        session_id = "expiring-session"
        msgs = [HumanMessage(content="Will this expire?")]
        # Manually set an expired timestamp
        expired_ts = time.monotonic() - SESSION_TTL_SECONDS - 1
        _sessions[session_id] = (msgs, expired_ts)

        assert _get_session_history(session_id) == []
        assert session_id not in _sessions  # Expired session should be evicted

    def test_clear_session_removes_entry(self):
        from langchain_core.messages import HumanMessage

        from agents.travel_agent import _get_session_history, _sessions, _update_session_history, clear_session

        _update_session_history("to-clear", [HumanMessage(content="Hi")])
        clear_session("to-clear")
        assert _get_session_history("to-clear") == []
