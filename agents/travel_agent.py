"""LangGraph travel assistant with policy retrieval and planning tools."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import time
import uuid
from functools import lru_cache

import json
from datetime import datetime, timezone

from pathlib import Path
from typing import Annotated, Literal, Optional

from dotenv import load_dotenv
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import TypedDict

from rag.retriever import format_retrieved_context, retrieve_hybrid
from agents.travel_providers import (
    DemoFlightsProvider,
    DemoHotelsProvider,
    format_flights_response,
    format_hotels_response,
    generate_demo_itinerary,
    get_flights_provider,
)

load_dotenv()

logger = logging.getLogger(__name__)

_TICKET_RULES_FILE = Path(__file__).resolve().parent.parent / "data" / "trainline_policies" / "ticket_rules.json"
_DELAY_REPAY_POLICY_FILE = Path(__file__).resolve().parent.parent / "data" / "trainline_policies" / "delay_repay_policy.txt"
_AGENT_RUNS_JSONL = Path("logs/agent_runs.jsonl")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()
LLM_MODEL = os.getenv("LLM_MODEL", "gpt-4o-mini")
LLM_MAX_TOKENS = int(os.getenv("LLM_MAX_TOKENS", "1024"))
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0.0"))
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2")

CACHE_TTL_SECONDS = int(os.getenv("CACHE_TTL_SECONDS", "3600"))
SESSION_TTL_SECONDS = int(os.getenv("SESSION_TTL_SECONDS", "3600"))
SESSION_MAX_HISTORY = int(os.getenv("SESSION_MAX_HISTORY", "20"))

DEFAULT_FLIGHT_ORIGIN = os.getenv("TRAVEL_DEFAULT_ORIGIN", "London")
DEFAULT_FLIGHT_DESTINATION = os.getenv("TRAVEL_DEFAULT_DESTINATION", "Paris")
DEFAULT_HOTEL_CITY = os.getenv("TRAVEL_DEFAULT_HOTEL_CITY", "Paris")
DEFAULT_ITINERARY_CITY = os.getenv("TRAVEL_DEFAULT_ITINERARY_CITY", "Rome")
DEFAULT_ITINERARY_DAYS = int(os.getenv("TRAVEL_DEFAULT_ITINERARY_DAYS", "3"))
DEFAULT_HOTEL_BUDGET = float(os.getenv("TRAVEL_DEFAULT_HOTEL_BUDGET_GBP", "120"))
DEFAULT_BUDGET_DAYS = int(os.getenv("TRAVEL_DEFAULT_BUDGET_DAYS", "5"))
DEFAULT_BUDGET_FLIGHT_GBP = float(os.getenv("TRAVEL_DEFAULT_FLIGHT_COST_GBP", "150"))
DEFAULT_BUDGET_HOTEL_GBP = float(os.getenv("TRAVEL_DEFAULT_HOTEL_COST_GBP", "90"))
DEFAULT_BUDGET_DAILY_EXTRAS_GBP = float(os.getenv("TRAVEL_DEFAULT_DAILY_EXTRAS_GBP", "50"))

_response_cache: dict[str, tuple[dict, float]] = {}
_sessions: dict[str, tuple[list, float]] = {}

# Topics the agent is allowed to discuss (guardrail)
_ALLOWED_TOPICS = [
    # Train-specific
    "train", "ticket", "refund", "delay", "journey", "booking",
    "rail", "railcard", "fare", "seat", "season", "station",
    "compensation", "travel", "route", "change", "cancel",
    "platform", "departure", "arrival", "timetable", "schedule",
    "advance", "off-peak", "anytime", "first class",
    # General travel planning
    "flight", "flights", "fly", "airline", "airport",
    "hotel", "hotels", "accommodation", "hostel",
    "itinerary", "trip", "holiday", "vacation", "destination",
    "budget", "cost", "price", "plan", "days", "nights",
    "sightseeing", "attraction", "visit", "tour", "city",
]

_POLICY_KEYWORDS = {
    "refund", "refundable", "delay", "repay", "compensation", "ticket",
    "fare", "railcard", "off-peak", "advance", "anytime", "season",
    "first class", "cancel", "cancelled", "booking", "change", "policy",
    "rules", "cheapest", "price", "save money", "discount",
    "miss", "missed", "different train", "alternative", "next train",
}

_NON_TASK_KEYWORDS = {
    "poem", "poetry", "song", "joke", "story", "essay", "lyrics",
    "haiku", "rap", "riddle",
    "tell me something", "tell me about", "talk about",
    "teach me", "explain everything", "give me facts",
}

SYSTEM_PROMPT = """You are a helpful AI travel assistant.
Your role is to assist travellers with:
- Train ticket bookings, refunds, and Delay Repay compensation (Trainline-specific)
- Ticket types and fare conditions
- Journey planning and ticket changes
- Searching for flights between cities
- Finding hotels that fit a nightly budget
- Calculating full trip budget breakdowns
- Generating day-by-day travel itineraries

Guidelines:
1. For ANY question about refunds, delays, ticket rules, fare conditions,
    or Trainline policies you MUST call the tool `search_policy_docs`
    before answering.
    Never answer policy questions from memory. Always retrieve context first
    and cite the sources used.
2. For flight, hotel, budget, and itinerary questions, use the dedicated tools
   to gather information before answering.
3. If you don't have the requested information, say so clearly and suggest how
   the user can find it.
4. Keep answers concise but complete.
5. If a question is unrelated to travel, politely decline to answer it.
"""

class AgentState(TypedDict):
    messages: Annotated[list, add_messages]
    sources: list[str]


@tool
def search_policy_docs(query: str) -> str:
    """
    Search Trainline's policy knowledge base for information about refunds,
    delays, ticket types, fare conditions, and general travel help.

    Args:
        query: A natural language search query related to train travel policies.

    Returns:
        Relevant excerpts from Trainline policy documents with source citations.
    """
    docs = retrieve_hybrid(query)
    if not docs:
        return "No relevant policy documents found for this query."
    return format_retrieved_context(docs)


@tool
def check_ticket_rules(ticket_type: str) -> str:
    """
    Look up the specific rules for a given ticket type including refundability,
    flexibility, and exchange conditions.

    Args:
        ticket_type: The type of ticket to check, e.g. 'advance', 'off-peak',
                     'anytime', 'super off-peak', 'season'.

    Returns:
        A summary of rules for the specified ticket type.
    """
    ticket_type_lower = ticket_type.lower().strip()
    rules = _load_ticket_rules()

    # Fuzzy match
    for key, rule_text in rules.items():
        if key in ticket_type_lower or ticket_type_lower in key:
            return rule_text

    return (
        f"No specific rules found for ticket type: '{ticket_type}'.\n"
        "Available ticket types: Advance, Off-Peak, Super Off-Peak, Anytime, "
        "Season, First Class.\n"
        "Please use search_policy_docs for more detailed information."
    )


@lru_cache(maxsize=1)
def _load_ticket_rules() -> dict[str, str]:
    with _TICKET_RULES_FILE.open("r", encoding="utf-8") as handle:
        return json.load(handle)


@lru_cache(maxsize=1)
def _load_delay_repay_policy_text() -> str:
    with _DELAY_REPAY_POLICY_FILE.open("r", encoding="utf-8") as handle:
        return handle.read()


def _parse_delay_repay_bands(policy_text: str) -> list[tuple[int, Optional[int], str]]:
    bands: list[tuple[int, Optional[int], str]] = []
    for line in policy_text.splitlines():
        row = re.search(r"\|\s*(\d+)–(\d+)\s+minutes\s*\|\s*([^|]+?)\s*\|", line)
        if row:
            bands.append((int(row.group(1)), int(row.group(2)), row.group(3).strip()))
            continue
        row_120 = re.search(r"\|\s*(\d+)\s+minutes\s+or\s+more\s*\|\s*([^|]+?)\s*\|", line)
        if row_120:
            bands.append((int(row_120.group(1)), None, row_120.group(2).strip()))
    return bands


def _extract_claim_steps(policy_text: str) -> list[str]:
    steps = []
    for line in policy_text.splitlines():
        if re.match(r"Step\s+\d+:", line.strip()):
            steps.append(line.strip())
    return steps


@tool
def train_delay_explanation(delay_minutes: int) -> str:
    """
    Explain what Delay Repay compensation a passenger is entitled to based on
    how many minutes their train was delayed.

    Args:
        delay_minutes: The number of minutes the train was delayed.

    Returns:
        A clear explanation of the compensation entitlement.
    """
    try:
        delay = int(delay_minutes)
    except (ValueError, TypeError):
        return "Please provide the delay duration as a number of minutes (e.g. 30)."

    if delay < 15:
        return (
            f"A delay of {delay} minutes does not qualify for Delay Repay "
            "compensation. The minimum qualifying delay is 15 minutes."
        )

    policy_text = ""
    try:
        docs = retrieve_hybrid(
            f"Delay Repay compensation policy for {delay} minute train delay",
            top_k=4,
        )
        policy_text = "\n".join(doc.page_content for doc in docs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("delay_policy_retrieval_failed: %s", exc)

    if not policy_text.strip():
        policy_text = _load_delay_repay_policy_text()
    bands = _parse_delay_repay_bands(policy_text)
    compensation = ""
    tier = ""

    for lower, upper, amount in bands:
        if upper is None and delay >= lower:
            compensation = amount
            tier = f"Tier ({lower}+ minutes)"
            break
        if upper is not None and lower <= delay <= upper:
            compensation = amount
            tier = f"Tier ({lower}–{upper} minutes)"
            break

    if not compensation:
        fallback_text = _load_delay_repay_policy_text()
        fallback_bands = _parse_delay_repay_bands(fallback_text)
        for lower, upper, amount in fallback_bands:
            if upper is None and delay >= lower:
                compensation = amount
                tier = f"Tier ({lower}+ minutes)"
                break
            if upper is not None and lower <= delay <= upper:
                compensation = amount
                tier = f"Tier ({lower}–{upper} minutes)"
                break
        if not compensation:
            return (
                "Delay Repay policy data is unavailable right now. "
                "Please try again shortly."
            )
        policy_text = fallback_text

    claim_steps = _extract_claim_steps(policy_text)
    claim_text = "\n".join(claim_steps[:3]) if claim_steps else (
        "Step 1: Keep your ticket or screenshot of your e-ticket.\n"
        "Step 2: Submit your claim within 28 days via the Trainline app or website.\n"
        "Step 3: Compensation is paid by bank transfer, PayPal, or rail vouchers."
    )

    return (
        f"DELAY REPAY COMPENSATION ({tier}):\n"
        f"A delay of {delay} minutes entitles you to: {compensation}.\n\n"
        "How to claim:\n"
        f"{claim_text}\n\n"
        "Note: Season ticket holders receive a pro-rated daily compensation.\n"
        "Source: delay_repay_policy"
    )


@tool
def search_flights(origin: str, destination: str, departure_date: str) -> str:
    """
    Search for available flights between two cities on a given date.

    Args:
        origin: The departure city or airport code (e.g. 'London', 'LHR').
        destination: The arrival city or airport code (e.g. 'Paris', 'CDG').
        departure_date: The travel date in any human-readable format.

    Returns:
        A formatted list of available flights with schedules and prices.
    """
    provider, mode_label, fallback_reason = get_flights_provider()
    try:
        options = provider.search(origin=origin, destination=destination, departure_date=departure_date)
    except Exception as exc:  # noqa: BLE001
        logger.warning("live_flights_provider_error: %s", exc)
        demo_provider = DemoFlightsProvider()
        options = demo_provider.search(origin=origin, destination=destination, departure_date=departure_date)
        mode_label = "demo"
        fallback_reason = "Live provider failed"

    return format_flights_response(
        origin=origin,
        destination=destination,
        departure_date=departure_date,
        options=options,
        mode_label=mode_label,
        fallback_reason=fallback_reason,
    )


@tool
def search_hotels(city: str, budget_per_night_gbp: float, num_nights: int) -> str:
    """
    Search for hotels in a city that fit within a nightly budget.

    Args:
        city: The destination city (e.g. 'Paris', 'Rome').
        budget_per_night_gbp: Maximum nightly rate in GBP.
        num_nights: Number of nights the stay will last.

    Returns:
        A formatted list of hotel options with prices, ratings, and amenities.
    """
    provider = DemoHotelsProvider()
    options = provider.search(city=city)
    return format_hotels_response(
        city=city,
        budget_per_night_gbp=budget_per_night_gbp,
        num_nights=num_nights,
        options=options,
    )


@tool
def calculate_budget(
    flight_cost_gbp: float,
    hotel_cost_per_night_gbp: float,
    num_nights: int,
    daily_extras_gbp: float = 50.0,
) -> str:
    """
    Calculate the total estimated budget for a trip.

    Args:
        flight_cost_gbp: Total cost of flights in GBP (return trip).
        hotel_cost_per_night_gbp: Nightly hotel cost in GBP.
        num_nights: Number of nights staying.
        daily_extras_gbp: Daily spending on food, transport & activities
                          (default: £50/day).

    Returns:
        A detailed budget breakdown with totals and a 10% contingency buffer.
    """
    try:
        flights = float(flight_cost_gbp)
        hotel_per_night = float(hotel_cost_per_night_gbp)
        nights = int(num_nights)
        extras_per_day = float(daily_extras_gbp)
    except (ValueError, TypeError):
        return "Error: please provide valid numerical values for all budget inputs."

    hotel_total = hotel_per_night * nights
    extras_total = extras_per_day * nights
    grand_total = flights + hotel_total + extras_total
    contingency = grand_total * 0.1

    return (
        f"BUDGET BREAKDOWN:\n"
        f"{'─' * 40}\n"
        f"  Flights (return):          £{flights:>8.2f}\n"
        f"  Hotel ({nights} nights × £{hotel_per_night:.0f}/night): £{hotel_total:>8.2f}\n"
        f"  Daily extras ({nights} days × £{extras_per_day:.0f}/day): £{extras_total:>8.2f}\n"
        f"{'─' * 40}\n"
        f"  Subtotal:                  £{grand_total:>8.2f}\n"
        f"  Contingency (10%):         £{contingency:>8.2f}\n"
        f"{'─' * 40}\n"
        f"  TOTAL (inc. contingency):  £{grand_total + contingency:>8.2f}"
    )


@tool
def generate_itinerary(city: str, num_days: int, interests: str = "sightseeing") -> str:
    """
    Generate a day-by-day travel itinerary for a destination city.

    Args:
        city: The destination city (e.g. 'Paris', 'Rome', 'Barcelona').
        num_days: Number of days for the trip (1–30).
        interests: Comma-separated traveller interests such as 'museums, food,
                   shopping, beaches, history'.

    Returns:
        A structured day-by-day itinerary with morning, afternoon, and evening
        suggestions plus travel tips.
    """
    return generate_demo_itinerary(city=city, num_days=num_days, interests=interests)


# ---------------------------------------------------------------------------
# Guardrail helper
# ---------------------------------------------------------------------------

def _is_travel_related(question: str) -> bool:
    """Return True if *question* appears to be about train travel."""
    q_lower = question.lower()
    return any(topic in q_lower for topic in _ALLOWED_TOPICS)


def _is_policy_question(question: str) -> bool:
    """Return True for train policy/rules/pricing/refund style questions."""
    q_lower = question.lower()
    return any(keyword in q_lower for keyword in _POLICY_KEYWORDS)


def _is_non_task_prompt(question: str) -> bool:
    """Return True when prompt is creative/chatty rather than assistant task."""
    q_lower = question.lower()
    for keyword in _NON_TASK_KEYWORDS:
        if " " in keyword:
            if keyword in q_lower:
                return True
        else:
            if re.search(r"\b" + re.escape(keyword) + r"\b", q_lower):
                return True
    return False


def _extract_ticket_type(question: str) -> Optional[str]:
    """Extract a known ticket type from question text when present."""
    q_lower = question.lower()
    for ticket_type in [
        "super off-peak",
        "off-peak",
        "advance",
        "anytime",
        "season",
        "first class",
    ]:
        if ticket_type in q_lower:
            return ticket_type
    return None


def _extract_delay_minutes(question: str) -> Optional[int]:
    """Extract a delay duration from a question in minutes or hours."""
    q_lower = question.lower()

    hours_match = re.search(r"(\d+)\s*(hour|hours|hr|hrs)", q_lower)
    if hours_match:
        return int(hours_match.group(1)) * 60

    minutes_match = re.search(r"(\d+)\s*(minute|minutes|min|mins)", q_lower)
    if minutes_match:
        return int(minutes_match.group(1))

    return None


def _extract_route(question: str) -> tuple[Optional[str], Optional[str]]:
    """Extract origin/destination from phrases like 'from X to Y'."""
    q_lower = question.lower()
    match = re.search(r"from\s+([a-zA-Z\s]+?)\s+to\s+([a-zA-Z\s]+?)(?:\s|$)", q_lower)
    if not match:
        return None, None
    origin = match.group(1).strip().title()
    destination = match.group(2).strip().title()
    return origin, destination


def _extract_city(question: str) -> Optional[str]:
    """Extract a destination city from common phrases."""
    q_lower = question.lower().strip()
    q_lower = re.sub(r"[?!.]+$", "", q_lower)

    # Match "to/in/for <city>" but stop at known noise words that follow a city name.
    _CITY_STOP = r"(?:\s+(?:for|with|by|near|via|on|and|or|but|if|when|to|in|a|an|the|trip|travel|plan|day|days|night|nights|per|under|over|lover|lovers|visitor|visitors|beginner|beginners|tourist|tourists|first|time|budget|cheap|luxury|itinerary)\b|$)"
    patterns = [
        r"\bto\s+([a-zA-Z][a-zA-Z\s-]{1,30}?)" + _CITY_STOP,
        r"\bin\s+([a-zA-Z][a-zA-Z\s-]{1,30}?)" + _CITY_STOP,
        r"\bvisit(?:ing)?\s+([a-zA-Z][a-zA-Z\s-]{1,30}?)" + _CITY_STOP,
        r"\btrip\s+to\s+([a-zA-Z][a-zA-Z\s-]{1,30}?)" + _CITY_STOP,
        # "a London itinerary", "a London trip"
        r"\ba\s+([a-zA-Z][a-zA-Z\s-]{1,30}?)\s+(?:itinerary|trip|tour)\b",
    ]
    for pattern in patterns:
        match = re.search(pattern, q_lower)
        if not match:
            continue
        candidate = match.group(1).strip()
        candidate = re.sub(r"\b(day|days|night|nights|trip|travel|plan|a|an|the|to|in|for)\b", " ", candidate)
        candidate = re.sub(r"\s+", " ", candidate).strip(" -")
        if candidate and len(candidate.split()) <= 3:
            return candidate.title()

    # Final fallback: take last alphabetic token sequence.
    tail = re.findall(r"([a-zA-Z][a-zA-Z\s-]{1,30})", q_lower)
    if tail:
        candidate = tail[-1].strip()
        if candidate and len(candidate.split()) <= 3:
            return candidate.title()
    return None


def _extract_trip_days(question: str, default_days: int = DEFAULT_ITINERARY_DAYS) -> int:
    """Extract trip duration from common phrasings like '2 day' or 'for 3 days'."""
    q_lower = question.lower()
    match = re.search(r"(\d+)\s*(day|days|night|nights)", q_lower)
    if match:
        try:
            days = int(match.group(1))
            return max(1, min(days, 14))
        except (TypeError, ValueError):
            return default_days
    return default_days


def _extract_interests(question: str, default: str = "sightseeing") -> str:
    """Infer itinerary interests from question keywords."""
    q_lower = question.lower()
    interests: list[str] = []

    def has_any_keywords(keywords: list[str]) -> bool:
        for keyword in keywords:
            if " " in keyword:
                if keyword in q_lower:
                    return True
            else:
                if re.search(r"\b" + re.escape(keyword) + r"\b", q_lower):
                    return True
        return False

    if has_any_keywords(["museum", "museums", "art", "gallery"]):
        interests.append("museums")
    if has_any_keywords(["food", "restaurant", "eat", "dining", "cafe"]):
        interests.append("food")
    if has_any_keywords(["history", "historic", "cathedral", "castle"]):
        interests.append("history")
    if has_any_keywords(["nightlife", "bar", "club", "night"]):
        interests.append("nightlife")
    if has_any_keywords(["shopping", "shop", "market"]):
        interests.append("shopping")
    if has_any_keywords(["beach", "coast", "seaside"]):
        interests.append("beaches")

    if not interests:
        return default
    return ", ".join(interests)


def _extract_sources_from_context(context: str) -> list[str]:
    """Extract unique source names from formatted retrieval context."""
    found = re.findall(r"\[Source\s+\d+:\s*([^\]]+)\]", context or "")
    unique: list[str] = []
    seen: set[str] = set()
    for item in found:
        name = item.strip()
        if name and name not in seen:
            seen.add(name)
            unique.append(name)
    return unique


def _summarize_policy_context(question: str, context: str, max_sentences: int = 3) -> str:
    """Return a concise answer-style summary from retrieved policy context."""
    if not context:
        return ""

    # Remove retrieval wrappers and separators before sentence scoring.
    cleaned_lines: list[str] = []
    for raw_line in context.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("[Source") or line in {"---", "===", "=== ACCOUNT AND PAYMENTS ==="}:
            continue
        if line.startswith("Q:"):
            continue
        if line.startswith("A:"):
            line = line[2:].strip()
        cleaned_lines.append(line)

    cleaned_text = " ".join(cleaned_lines)
    if not cleaned_text:
        return ""

    sentences = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", cleaned_text)
        if s.strip()
    ]
    if not sentences:
        return ""

    q_tokens = {
        t for t in re.findall(r"\b[a-z0-9]{3,}\b", question.lower())
        if t not in {"what", "when", "where", "which", "with", "from", "your", "about", "does"}
    }

    scored: list[tuple[int, str]] = []
    for sentence in sentences:
        s_tokens = set(re.findall(r"\b[a-z0-9]{3,}\b", sentence.lower()))
        score = len(q_tokens & s_tokens)
        scored.append((score, sentence))

    scored.sort(key=lambda x: x[0], reverse=True)
    selected: list[str] = []
    seen_sentences: set[str] = set()
    for score, sentence in scored:
        if sentence in seen_sentences:
            continue
        if score == 0 and selected:
            continue
        selected.append(sentence)
        seen_sentences.add(sentence)
        if len(selected) >= max_sentences:
            break

    if not selected:
        selected = sentences[:max_sentences]

    return " ".join(selected)


def _run_structured_tool_path(question: str) -> Optional[dict]:
    """Handle high-confidence intents with deterministic tool routing."""
    q_lower = question.lower()

    if "flight" in q_lower:
        origin, destination = _extract_route(question)
        origin = origin or DEFAULT_FLIGHT_ORIGIN
        destination = destination or DEFAULT_FLIGHT_DESTINATION
        flights = search_flights.invoke(
            {
                "origin": origin,
                "destination": destination,
                "departure_date": "tomorrow",
            }
        )
        return {
            "answer": flights,
            "sources": [],
            "tools_used": ["search_flights"],
            "cached": False,
            "confidence": 0.9,
        }

    if "hotel" in q_lower:
        city = _extract_city(question) or DEFAULT_HOTEL_CITY
        budget_match = re.search(r"£\s*(\d+)", q_lower)
        budget = float(budget_match.group(1)) if budget_match else DEFAULT_HOTEL_BUDGET
        hotels = search_hotels.invoke(
            {
                "city": city,
                "budget_per_night_gbp": budget,
                "num_nights": 3,
            }
        )
        return {
            "answer": hotels,
            "sources": [],
            "tools_used": ["search_hotels"],
            "cached": False,
            "confidence": 0.9,
        }

    if "itinerary" in q_lower:
        days_match = re.search(r"(\d+)\s*(day|days)", q_lower)
        days = int(days_match.group(1)) if days_match else DEFAULT_ITINERARY_DAYS
        city = _extract_city(question) or DEFAULT_ITINERARY_CITY
        interests = _extract_interests(question)
        itinerary = generate_itinerary.invoke(
            {
                "city": city,
                "num_days": days,
                "interests": interests,
            }
        )
        return {
            "answer": itinerary,
            "sources": [],
            "tools_used": ["generate_itinerary"],
            "cached": False,
            "confidence": 0.9,
        }

    if "plan" in q_lower and ("trip" in q_lower or "travel" in q_lower):
        days = _extract_trip_days(question)
        city = _extract_city(question) or DEFAULT_ITINERARY_CITY
        interests = _extract_interests(question)
        itinerary = generate_itinerary.invoke(
            {
                "city": city,
                "num_days": days,
                "interests": interests,
            }
        )
        return {
            "answer": itinerary,
            "sources": [],
            "tools_used": ["generate_itinerary"],
            "cached": False,
            "confidence": 0.9,
        }

    if (
        "must-see attractions" in q_lower
        or "what should i see" in q_lower
        or "hours in" in q_lower
    ):
        city = _extract_city(question)
        if city is None:
            city_match = re.search(r"\bin\s+([a-zA-Z]+)\b", q_lower)
            city = city_match.group(1).title() if city_match else DEFAULT_ITINERARY_CITY

        hours_match = re.search(r"(\d+)\s*(hour|hours|hr|hrs)", q_lower)
        days = 2
        if hours_match:
            try:
                hours = int(hours_match.group(1))
                days = 1 if hours <= 10 else 2
            except (TypeError, ValueError):
                days = 2

        interests = _extract_interests(question)

        itinerary = generate_itinerary.invoke(
            {
                "city": city,
                "num_days": days,
                "interests": interests,
            }
        )
        return {
            "answer": itinerary,
            "sources": [],
            "tools_used": ["generate_itinerary"],
            "cached": False,
            "confidence": 0.85,
        }

    if "budget" in q_lower and ("trip" in q_lower or "travel" in q_lower):
        days_match = re.search(r"(\d+)\s*(day|days)", q_lower)
        days = int(days_match.group(1)) if days_match else DEFAULT_BUDGET_DAYS
        breakdown = calculate_budget.invoke(
            {
                "flight_cost_gbp": DEFAULT_BUDGET_FLIGHT_GBP,
                "hotel_cost_per_night_gbp": DEFAULT_BUDGET_HOTEL_GBP,
                "num_nights": days,
                "daily_extras_gbp": DEFAULT_BUDGET_DAILY_EXTRAS_GBP,
            }
        )
        return {
            "answer": breakdown,
            "sources": [],
            "tools_used": ["calculate_budget"],
            "cached": False,
            "confidence": 0.9,
        }

    if _is_policy_question(question):
        tools_used: list[str] = []
        answer_parts: list[str] = []
        sources: list[str] = []
        policy_context = ""

        try:
            policy_context = search_policy_docs.invoke({"query": question})
            tools_used.append("search_policy_docs")
            summarized = _summarize_policy_context(question, policy_context)
            if summarized:
                answer_parts.append(summarized)
            sources.extend(_extract_sources_from_context(policy_context))
        except Exception as exc:  # noqa: BLE001
            logger.warning("policy_search_failed: %s", exc)

        # Add deterministic policy tools when signals are explicit.
        ticket_type = _extract_ticket_type(question)
        if ticket_type is not None:
            answer_parts.append(check_ticket_rules.invoke({"ticket_type": ticket_type}))
            tools_used.append("check_ticket_rules")

        delay_minutes = _extract_delay_minutes(question)
        if delay_minutes is not None and "delay" in q_lower:
            answer_parts.append(train_delay_explanation.invoke({"delay_minutes": delay_minutes}))
            tools_used.append("train_delay_explanation")

        if "refund" in q_lower or "cancel" in q_lower:
            sources.append("refund_policy")
        if "delay" in q_lower or "repay" in q_lower or "compensation" in q_lower:
            sources.append("delay_repay_policy")
        if any(word in q_lower for word in ["ticket", "fare", "off-peak", "advance", "anytime", "railcard", "cheapest", "price"]):
            sources.append("fare_conditions")
        if "help" in q_lower:
            sources.append("help_center")

        merged = "\n\n".join(part for part in answer_parts if part)
        if not merged:
            merged = (
                "I could not access policy documents right now. "
                "Please rebuild the vector store using `python -m ingestion.embed_documents` "
                "and try again."
            )
        elif not merged.lower().startswith("based on"):
            merged = f"Based on Trainline policy documents: {merged}"
        dedup_sources: list[str] = []
        seen: set[str] = set()
        for source in sources:
            if source not in seen:
                seen.add(source)
                dedup_sources.append(source)

        return {
            "answer": merged,
            "sources": dedup_sources,
            "tools_used": tools_used,
            "cached": False,
            "confidence": 0.85,
        }

    return None


TOOLS = [
    search_policy_docs,
    check_ticket_rules,
    train_delay_explanation,
    search_flights,
    search_hotels,
    calculate_budget,
    generate_itinerary,
]


def _build_llm():
    """Build the LLM based on the configured provider.

    Supports:
        - ``openai``  (default): requires ``OPENAI_API_KEY``
        - ``ollama``: runs locally via Ollama — no API key needed
    """
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama
        logger.info(f"LLM provider: ollama | model: {OLLAMA_MODEL}")
        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=LLM_TEMPERATURE,
            num_predict=LLM_MAX_TOKENS,
        )
    logger.info(f"LLM provider: openai | model: {LLM_MODEL}")
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )


def _build_agent_graph() -> StateGraph:
    """Build and compile the LangGraph agent state machine."""
    llm = _build_llm()
    llm_with_tools = llm.bind_tools(TOOLS)
    tool_node = ToolNode(TOOLS)

    def agent_node(state: AgentState) -> AgentState:
        """Invoke the LLM with the current message history and tools."""
        messages = state["messages"]

        # Inject system prompt if not already present
        if not messages or not isinstance(messages[0], SystemMessage):
            messages = [SystemMessage(content=SYSTEM_PROMPT)] + list(messages)

        response = llm_with_tools.invoke(messages)
        return {"messages": [response], "sources": state.get("sources", [])}

    def should_continue(state: AgentState) -> Literal["tools", "__end__"]:
        """Route to tools if the LLM requested a tool call, otherwise end."""
        last_message = state["messages"][-1]
        if isinstance(last_message, AIMessage) and last_message.tool_calls:
            return "tools"
        return END

    graph = StateGraph(AgentState)
    graph.add_node("agent", agent_node)
    graph.add_node("tools", tool_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"tools": "tools", END: END})
    graph.add_edge("tools", "agent")

    return graph.compile()


_agent_graph = None


def _get_agent_graph():
    global _agent_graph
    if _agent_graph is None:
        _agent_graph = _build_agent_graph()
    return _agent_graph


def _cache_key(question: str) -> str:
    """Return a stable hash key for *question* (normalised to lower-case)."""
    return hashlib.sha256(question.strip().lower().encode()).hexdigest()


def _get_cached_response(question: str) -> Optional[dict]:
    """Return a cached agent response for *question*, or ``None`` if stale/absent."""
    key = _cache_key(question)
    entry = _response_cache.get(key)
    if entry is None:
        return None
    result, ts = entry
    if time.monotonic() - ts > CACHE_TTL_SECONDS:
        del _response_cache[key]
        return None
    logger.debug("Cache hit for question: %r", question[:80])
    return result


def _store_cached_response(question: str, result: dict) -> None:
    """Store *result* in the response cache for *question*."""
    key = _cache_key(question)
    _response_cache[key] = (result, time.monotonic())


def _get_session_history(session_id: str) -> list:
    """
    Return the message history for *session_id*, evicting the session if it
    has expired.  Returns an empty list for unknown or expired sessions.
    """
    entry = _sessions.get(session_id)
    if entry is None:
        return []
    history, ts = entry
    if time.monotonic() - ts > SESSION_TTL_SECONDS:
        del _sessions[session_id]
        return []
    return history


def _update_session_history(session_id: str, messages: list) -> None:
    """Persist *messages* for *session_id*, keeping at most SESSION_MAX_HISTORY items."""
    trimmed = messages[-SESSION_MAX_HISTORY:]
    _sessions[session_id] = (trimmed, time.monotonic())


def clear_session(session_id: str) -> None:
    """Remove the conversation history for *session_id*."""
    _sessions.pop(session_id, None)


def clear_response_cache() -> None:
    """Clear all cached single-turn responses."""
    _response_cache.clear()

def _log_agent_run(
    trace_id: str,
    question: str,
    answer: str,
    sources: list[str],
    tools_used: list,
    latency_ms: float,
    cached: bool,
    model: str,
    answer_quality: float,
    retrieval_quality: float,
    hallucination_rate: float,
    confidence: float,
    session_id: Optional[str],
):
    """Append a record of the agent run to logs/agent_runs.jsonl."""

    record = {
        "trace_id": trace_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": question,
        "answer_preview": (answer or "")[:400],
        "sources": sources,
        "tools_used": tools_used,
        "model": model,
        "latency_ms": latency_ms,
        "cached": cached,
        "session_id": session_id,
        "evaluation": {
            "answer_quality": round(answer_quality, 3),
            "retrieval_quality": round(retrieval_quality, 3),
            "hallucination_rate": hallucination_rate,
            "confidence": round(confidence, 3),
        }
    }

    try:
        _AGENT_RUNS_JSONL.parent.mkdir(exist_ok=True)
        with _AGENT_RUNS_JSONL.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    except Exception as exc:
        logger.warning("Failed to write agent log: %s", exc)

def run_agent(question: str, session_id: Optional[str] = None) -> dict:
    """
    Run the travel assistant agent on *question* and return a structured result.

    Parameters
    ----------
    question:
        The user's natural-language travel question.
    session_id:
        Optional identifier for a multi-turn conversation session.  When
        provided, the agent receives the full conversation history so it can
        answer follow-up questions correctly.  The session is stored in memory
        with a TTL of ``SESSION_TTL_SECONDS`` (default: 3600 s).

    Returns
    -------
    dict with keys:
        ``answer``      – the agent's textual answer (str)
        ``sources``     – list of source document names referenced (list[str])
        ``cached``      – ``True`` if the answer was served from the response
                          cache (only set for non-session requests)
    """
    start_time = time.time()
    trace_id = uuid.uuid4().hex

    if not question or not question.strip():
        return {
            "answer": "Please provide a question about your train travel.",
            "sources": [],
            "cached": False,
        }

    if not _is_travel_related(question):
        return {
            "answer": (
                "I'm sorry, I can only help with train travel questions. "
                "Please ask me about tickets, refunds, delays, bookings, "
                "or journey planning."
            ),
            "sources": [],
            "cached": False,
        }

    if _is_non_task_prompt(question):
        return {
            "answer": (
                "I'm sorry, I can only help with practical travel assistance "
                "such as tickets, refunds, delays, bookings, and journey planning."
            ),
            "sources": [],
            "cached": False,
        }

    if not session_id:
        cached = _get_cached_response(question)
        if cached is not None:
            return {**cached, "cached": True}

    structured = _run_structured_tool_path(question)
    if structured is not None:
        result = {
            "answer": structured["answer"],
            "sources": structured.get("sources", []),
            "confidence": structured.get("confidence", 0.8),
            "cached": False,
        }

        latency_ms = (time.time() - start_time) * 1000
        _log_agent_run(
            trace_id=trace_id,
            question=question,
            answer=result["answer"],
            sources=result.get("sources", []),
            tools_used=structured.get("tools_used", []),
            latency_ms=latency_ms,
            cached=False,
            model=OLLAMA_MODEL if LLM_PROVIDER == "ollama" else LLM_MODEL,
            answer_quality=min(len(result["answer"]) / 200, 1.0),
            retrieval_quality=min(len(result["sources"]) / 4, 1.0),
            hallucination_rate=1 if result["answer"] and not result["sources"] else 0,
            confidence=result["confidence"],
            session_id=session_id,
        )

        if session_id:
            history = _get_session_history(session_id)
            new_human_msg = HumanMessage(content=question)
            ai_msg = AIMessage(content=result["answer"])
            _update_session_history(session_id, history + [new_human_msg, ai_msg])
        else:
            _store_cached_response(question, result)

        return result

    if session_id:
        history = _get_session_history(session_id)
    else:
        history = []

    # Vague single-word or two-word queries with no structured route → clarify
    # rather than sending to the LLM where a crash is possible.
    if len(question.strip().split()) <= 2:
        return {
            "answer": (
                "Could you be more specific? For example: "
                "'Can I refund my advance ticket?' or 'Plan a 3 day trip to Paris'."
            ),
            "sources": [],
            "cached": False,
        }

    new_human_msg = HumanMessage(content=question)
    initial_messages = history + [new_human_msg]

    graph = _get_agent_graph()
    initial_state: AgentState = {
        "messages": initial_messages,
        "sources": [],
    }

    final_state = graph.invoke(initial_state)

    messages = final_state["messages"]

    answer = ""
    sources: list[str] = []
    for msg in reversed(messages):
        if isinstance(msg, AIMessage) and not msg.tool_calls:
            answer = msg.content
            break

    for msg in messages:
        if isinstance(msg, ToolMessage):
            found = re.findall(r"\[Source \d+: ([^\]]+)\]", msg.content)
            sources.extend(found)

    seen: set[str] = set()
    unique_sources: list[str] = []
    for src in sources:
        if src not in seen:
            seen.add(src)
            unique_sources.append(src)

    tools_used = []
    for msg in messages:
        if isinstance(msg, ToolMessage):
            tools_used.append(msg.name)

    if "check_ticket_rules" in tools_used and "fare_conditions" not in unique_sources:
        unique_sources.append("fare_conditions")
    if "train_delay_explanation" in tools_used and "delay_repay_policy" not in unique_sources:
        unique_sources.append("delay_repay_policy")

    answer_quality = min(len(answer) / 200, 1.0)
    expected_sources = 4
    retrieval_quality = min(len(unique_sources) / expected_sources, 1.0)
    hallucination_rate = 1 if answer and not unique_sources else 0

    confidence = round(
        (answer_quality * 0.4)
        + (retrieval_quality * 0.4)
        + ((1 - hallucination_rate) * 0.2),
        3,
    )

    latency_ms = (time.time() - start_time) * 1000

    _log_agent_run(
        trace_id=trace_id,
        question=question,
        answer=answer,
        sources=unique_sources,
        tools_used=tools_used,
        latency_ms=latency_ms,
        cached=False,
        model=OLLAMA_MODEL if LLM_PROVIDER == "ollama" else LLM_MODEL,
        answer_quality=answer_quality,
        retrieval_quality=retrieval_quality,
        hallucination_rate=hallucination_rate,
        confidence=confidence,
        session_id=session_id,
    )

    if confidence < 0.5:
        answer += (
            "\n\n⚠️ Note: I may not be fully confident in this answer. "
            "Please verify with official Trainline support."
        )

    result = {"answer": answer, "sources": unique_sources, "confidence": confidence, "cached": False}

    if session_id:
        ai_msg = AIMessage(content=answer)
        updated_history = history + [new_human_msg, ai_msg]
        _update_session_history(session_id, updated_history)
    else:
        _store_cached_response(question, result)

    return result


