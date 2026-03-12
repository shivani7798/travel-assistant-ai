"""Flight provider abstractions for demo and live travel data modes."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import httpx


@dataclass
class FlightOption:
    airline: str
    flight: str
    depart: str
    arrive: str
    duration: str
    price_gbp: Optional[float] = None


@dataclass
class HotelOption:
    name: str
    stars: int
    price: float
    area: str
    amenities: str


class BaseFlightsProvider:
    def search(self, origin: str, destination: str, departure_date: str) -> list[FlightOption]:
        raise NotImplementedError


class DemoFlightsProvider(BaseFlightsProvider):
    """Static flights used for deterministic demo/testing behavior."""

    _demo_file = Path(__file__).resolve().parent.parent / "data" / "travel_demo" / "flights.json"

    def _load_demo_data(self) -> tuple[dict[str, list[dict]], list[dict]]:
        with self._demo_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload.get("cities", {}), payload.get("default", [])

    @staticmethod
    def _to_option(row: dict) -> FlightOption:
        return FlightOption(
            airline=row.get("airline", "Unknown Airline"),
            flight=row.get("flight", "N/A"),
            depart=row.get("depart", "N/A"),
            arrive=row.get("arrive", "N/A"),
            duration=row.get("duration", "N/A"),
            price_gbp=row.get("price_gbp"),
        )

    def search(self, origin: str, destination: str, departure_date: str) -> list[FlightOption]:
        dest = destination.strip().title()
        cities, defaults = self._load_demo_data()
        rows = cities.get(dest, defaults)
        return [self._to_option(row) for row in rows]


class AviationstackFlightsProvider(BaseFlightsProvider):
    """Live flights from Aviationstack when configured by environment."""

    _city_to_iata = {
        "London": "LHR",
        "Paris": "CDG",
        "Rome": "FCO",
        "Barcelona": "BCN",
        "Amsterdam": "AMS",
        "Manchester": "MAN",
    }

    def __init__(self, api_key: str, timeout_seconds: float = 8.0) -> None:
        self.api_key = api_key
        self.timeout_seconds = timeout_seconds

    def search(self, origin: str, destination: str, departure_date: str) -> list[FlightOption]:
        origin_iata = self._city_to_iata.get(origin.strip().title(), origin.strip().upper())
        dest_iata = self._city_to_iata.get(destination.strip().title(), destination.strip().upper())

        params = {
            "access_key": self.api_key,
            "dep_iata": origin_iata,
            "arr_iata": dest_iata,
            "flight_date": departure_date,
            "limit": 5,
        }

        with httpx.Client(timeout=self.timeout_seconds) as client:
            response = client.get("http://api.aviationstack.com/v1/flights", params=params)
            response.raise_for_status()
            payload = response.json()

        rows = payload.get("data") or []
        options: list[FlightOption] = []
        for row in rows:
            airline_name = ((row.get("airline") or {}).get("name") or "Unknown Airline").strip()
            flight_num = ((row.get("flight") or {}).get("iata") or "N/A").strip()
            dep_time = ((row.get("departure") or {}).get("scheduled") or "N/A")
            arr_time = ((row.get("arrival") or {}).get("scheduled") or "N/A")
            dep_short = dep_time[11:16] if len(dep_time) >= 16 else "N/A"
            arr_short = arr_time[11:16] if len(arr_time) >= 16 else "N/A"

            options.append(
                FlightOption(
                    airline=airline_name,
                    flight=flight_num,
                    depart=dep_short,
                    arrive=arr_short,
                    duration="N/A",
                    price_gbp=None,
                )
            )

        return options


def get_flights_provider() -> tuple[BaseFlightsProvider, str, Optional[str]]:
    """
    Pick configured flights provider.

    Returns a tuple: (provider, mode_label, fallback_reason)
    """
    mode = os.getenv("TRAVEL_FLIGHTS_MODE", "demo").strip().lower()
    if mode == "live":
        api_key = os.getenv("AVIATIONSTACK_API_KEY", "").strip()
        if api_key:
            return AviationstackFlightsProvider(api_key=api_key), "live", None
        return DemoFlightsProvider(), "demo", "Live mode requested but AVIATIONSTACK_API_KEY is missing"

    return DemoFlightsProvider(), "demo", None


def format_flights_response(
    origin: str,
    destination: str,
    departure_date: str,
    options: list[FlightOption],
    mode_label: str,
    fallback_reason: Optional[str] = None,
) -> str:
    dest = destination.strip().title()
    orig = origin.strip().title()

    lines = [
        f"FLIGHTS FROM {orig.upper()} TO {dest.upper()} ON {departure_date}:",
        f"Mode: {mode_label.upper()}",
        "",
    ]

    if not options:
        lines.append("No flights were returned by the selected provider.")
    for i, option in enumerate(options, 1):
        lines.append(
            f"{i}. {option.airline} ({option.flight})\n"
            f"   Departs: {option.depart}  Arrives: {option.arrive}  Duration: {option.duration}"
        )
        if option.price_gbp is None:
            lines.append("   Price: Not available from provider")
        else:
            lines.append(f"   Price: £{option.price_gbp:.0f} per person (one-way)")
        lines.append("")

    if fallback_reason:
        lines.append(f"Note: {fallback_reason}. Falling back to demo flight estimates.")
    lines.append("Tip: Book early for the best fares. Prices are indicative estimates unless live fares are available.")
    return "\n".join(lines)


class DemoHotelsProvider:
    _demo_file = Path(__file__).resolve().parent.parent / "data" / "travel_demo" / "hotels.json"

    def _load_demo_data(self) -> tuple[dict[str, list[dict]], list[dict]]:
        with self._demo_file.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return payload.get("cities", {}), payload.get("default_template", [])

    @staticmethod
    def _to_option(row: dict, city_title: str) -> HotelOption:
        return HotelOption(
            name=str(row.get("name", "Hotel")).format(city=city_title),
            stars=int(row.get("stars", 3)),
            price=float(row.get("price", 100)),
            area=row.get("area", "City Centre"),
            amenities=row.get("amenities", "WiFi"),
        )

    def search(self, city: str) -> list[HotelOption]:
        city_title = city.strip().title()
        cities, default_template = self._load_demo_data()
        rows = cities.get(city_title, default_template)
        return [self._to_option(row, city_title) for row in rows]


def format_hotels_response(city: str, budget_per_night_gbp: float, num_nights: int, options: list[HotelOption]) -> str:
    city_title = city.strip().title()
    budget = float(budget_per_night_gbp)
    nights = int(num_nights)
    affordable = [h for h in options if h.price <= budget]
    over_budget_note = ""

    if not affordable:
        affordable = sorted(options, key=lambda h: h.price)[:2]
        over_budget_note = (
            f"\n⚠️  No hotels found within £{budget:.0f}/night. "
            "Showing the most affordable options available."
        )

    lines = [f"HOTELS IN {city_title.upper()} (budget: £{budget:.0f}/night, {nights} nights):", ""]
    for i, hotel in enumerate(affordable, 1):
        total = hotel.price * nights
        lines.append(
            f"{i}. {'⭐' * hotel.stars} {hotel.name}\n"
            f"   Area: {hotel.area}\n"
            f"   Price: £{hotel.price:.0f}/night  (Total for {nights} nights: £{total:.0f})\n"
            f"   Amenities: {hotel.amenities}\n"
        )
    if over_budget_note:
        lines.append(over_budget_note)
    return "\n".join(lines)


def generate_demo_itinerary(city: str, num_days: int, interests: str = "sightseeing") -> str:
    city_title = city.strip().title()
    days = max(1, min(int(num_days), 30))
    highlights_file = Path(__file__).resolve().parent.parent / "data" / "travel_demo" / "itinerary_highlights.json"

    with highlights_file.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    city_rows = payload.get("cities", {}).get(city_title)
    if not city_rows:
        city_rows = [
            [f"{city_title} City Centre", "Explore the main square and historic streets."],
            ["Local Museum", "Discover the city's history and culture."],
            ["Street Food Tour", "Sample local cuisine and regional specialties."],
            ["Scenic Viewpoint", "Find the best panoramic views of the city."],
            ["Day Trip", "Visit a nearby attraction or neighbouring town."],
            ["Evening Walk", "Stroll through lively local neighbourhoods."],
            ["Market Visit", "Browse artisan markets for crafts and local produce."],
        ]

    highlights: list[tuple[str, str]] = [(str(a), str(b)) for a, b in city_rows]

    lines = [f"🗺️  {days}-DAY ITINERARY: {city_title.upper()}", f"   Interests: {interests}", ""]
    for day in range(1, days + 1):
        morning_idx = ((day - 1) * 2) % len(highlights)
        afternoon_idx = ((day - 1) * 2 + 1) % len(highlights)
        morning = highlights[morning_idx]
        afternoon = highlights[afternoon_idx]

        lines.append(f"DAY {day}")
        lines.append(f"  Morning:   {morning[0]}")
        lines.append(f"             {morning[1]}")
        lines.append(f"  Afternoon: {afternoon[0]}")
        lines.append(f"             {afternoon[1]}")
        lines.append(f"  Evening:   Dinner at a local restaurant - try {city_title}'s signature dishes.")
        lines.append("")

    lines += [
        f"TRAVEL TIPS FOR {city_title.upper()}:",
        "• Buy a multi-day city transport pass to save on metro and bus fares.",
        "• Book popular attractions in advance to avoid long queues.",
        "• Carry a portable charger and a downloaded offline map.",
        "• Stay hydrated and wear comfortable walking shoes.",
    ]
    return "\n".join(lines)