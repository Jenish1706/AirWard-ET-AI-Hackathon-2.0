"""
Open-Meteo weather and air quality history (used to build the data snapshot)

Documentation
-------------
Weather API:
https://open-meteo.com/en/docs

Air Quality API:
https://open-meteo.com/en/docs/air-quality-api

No API key required.
"""

from __future__ import annotations

import requests

from sources.config import (
    USER_AGENT,
    CITY_POINT,
)
from sources.http_utils import HTTP_SESSION, request_timeout, response_json


# ==========================================================
# API Endpoints
# ==========================================================

AIR_QUALITY_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"


# ==========================================================
# Helper
# ==========================================================

def _get_city_coordinates(city: str) -> tuple[float, float]:
    """Return latitude and longitude for a configured city."""

    if city not in CITY_POINT:
        raise ValueError(
            f"Unknown city '{city}'. "
            "Add it to CITY_POINT in sources/config.py."
        )

    return CITY_POINT[city]


# ==========================================================
# Historical archive (model training history)
# ==========================================================

WEATHER_ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"

WEATHER_VARIABLES = (
    "temperature_2m",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "precipitation",
    "surface_pressure",
)

AIR_QUALITY_VARIABLES = (
    "pm10",
    "pm2_5",
    "nitrogen_dioxide",
    "sulphur_dioxide",
    "carbon_monoxide",
    "ozone",
)


def _date_chunks(start: "date", end: "date", days: int = 90):
    """Yield inclusive (chunk_start, chunk_end) date pairs covering [start, end]."""

    from datetime import timedelta

    cursor = start
    while cursor <= end:
        chunk_end = min(end, cursor + timedelta(days=days - 1))
        yield cursor, chunk_end
        cursor = chunk_end + timedelta(days=1)


def fetch_history(
    city: str,
    start_date: str,
    end_date: str,
    kind: str,
) -> dict:
    """
    Fetch hourly history between two ISO dates (inclusive), chunked by quarter.

    ``kind`` is ``"weather"`` (ERA5 archive) or ``"air_quality"`` (CAMS).
    Returns one Open-Meteo-shaped payload with concatenated hourly arrays, in
    Open-Meteo's units and Asia/Kolkata local time.
    """

    from datetime import date

    if kind == "weather":
        url, variables, label = WEATHER_ARCHIVE_URL, WEATHER_VARIABLES, "Open-Meteo weather archive"
    elif kind == "air_quality":
        url, variables, label = AIR_QUALITY_URL, AIR_QUALITY_VARIABLES, "Open-Meteo air quality history"
    else:
        raise ValueError("kind must be 'weather' or 'air_quality'.")

    start, end = date.fromisoformat(start_date), date.fromisoformat(end_date)
    if end < start:
        raise ValueError("end_date must not be before start_date.")

    latitude, longitude = _get_city_coordinates(city)
    merged: dict = {"hourly": {"time": []}}
    for chunk_start, chunk_end in _date_chunks(start, end):
        payload = _fetch_json(
            url,
            {
                "latitude": latitude,
                "longitude": longitude,
                "hourly": ",".join(variables),
                "start_date": chunk_start.isoformat(),
                "end_date": chunk_end.isoformat(),
                "timezone": "Asia/Kolkata",
            },
            label,
            timeout=(10.0, 120.0),
        )
        hourly = payload.get("hourly", {})
        merged["latitude"] = payload.get("latitude")
        merged["longitude"] = payload.get("longitude")
        merged["hourly"]["time"].extend(hourly.get("time", []))
        for variable in variables:
            values = hourly.get(variable) or [None] * len(hourly.get("time", []))
            merged["hourly"].setdefault(variable, []).extend(values)

    return merged


def _fetch_json(
    url: str,
    params: dict[str, object],
    source: str,
    timeout: tuple[float, float] | None = None,
) -> dict:
    """Fetch and validate one Open-Meteo response."""

    try:
        response = HTTP_SESSION.get(
            url,
            params=params,
            headers={"User-Agent": USER_AGENT},
            timeout=timeout or request_timeout(),
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Unable to fetch {source} after retries.") from exc

    return response_json(response, source)


# ==========================================================
# Convert Hourly Arrays → Rows
# ==========================================================

def hourly_to_rows(data: dict) -> list[dict]:
    """
    Convert Open-Meteo hourly arrays into row-wise records.
    """

    hourly = data.get("hourly", {})
    if not isinstance(hourly, dict):
        raise ValueError("Open-Meteo response field 'hourly' must be an object.")

    timestamps = hourly.get("time", [])
    if not isinstance(timestamps, list):
        raise ValueError("Open-Meteo hourly timestamps must be a list.")

    rows = []

    for index, timestamp in enumerate(timestamps):

        row = {
            "time": timestamp,
            "latitude": data.get("latitude"),
            "longitude": data.get("longitude"),
        }

        for variable, values in hourly.items():

            if variable == "time":
                continue

            if not isinstance(values, list):
                raise ValueError(
                    f"Open-Meteo hourly variable '{variable}' must be a list."
                )
            row[variable] = values[index] if index < len(values) else None

        rows.append(row)

    return rows
