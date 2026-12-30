"""Routes for the officer screen: warnings, sources, inspections, cases and evidence."""

import hmac
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Literal, Optional
from urllib.parse import urlparse

import pandas as pd
from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from fastapi import Path as PathParam
from pydantic import BaseModel, Field

from core.aqi import aqi_category
from core.cases import OUTCOMES, CaseStore
from core.cities import CITIES, DEFAULT_CITY
from core.officer import OfficerService, get_officer
from core.advisory import LANGUAGES, build_advisory

router = APIRouter()
logger = logging.getLogger("airward")

# The data is a replay: open on a winter morning the models were not fitted on.
DEFAULT_TIME = os.getenv("AIRWARD_OFFICER_TIME", "2026-11-08T08:00:00")
GRAP_EFFECTS = Path(__file__).resolve().parents[2] / "data" / "grap" / "grap_effects.json"
LOCAL_HOSTS = ("127.0.0.1", "::1", "localhost", "testclient")
SESSION_ID = re.compile(r"^[A-Za-z0-9-]{16,64}$")


def cacheable(response: Response) -> None:
    """For answers that depend only on the address: the CDN may keep them until the next release."""
    response.headers["Cache-Control"] = "public, max-age=300, s-maxage=3600"


CACHED = [Depends(cacheable)]


def practice_mode() -> bool:
    """A public demo: anyone may try the case log, and sees only their own cases."""
    return os.getenv("AIRWARD_PRACTICE_CASES") == "1"


def case_owner(request: Request) -> Optional[str]:
    """Whose cases this request may see: "" is the team's shared log, None is none."""
    if not practice_mode():
        return ""
    session = request.headers.get("x-demo-session", "")
    return session if SESSION_ID.match(session) else None


@lru_cache(maxsize=1)
def case_store() -> CaseStore:
    return CaseStore()


def officer(city: str) -> OfficerService:
    if city not in CITIES:
        raise HTTPException(status_code=404, detail=f"Unknown city. Use one of: {', '.join(CITIES)}")
    if not CITIES[city].is_ready():
        raise HTTPException(status_code=503, detail=f"No data or model for {city} yet.")
    return get_officer(city)


def resolve(service: OfficerService, timestamp: Optional[str]):
    try:
        when = pd.Timestamp(timestamp or DEFAULT_TIME)
        if pd.isna(when):
            raise ValueError("not a time")
        return service.clamp(when)
    except (ValueError, TypeError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail=f"Bad timestamp: {timestamp}") from exc


def require_writer(request: Request) -> None:
    """Writes need the token when one is set; otherwise only this computer may write.

    The Origin check stops another website open in the same browser from
    posting to a local server.  In practice mode a session id is enough, because
    nothing written is shown to anyone else.
    """
    if practice_mode():
        if case_owner(request) is None:
            raise HTTPException(status_code=400, detail="An X-Demo-Session header is required.")
        return
    token = os.getenv("AIRWARD_WRITE_TOKEN")
    if token:
        given = request.headers.get("x-write-token", "")
        if not hmac.compare_digest(given.encode(), token.encode()):
            raise HTTPException(status_code=401, detail="A valid X-Write-Token header is required.")
        return
    origin = request.headers.get("origin")
    if origin and urlparse(origin).hostname not in LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="Writes from this site are not allowed.")
    if request.client is None or request.client.host not in LOCAL_HOSTS:
        raise HTTPException(status_code=403, detail="Set AIRWARD_WRITE_TOKEN to allow remote writes.")


@router.get("/api/cities", dependencies=CACHED)
def list_cities():
    return [{"key": c.key, "name": c.name, "centre": c.centre, "ready": c.is_ready()} for c in CITIES.values()]


@router.get("/api/officer")
def officer_screen(request: Request, city: str = DEFAULT_CITY, timestamp: Optional[str] = None):
    service = officer(city)
    screen = dict(service.screen(resolve(service, timestamp)))
    owner = case_owner(request)
    owner = "-" if owner is None else owner  # "-" matches no session
    cases = case_store().list(city, owner)
    open_cases = {c["site_key"]: c["id"] for c in cases if c["status"] != "closed"}
    screen["inspections"] = [{**row, "case_id": open_cases.get(row["site_key"])} for row in screen["inspections"]]
    screen["cases"] = cases[:30]
    screen["response_times"] = case_store().metrics(city, owner)
    screen["practice_cases"] = practice_mode()
    return screen


@router.get("/api/officer/grid", dependencies=CACHED)
def officer_grid(city: str = DEFAULT_CITY, timestamp: Optional[str] = None,
                 hours: int = Query(0, ge=0, le=72)):
    service = officer(city)
    when = resolve(service, timestamp)
    return {"issued_at": when.isoformat(), "hours_ahead": hours, "cells": service.grid(when, hours)}


@router.get("/api/officer/forecast", dependencies=CACHED)
def station_forecast(station: int, city: str = DEFAULT_CITY, timestamp: Optional[str] = None):
    service = officer(city)
    try:
        return service.station_forecast(resolve(service, timestamp), station)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="No such station in this city.") from exc


@router.get("/api/officer/advisories", dependencies=CACHED)
def officer_advisories(city: str = DEFAULT_CITY, timestamp: Optional[str] = None, language: str = "hi"):
    """Advisory text for every warned area, from its next-24 h forecast."""
    if language not in LANGUAGES:
        raise HTTPException(status_code=422, detail=f"Unsupported language. Use one of: {', '.join(LANGUAGES)}")
    service = officer(city)
    when = resolve(service, timestamp)
    warnings = service.warnings(when, service.forecast(when))
    items = []
    for w in warnings[:8]:
        # Raise the advice above the average forecast only when the warning
        # model thinks the worse level more likely than not: a watch is not enough.
        floor = (250.1 if (w["chance_severe"] or 0) >= 0.5
                 else 120.1 if (w["chance_very_poor"] or 0) >= 0.5
                 else 90.1 if (w.get("chance_poor") or 0) >= 0.5 else 0.0)
        items.append({"station_id": w["station_id"], "station": w["station"], "ward": w["ward"],
                      **build_advisory(max(w["forecast_next_24h"], floor), language, schools=1, hospitals=1)})
    return {"issued_at": when.isoformat(), "language": language, "languages": LANGUAGES, "items": items}


class NewCase(BaseModel):
    city: str = DEFAULT_CITY
    site_key: str = Field(max_length=80)
    timestamp: Optional[str] = None


class CaseStep(BaseModel):
    status: Literal["assigned", "visited", "closed"]
    assignee: Optional[str] = Field(default=None, max_length=80)
    outcome: Optional[Literal["violation found", "no violation", "could not inspect"]] = None
    notes: Optional[str] = Field(default=None, max_length=2000)


@router.get("/api/cases")
def list_cases(request: Request, city: str = DEFAULT_CITY):
    owner = case_owner(request)
    owner = "-" if owner is None else owner
    return {"cases": case_store().list(city, owner), "response_times": case_store().metrics(city, owner),
            "outcomes": OUTCOMES}


@router.post("/api/cases", dependencies=[Depends(require_writer)])
def create_case(body: NewCase, request: Request):
    """Raise a case for a site the system itself listed at that time."""
    service = officer(body.city)
    when = resolve(service, body.timestamp)
    listed = service.screen(when)["inspections"]
    site = next((s for s in listed if s["site_key"] == body.site_key), None)
    if site is None:
        raise HTTPException(status_code=404, detail="That site is not on the inspection list for this time.")
    case = case_store().create(body.city, body.site_key, site, when.isoformat(), case_owner(request))
    logger.info("case %s %s city=%s site=%s", case["id"], case["status"], body.city, body.site_key)
    return case


@router.patch("/api/cases/{case_id}", dependencies=[Depends(require_writer)])
def advance_case(step: CaseStep, request: Request, case_id: int = PathParam(ge=1, le=2**62)):
    try:
        case = case_store().advance(case_id, step.status, step.assignee, step.outcome, step.notes,
                                    case_owner(request))
        logger.info("case %s %s", case_id, step.status)
        return case
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="No such case.") from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


def inspection_note(case: dict) -> str:
    """Field note written only from the numbers stored with the case."""
    site, e = case["site"], case["site"]["evidence"]
    if site["kind"] == "fire":
        why = (f"Why: a satellite (VIIRS) saw {e['detections']} fire detection(s) here on {e['satellite_date']}, "
               f"about {e['fire_power_mw']} MW. It passes once each afternoon, so the fire may be out.")
        closing = "A satellite detection is a lead, not proof of a violation."
    else:
        low, high = e["source_range"]
        side = "downwind of the site" if e["monitor_is_downwind"] else "near the site"
        why = (f"Why: at {case['signal_at']} the monitor {e['monitor']}, {e['monitor_distance_km']} km away and "
               f"{side}, showed about {e['source_ugm3']} µg/m³ of PM2.5 with a {site['source'].lower()} "
               f"pattern (range {low}–{high}).")
        closing = "This is a lead from monitor readings and map data, not proof of a violation."
        if site.get("unconfirmed_sign"):
            closing = ("Weak lead: the SO₂ sign is not confirmed by the emission inventory. " + closing)
    ahead = e["forecast_pm25_next_24h"]
    outlook = "not available (no readings)" if ahead is None else f"{ahead} µg/m³ ({aqi_category(ahead)})"
    return "\n".join([
        f"INSPECTION NOTE — case {case['id']}",
        f"Site: {site['name']} ({site['kind'].replace('_', ' ')}), ward {site['ward']}",
        f"Location: {site['lat']:.5f}, {site['lon']:.5f}",
        why,
        f"Next 24 h forecast here: {outlook}.",
        f"Nearby: {e['schools_hospitals_within_500m']} schools or hospitals within 500 m.",
        f"To do: {site['action']}.",
        closing,
    ])


@router.get("/api/cases/{case_id}/note")
def case_note(request: Request, case_id: int = PathParam(ge=1, le=2**62)):
    owner = case_owner(request)
    case = None if owner is None else case_store().get(case_id, owner)
    if case is None:
        raise HTTPException(status_code=404, detail="No such case.")
    return {"case_id": case_id, "note": inspection_note(case)}


@router.get("/api/evidence", dependencies=CACHED)
def evidence(city: str = DEFAULT_CITY):
    """How far each part of the screen can be trusted."""
    service = officer(city)
    meta = service.forecaster.meta
    grap = None
    if city == "delhi" and GRAP_EFFECTS.exists():
        grap = json.loads(GRAP_EFFECTS.read_text(encoding="utf-8"))
    return {
        "forecast": {"holdout": meta.get("holdout"), "winter_backtest": meta.get("winter_backtest_rmse")},
        "warnings": service.alert_meta,
        "sources": {k: service.source_meta.get(k) for k in ("checks", "stations_measuring")},
        "restrictions": grap,
    }
