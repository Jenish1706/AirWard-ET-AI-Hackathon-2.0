"""Source attribution, warnings, restriction study, cases and the officer API."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (BACKEND_ROOT, os.path.join(BACKEND_ROOT, "..", "experiments"), os.path.join(BACKEND_ROOT, "..")):
    if os.path.abspath(path) not in sys.path:
        sys.path.insert(0, os.path.abspath(path))

from core.cases import CaseStore  # noqa: E402
from core.officer import get_officer  # noqa: E402
from forecast.alerts import alert_features  # noqa: E402
from forecast.source_signals import TRACERS, SourceModel, direction_profile, summarize  # noqa: E402
from forecast.station_model import FeatureBuilder  # noqa: E402

N = 12


def _levels(seed=0):
    rng = np.random.default_rng(seed)
    return {k: rng.uniform(5, 50, N) for k in TRACERS}


class _Rises:
    """Stand-in ensemble member: an offset plus a fixed amount per unit of tracer."""

    def __init__(self, weights):
        self.weights = np.asarray(weights, dtype=float)

    def predict(self, X, num_threads=1):
        return 7.0 + X @ self.weights


def test_source_parts_add_up_and_never_exceed_what_was_measured():
    model = SourceModel([_Rises([50, 50, 50, 50])] * 5)
    pm25 = np.linspace(40, 200, N)
    parts = model.contributions(pm25, _levels())
    total = sum(np.nan_to_num(v) for v in parts.values())
    assert total == pytest.approx(np.tile(pm25, (5, 1)))
    assert all((np.nan_to_num(v) >= -1e-9).all() for v in parts.values())


def test_the_offset_is_never_credited_to_a_source():
    model = SourceModel([_Rises([0, 0, 0, 0])] * 5)
    parts = model.contributions(np.linspace(40, 200, N), _levels())
    assert all(np.nansum(parts[k]) == 0 for k in TRACERS)


def test_a_source_that_explains_nothing_is_not_reported_as_certain():
    model = SourceModel([_Rises([1, 1, 1, 0])] * 5)
    parts = model.contributions(np.linspace(40, 200, N), _levels())
    rows = {r["key"]: r for r in summarize(parts, np.ones(N))}
    assert rows["burning"]["flag"] == "Not detected"
    assert sum(r["share"] for r in rows.values()) == pytest.approx(1.0, abs=0.01)


def test_wind_direction_of_high_readings_is_found():
    index = pd.date_range("2026-01-01", periods=4000, freq="h")
    direction = pd.Series(np.random.default_rng(1).uniform(0, 360, 4000), index=index)
    level = pd.Series(np.where((direction > 250) & (direction < 290), 100.0, 10.0), index=index)
    assert direction_profile(level, direction, pd.Series(2.0, index=index))["direction"] == "west"


def test_warning_inputs_never_use_readings_after_the_warning_time():
    index = pd.date_range("2026-01-01", periods=300, freq="h")
    stations = pd.DataFrame({"lat": [28.6, 28.7], "lon": [77.1, 77.2], "name": ["a", "b"]}, index=[1, 2])
    columns = ("temperature", "humidity", "wind_speed", "wind_direction", "pressure", "precipitation",
               "wind_u", "wind_v", "cams_pm25")
    weather = pd.DataFrame(1.0, index=index, columns=list(columns))
    land = SimpleNamespace(features=lambda lat, lon: pd.DataFrame(
        {c: np.ones(len(lat)) for c in ("road_km_500m", "industry_2km", "construction_1km", "schools_1km")}))

    def build(readings, upwind, fire):
        data = SimpleNamespace(pm25=readings, stations=stations, weather=weather, upwind=upwind, fire=fire)
        return alert_features(FeatureBuilder(data, land), [150, 150], [0, 1])

    rng = np.random.default_rng(0)
    readings = pd.DataFrame(rng.uniform(20, 300, (300, 2)), index=index, columns=[1, 2])
    upwind = pd.Series(rng.uniform(20, 300, 300), index=index)
    fire = pd.Series(rng.uniform(0, 500, 300), index=index)
    later, later_up, later_fire = readings.copy(), upwind.copy(), fire.copy()
    later.iloc[151:], later_up.iloc[151:], later_fire.iloc[151:] = 999.0, 999.0, 999.0
    pd.testing.assert_frame_equal(build(readings, upwind, fire), build(later, later_up, later_fire))


@pytest.mark.parametrize("key", ["delhi", "mumbai"])
def test_older_winters_cannot_reach_a_scored_period(key):
    """Training rows from 2018-2022 must use the same stations, in the same
    order, and end before the current record begins."""
    from core.cities import get_city
    from core.stations import get_land_use, get_station_data
    from train_station import older_builder

    data = get_station_data(key)
    past = older_builder(get_city(key), data, get_land_use(key))
    assert past.ids == list(data.pm25.columns)
    assert past.index[-1] < data.pm25.index[0]
    assert np.isfinite(past.observed).any()


def test_restriction_comparison_measures_the_step():
    from grap_effects import change

    days = pd.date_range("2026-01-01", periods=30, freq="D")
    gap = pd.Series(np.r_[np.zeros(15), np.full(15, -0.2)], index=days)
    assert change(gap, days[14], 7) == pytest.approx(-0.2)
    assert change(gap.iloc[:10], days[14], 7) is None


def test_case_steps_are_ordered_and_timed(tmp_path):
    # the second create also reads the clock, though it adds no row
    clock = iter(f"2026-01-01T0{h}:00:00+00:00" for h in (0, 0, 1, 3, 7))
    store = CaseStore(tmp_path / "cases.db", clock=lambda: next(clock))
    case = store.create("delhi", "way/1", {"name": "Site"}, "2026-01-01T00:00:00")
    assert store.create("delhi", "way/1", {"name": "Site"}, None)["id"] == case["id"]  # no duplicate
    with pytest.raises(ValueError):
        store.advance(case["id"], "closed", outcome="no violation")  # cannot skip steps
    with pytest.raises(ValueError):
        store.advance(case["id"], "assigned", assignee="  ")
    store.advance(case["id"], "assigned", assignee="Officer A")
    store.advance(case["id"], "visited")
    with pytest.raises(ValueError):
        store.advance(case["id"], "closed", outcome="made up")
    store.advance(case["id"], "closed", outcome="violation found")
    metrics = store.metrics("delhi")
    assert metrics["to_assignment"]["median_hours"] == 1
    assert metrics["to_visit"]["median_hours"] == 3
    assert metrics["to_closure"]["median_hours"] == 7
    with pytest.raises(KeyError):
        store.advance(999, "assigned", assignee="x")


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from api import officer_routes
    from api.main import app

    store = CaseStore(tmp_path / "cases.db")
    monkeypatch.setattr(officer_routes, "case_store", lambda: store)
    monkeypatch.delenv("AIRWARD_WRITE_TOKEN", raising=False)
    monkeypatch.delenv("AIRWARD_PRACTICE_CASES", raising=False)
    monkeypatch.setenv("AIRWARD_WARM", "0")
    with TestClient(app) as test_client:
        yield test_client


def test_officer_screen_and_case_round_trip(client):
    screen = client.get("/api/officer", params={"timestamp": "2026-11-08T08:00:00"}).json()
    assert screen["issued_at"] == "2026-11-08T08:00:00" and screen["stations"] and screen["sources"]
    assert all(w["level"] in ("severe", "very_poor") for w in screen["warnings"])
    site = next(s for s in screen["inspections"] if s["kind"] != "fire")
    assert site["evidence"]["monitor_distance_km"] <= 4 and site["evidence"]["source_ugm3"] > 1

    body = {"city": "delhi", "site_key": site["site_key"], "timestamp": screen["issued_at"]}
    case = client.post("/api/cases", json=body).json()
    assert case["status"] == "open" and case["site"]["name"] == site["name"]
    assert client.post("/api/cases", json={**body, "site_key": "way/0"}).status_code == 404
    note = client.get(f"/api/cases/{case['id']}/note").json()["note"]
    assert site["evidence"]["monitor"] in note and "not proof" in note
    step = client.patch(f"/api/cases/{case['id']}", json={"status": "assigned", "assignee": "A"})
    assert step.json()["status"] == "assigned"
    assert client.patch(f"/api/cases/{case['id']}", json={"status": "closed"}).status_code == 409


def test_writes_from_elsewhere_are_refused(client, monkeypatch):
    body = {"city": "delhi", "site_key": "way/1"}
    assert client.post("/api/cases", json=body, headers={"Origin": "https://example.org"}).status_code == 403
    monkeypatch.setenv("AIRWARD_WRITE_TOKEN", "secret-for-test")
    assert client.post("/api/cases", json=body).status_code == 401


def test_station_forecast_has_a_band_and_the_later_readings(client):
    screen = client.get("/api/officer", params={"timestamp": "2026-11-08T08:00:00"}).json()
    station = screen["stations"][0]
    out = client.get("/api/officer/forecast", params={
        "timestamp": screen["issued_at"], "station": station["station_id"]}).json()
    assert len(out["forecast"]) == 73 and len(out["past"]) == 49 and len(out["measured_later"]) == 73
    assert out["past"][-1] == out["measured_later"][0] == station["pm25"]
    assert all(lo <= f <= hi for lo, f, hi in zip(out["low"], out["forecast"], out["high"]))
    assert client.get("/api/officer/forecast", params={"station": -1}).status_code == 404


def test_an_hour_with_no_readings_is_answered_without_numbers(client):
    pm25 = get_officer("mumbai").data.pm25
    silent = pm25.index[pm25.notna().sum(axis=1) == 0]
    silent = silent[silent > pm25.index[0] + pd.Timedelta(days=30)]
    # deep enough into a gap that no reading is recent enough to carry forward
    gap = next(t for t in silent if pm25.loc[t - pd.Timedelta(hours=12):t].notna().sum().sum() == 0)
    params = {"city": "mumbai", "timestamp": gap.isoformat()}
    screen = client.get("/api/officer", params=params)
    assert screen.status_code == 200
    assert screen.json()["now"]["stations_reporting"] == 0 and screen.json()["warnings"] == []
    assert client.get("/api/officer/grid", params=params).json()["cells"] == []
    station = client.get("/api/officer/forecast", params={**params, "station": int(pm25.columns[0])})
    assert station.status_code == 200 and station.json()["forecast"][0] is None
    assert client.get("/api/officer/advisories", params=params).status_code == 200


def test_bad_input_is_refused_and_health_is_reported(client):
    assert client.get("/api/officer", params={"timestamp": "not-a-time"}).status_code == 422
    assert client.get("/api/officer", params={"timestamp": "NaT"}).status_code == 422
    assert client.get("/api/officer/grid", params={"hours": 100}).status_code == 422
    assert client.patch("/api/cases/1", json={"status": "gone"}).status_code == 422
    assert client.get("/api/cases/99999999999999999999/note").status_code == 422
    health = client.get("/api/healthz")
    assert health.status_code == 200 and health.json()["status"] == "ok"


def test_practice_cases_are_private_to_their_browser_session(client, monkeypatch):
    monkeypatch.setenv("AIRWARD_PRACTICE_CASES", "1")
    mine, other = {"X-Demo-Session": "a" * 32}, {"X-Demo-Session": "b" * 32}
    screen = client.get("/api/officer", headers=mine).json()
    assert screen["practice_cases"] is True
    body = {"city": "delhi", "site_key": screen["inspections"][0]["site_key"], "timestamp": screen["issued_at"]}
    assert client.post("/api/cases", json=body).status_code == 400  # no session, no write
    case = client.post("/api/cases", json=body, headers=mine).json()
    assert client.post("/api/cases", json=body, headers=mine).json()["id"] == case["id"]
    assert [c["id"] for c in client.get("/api/cases", headers=mine).json()["cases"]] == [case["id"]]
    for headers in (other, {}):
        assert client.get("/api/cases", headers=headers).json()["cases"] == []
        assert client.get(f"/api/cases/{case['id']}/note", headers=headers).status_code == 404
    assert client.patch(f"/api/cases/{case['id']}", json={"status": "assigned", "assignee": "x"},
                        headers=other).status_code == 404


def test_evidence_and_advisories(client):
    evidence = client.get("/api/evidence").json()
    assert evidence["forecast"]["holdout"]["rmse"] and evidence["sources"]["checks"]
    advisories = client.get("/api/officer/advisories", params={"language": "hi"}).json()
    assert advisories["language"] == "hi"
    assert client.get("/api/officer/advisories", params={"language": "xx"}).status_code == 422
    assert client.get("/api/officer", params={"city": "atlantis"}).status_code == 404


def test_an_official_register_is_added_when_present(tmp_path):
    from core.officer import with_register

    osm = pd.DataFrame([{"kind": "quarry", "name": "", "lat": 28.6, "lon": 77.2, "osm_id": "way/1"}])
    assert with_register(osm, tmp_path / "missing.csv") is osm
    path = tmp_path / "delhi.csv"
    path.write_text("name,kind,lat,lon,permit_id\nSite A,construction,28.61,77.21,P-7\n", encoding="utf-8")
    merged = with_register(osm, path)
    assert list(merged["osm_id"]) == ["register/P-7", "way/1"] and merged.iloc[0]["name"] == "Site A"


def test_satellite_fires_appear_only_after_the_overpass(client):
    from core.officer import get_officer

    service = get_officer("delhi")
    points = service.fire_points
    inside = points[service.wards.index_of(points["lat"].to_numpy(), points["lon"].to_numpy()) >= 0]
    day = inside["date"].max()
    after = service.clamp(day + pd.Timedelta(hours=18))
    before_first = service.clamp(day - pd.Timedelta(days=1, hours=-9))
    rows = service.fires(after, service.forecast(after))
    assert rows and all(r["kind"] == "fire" and r["evidence"]["satellite_date"] <= str(day.date()) for r in rows)
    early = service.fires(before_first, service.forecast(before_first))
    assert all(r["evidence"]["satellite_date"] < str(day.date()) for r in early)


@pytest.mark.parametrize("city", ["delhi", "mumbai"])
def test_weak_so2_leads_are_listed_after_the_others(city):
    officer = get_officer(city)
    assert not officer.sign_confirmed("industry")  # failed in Delhi, never checked in Mumbai
    sites = [s for s in officer.screen(officer.clamp("2026-11-08T08:00:00"))["inspections"] if s["kind"] != "fire"]
    flags = [s["unconfirmed_sign"] for s in sites]
    assert flags == sorted(flags)


def test_a_time_with_a_zone_is_read_as_that_moment_in_india(client):
    out = client.get("/api/officer", params={"timestamp": "2026-11-08T02:30:00Z"}).json()
    assert out["issued_at"] == "2026-11-08T08:00:00"


def test_monitor_names_are_whole_and_tell_monitors_apart():
    from core.officer import display_names

    names = display_names(pd.Series({1: "Sector - 62, Noida, UP - IMD-33", 2: "Sector - 125, Noida, UP - UPPCB-35",
                                     3: "Pusa, Delhi - DPCC-1", 4: "Pusa, Delhi - IMD-2", 5: "Mumbai-8039"}))
    assert names == {1: "Sector-62, Noida, UP", 2: "Sector-125, Noida, UP",
                     3: "Pusa, Delhi (DPCC)", 4: "Pusa, Delhi (IMD)", 5: "Mumbai-8039"}
    for city in ("delhi", "mumbai"):
        shown = list(get_officer(city).names.values())
        assert len(shown) == len(set(shown)), city


def test_one_visitor_cannot_fill_the_practice_log(tmp_path, monkeypatch):
    from core import cases

    monkeypatch.setattr(cases, "VISITOR_LIMIT", 3)
    store = CaseStore(tmp_path / "cases.db")
    other = store.create("delhi", "way/0", {}, None, "other")
    for i in range(6):
        store.create("delhi", f"way/{i}", {}, None, "busy")
    assert [c["site_key"] for c in store.list("delhi", "busy")] == ["way/5", "way/4", "way/3"]
    assert store.get(other["id"], "other") is not None


def test_answers_that_depend_only_on_the_address_may_be_cached(client):
    assert "s-maxage" in client.get("/api/officer/grid").headers["cache-control"]
    assert "cache-control" not in client.get("/api/officer").headers  # holds this visitor's cases


def test_a_download_that_keeps_failing_is_not_saved_as_a_gap():
    import requests

    from sources import openaq_archive

    class Session:
        def __init__(self, error):
            self.error = error

        def get(self, url, **kwargs):
            if "params" in kwargs:
                return SimpleNamespace(text="<Key>a.csv.gz</Key>", raise_for_status=lambda: None)
            if self.error:
                raise self.error
            return SimpleNamespace(content=b"not gzip", raise_for_status=lambda: None)

    with pytest.raises(requests.ConnectionError):
        openaq_archive.fetch_station_values(1, [2026], session=Session(requests.ConnectionError("down")))
    assert openaq_archive.fetch_station_values(1, [2026], session=Session(None)) == []  # damaged file: skipped
