"""Station forecaster inputs and model, station hours, advisories."""

import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
for path in (BACKEND_ROOT, os.path.join(BACKEND_ROOT, "..", "experiments"), os.path.join(BACKEND_ROOT, "..")):
    if path not in sys.path:
        sys.path.insert(0, os.path.abspath(path))

from core.aqi import aqi_category  # noqa: E402
from forecast.station_model import (  # noqa: E402
    FEATURES, ChangeModel, FeatureBuilder, idw_weights, interpolate,
)

WEATHER = ("temperature", "humidity", "wind_speed", "wind_direction", "pressure", "precipitation",
           "wind_u", "wind_v", "cams_pm25")


def _toy(pm25: pd.DataFrame) -> FeatureBuilder:
    stations = pd.DataFrame({"lat": [28.6, 28.7], "lon": [77.1, 77.2], "name": ["a", "b"]}, index=[1, 2])
    weather = pd.DataFrame(1.0, index=pm25.index, columns=list(WEATHER))
    land = SimpleNamespace(features=lambda lat, lon: pd.DataFrame(
        {c: np.ones(len(lat)) for c in ("road_km_500m", "industry_2km", "construction_1km", "schools_1km")}))
    return FeatureBuilder(SimpleNamespace(pm25=pm25, stations=stations, weather=weather), land)


def _readings(hours: int = 200) -> pd.DataFrame:
    index = pd.date_range("2026-01-01", periods=hours, freq="h")
    return pd.DataFrame(np.random.default_rng(0).uniform(20, 300, (hours, 2)), index=index, columns=[1, 2])


def test_features_never_use_readings_after_the_forecast_time():
    readings, origin = _readings(), 100
    changed = readings.copy()
    changed.iloc[origin + 1:] = 999.0
    for horizon in (1, 6, 24, 25, 72):
        args = ([origin, origin], [0, 1], [horizon, horizon])
        pd.testing.assert_frame_equal(_toy(readings).rows(*args), _toy(changed).rows(*args))
    row = _toy(readings).rows([origin], [0], [1]).iloc[0]
    assert row["latest"] == pytest.approx(readings.iloc[origin, 0])  # the newest reading is used
    assert list(_toy(readings).rows([origin], [0], [1]).columns) == list(FEATURES)


def test_zero_weight_means_persistence():
    X = _toy(_readings()).rows([100], [0], [5])
    model = ChangeModel(ridge={"median": np.zeros(len(FEATURES)), "mean": np.zeros(len(FEATURES)),
                               "std": np.ones(len(FEATURES)), "coef": np.r_[10.0, np.zeros(len(FEATURES))]})
    assert model.predict(X)[0] == pytest.approx(10.0)
    model.shrink = np.zeros_like(model.shrink)
    assert model.predict(X)[0] == 0.0


def test_interpolation_skips_missing_stations():
    xy = np.array([[0.0, 0.0], [10.0, 0.0], [20.0, 0.0]])
    weights = idw_weights(xy, np.array([[10.0, 0.0]]), 2.0)
    assert interpolate(weights, np.array([50.0, 80.0, 200.0]))[0] == pytest.approx(80.0, abs=0.1)
    assert interpolate(weights, np.array([50.0, np.nan, 100.0]))[0] == pytest.approx(75.0)


def test_station_hours_are_labelled_by_their_end_and_stuck_sensors_dropped():
    from fetch_stations import to_hourly

    stamps = ["2026-01-01T00:15:00+05:30", "2026-01-01T01:00:00+05:30", "2026-01-01T01:15:00+05:30"]
    hourly = to_hourly(list(zip(stamps, [10.0, 30.0, 70.0])), "2026-01-01", "2026-01-02")
    assert hourly["2026-01-01 01:00"] == 20.0 and hourly["2026-01-01 02:00"] == 70.0
    flat = [(t.isoformat(), 55.0) for t in pd.date_range("2026-01-01 01:00", periods=30, freq="h", tz="Asia/Kolkata")]
    assert to_hourly(flat, "2026-01-01", "2026-01-03").isna().all()


def test_advisories_cover_every_language_and_category():
    from core.advisory import CATEGORIES, LANGUAGES, MESSAGES, build_advisory

    assert set(MESSAGES) == set(LANGUAGES) and len(LANGUAGES) == 7
    for language, messages in MESSAGES.items():
        assert list(messages) == list(CATEGORIES) and len(set(messages.values())) == 6
    severe = build_advisory(300, "hi", schools=2, hospitals=1)
    assert severe["category"] == aqi_category(300) == "Severe" and len(severe["for_groups"]) == 3
    assert build_advisory(20, "ta", schools=2)["for_groups"] == []
    with pytest.raises(KeyError):
        build_advisory(100, "xx")
