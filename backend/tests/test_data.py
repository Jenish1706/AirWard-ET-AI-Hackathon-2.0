"""Units, time labels, map geometry and the checks that guard the data."""

import os
import sys

import numpy as np
import pandas as pd
import pytest

BACKEND_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if BACKEND_ROOT not in sys.path:
    sys.path.insert(0, BACKEND_ROOT)

from core import stations  # noqa: E402
from core.aqi import aqi_category, pm25_to_aqi  # noqa: E402
from core.config import CITY_CONFIG, STATION_DIR  # noqa: E402
from core.geo import grid_cells, parse_wkt_coords, points_in_polygon, road_points  # noqa: E402
from forecast.source_signals import FIT_UNTIL, tracer_frames  # noqa: E402
from forecast.uncertainty import conformal_quantile  # noqa: E402


@pytest.mark.parametrize(
    "pm25,expected",
    [(0, "Good"), (30, "Good"), (30.5, "Satisfactory"), (50.5, "Satisfactory"), (75, "Moderate"),
     (100, "Poor"), (200, "Very Poor"), (300, "Severe"), (900, "Severe")],
)
def test_naqi_categories_have_no_gaps(pm25, expected):
    assert aqi_category(pm25) == expected


def test_naqi_index_is_monotonic():
    values = [pm25_to_aqi(c)[0] for c in np.linspace(0, 400, 801)]
    assert all(b >= a for a, b in zip(values, values[1:]))
    assert pm25_to_aqi(60)[0] == 100


def test_conformal_quantile_finite_sample_rank():
    assert conformal_quantile(np.arange(1, 10), 0.1) == 9  # n = 9 -> rank ceil(10 * 0.9)


def test_wkt_parsing_and_road_sampling():
    wkt = "LINESTRING (77.2 28.6, 77.21 28.6)"
    assert parse_wkt_coords(wkt) == [(28.6, 77.2), (28.6, 77.21)]
    points, km = road_points(pd.DataFrame({"geometry_wkt": [wkt]}), cap=1000, spacing_km=0.1)
    assert len(points) == 11 and points[0] == (28.6, 77.2) and points[-1] == (28.6, 77.21)
    assert km == pytest.approx(0.98, abs=0.05)  # 0.01 degrees of longitude at 28.6 N


def test_grid_cells_cover_the_city_at_under_a_kilometre():
    box = (CITY_CONFIG["lat_min"], CITY_CONFIG["lon_min"], CITY_CONFIG["lat_max"], CITY_CONFIG["lon_max"])
    cells = grid_cells(box)
    assert len(cells) == 60 * 72
    assert max(c["lat"] for c in cells) < box[2] and max(c["lon"] for c in cells) < box[3]
    assert np.diff(sorted({c["lat"] for c in cells})).max() * 111.32 < 1.0


def test_point_in_polygon():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1], [0, 0]], dtype=float)
    assert points_in_polygon(np.array([0.5, 2.0]), np.array([0.5, 0.5]), square).tolist() == [True, False]


def test_weather_is_in_metres_per_second_with_wind_components(tmp_path):
    pd.DataFrame({"time": ["2026-07-20T08:00"], "wind_speed_10m": [36.0], "wind_direction_10m": [270.0],
                  "precipitation": [0.0]}).to_csv(tmp_path / "weather_x.csv", index=False)
    pd.DataFrame({"time": ["2026-07-20T08:00"], "pm2_5": [12.0], "pm10": [20.0]}).to_csv(
        tmp_path / "openmeteo_aq_x.csv", index=False)
    row = stations.StationData._load_weather(tmp_path).iloc[0]
    assert row["wind_speed"] == pytest.approx(10.0)
    assert row["wind_u"] == pytest.approx(10.0)  # a westerly blows towards +x
    assert abs(row["wind_v"]) < 1e-9 and row["cams_pm25"] == 12.0


def test_tracer_constants_do_not_depend_on_later_readings():
    index = pd.date_range(FIT_UNTIL - pd.Timedelta(days=5), periods=240, freq="h")
    frame = pd.DataFrame(np.random.default_rng(0).uniform(10, 60, (240, 3)), index=index, columns=[1, 2, 3])
    gases = {name: frame.copy() for name in ("pm10", "no", "no2", "so2", "co")}
    before = tracer_frames(frame, gases)["burning"]
    later = {k: v.copy() for k, v in gases.items()}
    later["co"].loc[FIT_UNTIL:] *= 50.0
    pd.testing.assert_frame_equal(before.loc[:FIT_UNTIL - pd.Timedelta(hours=1)],
                                  tracer_frames(frame, later)["burning"].loc[:FIT_UNTIL - pd.Timedelta(hours=1)])


def test_a_missing_map_layer_stops_the_load(tmp_path, monkeypatch):
    from core import cities

    fake = cities.City(**{**cities.get_city("delhi").__dict__, "osm_dir": tmp_path})
    monkeypatch.setattr(cities, "get_city", lambda key: fake)
    with pytest.raises(FileNotFoundError):
        stations._land_use.__wrapped__("delhi")


def test_the_burning_season_has_fire_detections():
    """A search that silently matched no satellite file once wrote zeros for three months."""
    daily = pd.read_csv(STATION_DIR / "fires_daily.csv", parse_dates=["date"]).set_index("date")
    for year in (2025, 2026):
        season = daily.loc[f"{year}-10-15":f"{year}-11-30"]
        assert season["count"].fillna(0).gt(0).mean() > 0.8, year
