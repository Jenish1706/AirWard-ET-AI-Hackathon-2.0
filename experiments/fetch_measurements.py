"""
Fetch the extra measurements behind source attribution and severe-day warnings.

    python experiments/fetch_measurements.py gases      # PM10, gases, wind at city stations
    python experiments/fetch_measurements.py upwind     # PM2.5 at stations north-west of Delhi
    python experiments/fetch_measurements.py forecasts  # weather as it was forecast 1-3 days ahead

Outputs go to ``data/stations``.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "backend"))
sys.path.insert(0, str(REPO_ROOT / "experiments"))

from core.cities import get_city  # noqa: E402
from core.config import STATION_DIR as DEFAULT_DIR  # noqa: E402

STATION_DIR, CENTRE = DEFAULT_DIR, (28.6139, 77.2090)  # set from --city
from sources import openaq_archive  # noqa: E402

START, END = "2025-02-01", "2026-12-26"
YEARS = (2025, 2026)
GASES = ("pm10", "no2", "so2", "co", "no", "o3", "wind_speed", "wind_direction")
# North-west corridor (Punjab, Haryana, west UP) the winter wind usually comes from.
UPWIND_BOX = (27.8, 73.8, 32.0, 78.3)
CITY_BOX = (28.40, 76.80, 28.90, 77.40)
FORECAST_VARIABLES = ("temperature_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m",
                      "surface_pressure", "precipitation")


def hourly(values: pd.Series) -> pd.Series:
    """Sub-hourly readings -> means labelled by the hour ending them."""
    out = values.groupby(values.index.ceil("h")).mean()
    return out.reindex(pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h"))


def station_frame(rows) -> dict:
    """{parameter: hourly series} from (datetime, parameter, value) rows."""
    if not rows:
        return {}
    table = pd.DataFrame(rows, columns=["datetime", "parameter", "value"])
    stamps = pd.to_datetime(table["datetime"], utc=True).dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
    table.index = pd.DatetimeIndex(stamps)
    out = {}
    for parameter, group in table.groupby("parameter"):
        values = group["value"]
        # negative values are error codes; wind direction may legitimately be 0
        values = values[(values >= 0) & (values < (361 if parameter == "wind_direction" else 5000))]
        if parameter == "wind_direction":  # average the unit vectors, not the angles
            rad = values * 3.141592653589793 / 180.0
            import numpy as np

            x, y = hourly(np.cos(rad)), hourly(np.sin(rad))
            out[parameter] = (np.degrees(np.arctan2(y, x)) % 360).round(0)
        else:
            out[parameter] = hourly(values).round(2)
    return out


def fetch_wide(stations: pd.DataFrame, parameters, cache: Path) -> dict:
    session = openaq_archive.make_session()
    wide: dict = {p: {} for p in parameters}
    for i, station in enumerate(stations.itertuples(), 1):
        part = cache / f"{station.station_id}_{'-'.join(parameters)}_{START}_{END}.pkl"
        if part.exists():
            frame = pd.read_pickle(part)
        else:
            rows = openaq_archive.fetch_station_rows(station.station_id, YEARS, parameters, session=session)
            frame = station_frame(rows)
            pd.to_pickle(frame, part)
        for parameter, series in frame.items():
            wide[parameter][station.station_id] = series
        print(f"[{i}/{len(stations)}] {station.name}: {sorted(frame)}", flush=True)
    return wide


def save(columns: dict, path: Path) -> None:
    frame = pd.DataFrame(columns).rename_axis("timestamp")
    frame.to_csv(path)
    print(f"{path.name}: {frame.shape}, filled {100 * frame.notna().mean().mean():.0f}%", flush=True)


def gases(cache: Path) -> None:
    stations = pd.read_csv(STATION_DIR / "stations.csv")
    for parameter, columns in fetch_wide(stations, GASES, cache).items():
        if columns:
            save(columns, STATION_DIR / f"{parameter}_hourly.csv.gz")


def upwind(cache: Path) -> None:
    path = STATION_DIR / "upwind_stations.csv"
    if not path.exists():
        found = openaq_archive.discover_stations(UPWIND_BOX, YEARS)
        south, west, north, east = CITY_BOX
        outside = [s for s in found if not (south <= s["lat"] <= north and west <= s["lon"] <= east)]
        pd.DataFrame(outside).to_csv(path, index=False)
    stations = pd.read_csv(path)
    print(f"{len(stations)} upwind stations", flush=True)
    # PM10 and NO2 too: the restriction study compares them inside and outside NCR
    for parameter, columns in fetch_wide(stations, ("pm25", "pm10", "no2"), cache).items():
        save(columns, STATION_DIR / f"upwind_{parameter}_hourly.csv.gz")


def forecasts(cache: Path) -> None:
    names = [f"{v}_previous_day{d}" for v in FORECAST_VARIABLES for d in (1, 2, 3)]
    frames = []
    for start in pd.date_range(START, END, freq="3MS").union([pd.Timestamp(START)]):
        end = min(start + pd.DateOffset(months=3) - pd.Timedelta(days=1), pd.Timestamp(END))
        response = requests.get(
            "https://previous-runs-api.open-meteo.com/v1/forecast",
            params={"latitude": CENTRE[0], "longitude": CENTRE[1], "hourly": ",".join(names),
                    "start_date": start.date().isoformat(), "end_date": end.date().isoformat(),
                    "timezone": "Asia/Kolkata"},
            timeout=180,
        )
        response.raise_for_status()
        frames.append(pd.DataFrame(response.json()["hourly"]))
    table = pd.concat(frames).drop_duplicates("time").sort_values("time")
    table.to_csv(STATION_DIR / "forecast_weather.csv.gz", index=False)
    print(f"forecast_weather.csv.gz: {table.shape}, filled {100 * table.notna().mean().mean():.0f}%")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("what", choices=("gases", "upwind", "forecasts"))
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "airward_station_cache"))
    parser.add_argument("--city", default="delhi")
    args = parser.parse_args()
    global STATION_DIR, CENTRE
    city = get_city(args.city)
    STATION_DIR, CENTRE = city.station_dir, city.centre
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    {"gases": gases, "upwind": upwind, "forecasts": forecasts}[args.what](cache)


if __name__ == "__main__":
    main()
