"""
Fetch hourly PM2.5 from Delhi-NCR monitoring stations, with matching weather
and CAMS history, into ``data/stations``.

Usage
-----
python experiments/fetch_stations.py --start 2025-02-01 --end 2026-12-26

Outputs
-------
stations.csv          station_id, name, lat, lon (kept if it already exists)
pm25_hourly.csv.gz    one column per station, IST hour-ending timestamps
weather_delhi_*.csv, openmeteo_aq_delhi_*.csv   city-centre ERA5 / CAMS
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.cities import get_city  # noqa: E402
from sources import openaq_archive  # noqa: E402
from sources.csv_utils import write_csv  # noqa: E402
from sources.openmeteo_weather import fetch_history, hourly_to_rows  # noqa: E402

FLATLINE_HOURS = 24  # identical value this long = stuck sensor


def to_hourly(pairs, start: str, end: str) -> pd.Series:
    """Sub-hourly readings -> hourly means labelled by the hour *ending* them,
    so a value stamped t only uses readings available at t."""
    if not pairs:
        return pd.Series(dtype=float)
    stamps = pd.to_datetime([p[0] for p in pairs], utc=True).tz_convert("Asia/Kolkata").tz_localize(None)
    values = pd.Series([p[1] for p in pairs], index=stamps, dtype=float)
    values = values[(values > 0) & (values < 1000)]
    hourly = values.groupby(values.index.ceil("h")).mean()
    index = pd.date_range(start, pd.Timestamp(end) + pd.Timedelta(hours=23), freq="h")
    hourly = hourly.reindex(index)
    run = hourly.ne(hourly.shift()).cumsum()
    stuck = hourly.groupby(run).transform("size") >= FLATLINE_HOURS
    return hourly.mask(stuck).round(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--start", default="2025-02-01")
    parser.add_argument("--end", default="2026-12-26")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "airward_station_cache"))
    parser.add_argument("--city", default="delhi")
    args = parser.parse_args()
    city = get_city(args.city)
    STATION_DIR = city.station_dir

    STATION_DIR.mkdir(parents=True, exist_ok=True)
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    years = range(int(args.start[:4]), int(args.end[:4]) + 1)

    stations_path = STATION_DIR / "stations.csv"
    if not stations_path.exists():
        found = openaq_archive.discover_stations(city.bbox, years)
        pd.DataFrame(found).to_csv(stations_path, index=False)
    stations = pd.read_csv(stations_path)
    print(f"{len(stations)} stations")

    session = openaq_archive.make_session()
    columns = {}
    for i, station in enumerate(stations.itertuples(), 1):
        part = cache / f"{station.station_id}_{args.start}_{args.end}.pkl"
        if part.exists():
            series = pd.read_pickle(part)
        else:
            pairs = openaq_archive.fetch_station_values(station.station_id, years, session=session)
            series = to_hourly(pairs, args.start, args.end)
            series.to_pickle(part)
        columns[station.station_id] = series
        print(f"[{i}/{len(stations)}] {station.name}: {int(series.notna().sum())} hours", flush=True)

    frame = pd.DataFrame(columns).rename_axis("timestamp")
    frame.to_csv(STATION_DIR / "pm25_hourly.csv.gz")
    print(f"pm25: {frame.shape} -> {STATION_DIR / 'pm25_hourly.csv.gz'}; "
          f"filled {100 * np.isfinite(frame.to_numpy()).mean():.0f}%")

    for kind, tag in (("air_quality", "openmeteo_aq"), ("weather", "weather")):
        rows = hourly_to_rows(fetch_history(city.key, args.start, args.end, kind=kind))
        path = STATION_DIR / f"{tag}_{city.key}_{args.start}_{args.end}.csv"
        write_csv(rows, path)
        print(f"{kind}: {len(rows)} rows -> {path}")


if __name__ == "__main__":
    main()
