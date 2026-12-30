"""
Older winters (2018-2022) for training and for the restriction study.

Kept in ``data/past/<city>`` apart from what the app loads, so the server does
not hold them in memory.  The public archive has almost nothing for 2023-2024.

    python experiments/fetch_past.py --city delhi      # also: mumbai
    python experiments/fetch_past.py --city delhi --fires

Readings: OpenAQ archive.  Weather: Open-Meteo ERA5; CAMS only exists from
August 2022.  Fires (``--fires``): NASA FIRMS yearly India files, about 220 MB.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
for path in (REPO_ROOT, REPO_ROOT / "backend", REPO_ROOT / "experiments"):
    sys.path.insert(0, str(path))

import fetch_fires  # noqa: E402
import fetch_measurements  # noqa: E402
from core.cities import get_city  # noqa: E402
from fetch_stations import to_hourly  # noqa: E402
from sources import openaq_archive  # noqa: E402
from sources.csv_utils import write_csv  # noqa: E402
from sources.openmeteo_weather import fetch_history, hourly_to_rows  # noqa: E402

START, END = "2018-01-01", "2022-12-31"
CAMS_FROM = "2022-08-01"
YEARS = (2018, 2019, 2020, 2021, 2022)
PARAMETERS = ("pm25", "pm10", "no2")
PAST_DIR = REPO_ROOT / "data" / "past"


def readings(stations: pd.DataFrame, cache: Path) -> dict:
    """{parameter: {station_id: hourly series}}."""
    fetch_measurements.START, fetch_measurements.END = START, END
    session = openaq_archive.make_session()
    wide: dict = {p: {} for p in PARAMETERS}
    for i, station in enumerate(stations.itertuples(), 1):
        part = cache / f"past_{station.station_id}.pkl"
        if part.exists():
            frames = pd.read_pickle(part)
        else:
            rows = openaq_archive.fetch_station_rows(station.station_id, YEARS, PARAMETERS, session=session)
            frames = fetch_measurements.station_frame(rows)
            if rows:  # PM2.5 is cleaned exactly as the current data is
                pm25 = [(when, value) for when, parameter, value in rows if parameter == "pm25"]
                frames["pm25"] = to_hourly(pm25, START, END)
            pd.to_pickle(frames, part)
        for parameter in PARAMETERS:
            series = frames.get(parameter)
            if series is not None and series.notna().any():
                wide[parameter][station.station_id] = series
        have = frames.get("pm25")
        print(f"[{i}/{len(stations)}] {station.name}: {0 if have is None else int(have.notna().sum())} hours", flush=True)
    return wide


def save(columns: dict, ids, path: Path) -> None:
    index = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=23), freq="h")
    frame = pd.DataFrame(columns, index=index).reindex(columns=ids).rename_axis("timestamp")
    frame.to_csv(path)
    print(f"{path.name}: {frame.shape}, filled {100 * frame.notna().mean().mean():.0f}%", flush=True)


def fires(out: Path) -> None:
    points, frames = [], []
    for year in YEARS:
        fetch_fires.FIRMS_URL = ("https://firms.modaps.eosdis.nasa.gov/data/country/viirs-jpss1/"
                                 f"{year}/viirs-jpss1_{year}_India.csv")
        daily = fetch_fires.firms_2025(points) if year == 2025 else _year(year, points)
        print(f"{year}: {int(daily['count'].sum())} daytime detections", flush=True)
        frames.append(daily)
    pd.concat(frames).to_csv(out / "fires_daily.csv", index=False)


def _year(year: int, points: list) -> pd.DataFrame:
    """One FIRMS year, in the same shape as the current fire file."""
    chunks = []
    with fetch_fires.HTTP.get(fetch_fires.FIRMS_URL, stream=True, timeout=600) as response:
        response.raise_for_status()
        for chunk in pd.read_csv(response.raw, chunksize=200_000):
            keep = ((chunk["daynight"] == "D") & chunk["latitude"].between(*fetch_fires.BOX["lat"])
                    & chunk["longitude"].between(*fetch_fires.BOX["lon"]))
            chunks.append(chunk.loc[keep, ["acq_date", "frp"]])
    daily = pd.concat(chunks).groupby("acq_date")["frp"].agg(["count", "sum"]).rename(columns={"sum": "frp"})
    daily = daily.reindex(pd.date_range(f"{year}-01-01", f"{year}-12-31").strftime("%Y-%m-%d"), fill_value=0)
    daily.index.name = "date"
    daily.loc[~pd.to_datetime(daily.index).month.isin(fetch_fires.BURNING_MONTHS), ["count", "frp"]] = 0
    return daily.reset_index().assign(source="FIRMS NOAA-20", frp=lambda d: d["frp"].round(1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--city", default="delhi")
    parser.add_argument("--fires", action="store_true", help="only the fire files")
    parser.add_argument("--cache", default=str(Path(tempfile.gettempdir()) / "airward_station_cache"))
    args = parser.parse_args()
    city = get_city(args.city)
    out = PAST_DIR / city.key
    out.mkdir(parents=True, exist_ok=True)
    if args.fires:
        fires(out)
        return
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)

    for kind, tag, start in (("weather", "weather", START), ("air_quality", "openmeteo_aq", CAMS_FROM)):
        rows = hourly_to_rows(fetch_history(city.key, start, END, kind=kind))
        write_csv(rows, out / f"{tag}_{city.key}_{start}_{END}.csv")
        print(f"{kind}: {len(rows)} rows", flush=True)

    stations = pd.read_csv(city.station_dir / "stations.csv")
    stations.to_csv(out / "stations.csv", index=False)
    for parameter, columns in readings(stations, cache).items():
        save(columns, list(stations["station_id"]), out / f"{parameter}_hourly.csv.gz")

    upwind = city.station_dir / "upwind_stations.csv"
    if upwind.exists():
        places = pd.read_csv(upwind)
        places.to_csv(out / "upwind_stations.csv", index=False)
        for parameter, columns in readings(places, cache).items():
            save(columns, list(places["station_id"]), out / f"upwind_{parameter}_hourly.csv.gz")


if __name__ == "__main__":
    main()
