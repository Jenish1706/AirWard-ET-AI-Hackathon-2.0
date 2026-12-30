"""
Daily fire activity in Punjab and Haryana from the NOAA-20 VIIRS instrument.

2025 comes from the NASA FIRMS country file, 2026 from NOAA's open archive of
the same instrument (``noaa-nesdis-n20-pds``, VIIRS_EFIRE_VIIRSI_EDR).  Only
the daytime overpass is used, in both.  Writes ``data/stations/fires_daily.csv``
and ``fire_points.csv``.

Every daytime file's coverage outline is checked on every day: overpass clock
times drift by more than half an hour over a year, so they cannot be predicted
from a few sample days.  A day whose files do not cover the region is left out
(unknown), not written as zero.

Needs h5py (the app does not):  pip install h5py

    python experiments/fetch_fires.py
"""

from __future__ import annotations

import io
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.config import STATION_DIR  # noqa: E402

BUCKET = "https://noaa-nesdis-n20-pds.s3.amazonaws.com/"
PRODUCT = "VIIRS_EFIRE_VIIRSI_EDR"
FIRMS_URL = "https://firms.modaps.eosdis.nasa.gov/data/country/viirs-jpss1/2025/viirs-jpss1_2025_India.csv"
# Wheat (April-May) and rice (October-December) residue burning; other months count as zero.
BURNING_MONTHS = (4, 5, 10, 11, 12)
# Fires inside the city are kept one by one, for the inspection list.
CITY_BOX = dict(lat=(28.40, 28.90), lon=(76.80, 77.40))
# Indian Punjab and Haryana: where crop-residue smoke reaching Delhi starts.
BOX = dict(lat=(28.8, 32.3), lon=(74.5, 77.6))
START_2026, END = "2026-01-01", "2026-12-26"
# The afternoon overpass, including the edges of the orbits either side of it (UTC).
DAY_PREFIXES = ("063", "064", "065", "07", "08", "09", "100", "101", "102")


def session() -> requests.Session:
    s = requests.Session()
    s.mount("https://", requests.adapters.HTTPAdapter(pool_connections=48, pool_maxsize=48, max_retries=4))
    return s


HTTP = session()


def list_day(day: pd.Timestamp) -> list:
    """Granules of one day that start between 06:30 and 10:30 UTC."""
    keys = []
    for hour in DAY_PREFIXES:
        prefix = f"{PRODUCT}/{day:%Y/%m/%d}/EFIRE-VIIRSI_v1r3_n20_s{day:%Y%m%d}{hour}"
        response = HTTP.get(BUCKET, params={"list-type": 2, "prefix": prefix}, timeout=90)
        response.raise_for_status()  # an error page must not read as "no files that day"
        keys += re.findall(r"<Key>(.*?)</Key>", response.text)
    return keys


def _inside(lon: float, lat: float, ring: np.ndarray) -> bool:
    x, y = ring[:, 0], ring[:, 1]
    x2, y2 = np.roll(x, -1), np.roll(y, -1)
    crosses = (y > lat) != (y2 > lat)
    return bool(np.sum(lon < x[crosses] + (lat - y[crosses]) * (x2[crosses] - x[crosses])
                       / (y2[crosses] - y[crosses])) % 2)


def granule_covers(key: str) -> bool:
    """The coverage outline is near the start of the file: read only that."""
    for size in (32_768, 262_144):
        head = HTTP.get(BUCKET + key, headers={"Range": f"bytes=0-{size - 1}"}, timeout=90)
        head.raise_for_status()
        match = re.search(rb"POLYGON\(\(([-\d. ,]+)\)\)", head.content)
        if match:
            break
    else:
        return False
    ring = np.array([[float(v) for v in pair.split()] for pair in match.group(1).decode().split(",")])
    points = [(lon, lat) for lon in (BOX["lon"][0], 76.0, BOX["lon"][1]) for lat in (BOX["lat"][0], 30.5, BOX["lat"][1])]
    points.append((sum(CITY_BOX["lon"]) / 2, sum(CITY_BOX["lat"]) / 2))
    return any(_inside(lon, lat, ring) for lon, lat in points)


def inside_box(lat, lon, box) -> np.ndarray:
    return ((lat >= box["lat"][0]) & (lat <= box["lat"][1]) & (lon >= box["lon"][0]) & (lon <= box["lon"][1]))


def granule_fires(key: str) -> tuple:
    """(detections and power in Punjab-Haryana, [(lat, lon, power)] inside the city)."""
    import h5py

    response = HTTP.get(BUCKET + key, timeout=180)
    response.raise_for_status()
    data = response.content
    with h5py.File(io.BytesIO(data), "r") as nc:
        if nc["FP_Latitude"].shape[0] == 0:
            return 0, 0.0, []
        lat, lon = nc["FP_Latitude"][:], nc["FP_Longitude"][:]
        power = nc["FP_FireRadiativePower"][:]
    region, city = inside_box(lat, lon, BOX), inside_box(lat, lon, CITY_BOX)
    points = [(float(a), float(b), float(c)) for a, b, c in zip(lat[city], lon[city], power[city])]
    return int(region.sum()), float(np.nansum(power[region])), points


def start_time(key: str) -> str:
    return re.search(r"_s\d{8}(\d{4})", key).group(1)


def noaa_days(pool: ThreadPoolExecutor, first: str, last: str, points: list) -> pd.DataFrame:
    days = pd.date_range(first, last, freq="D")

    def one(day):
        if day.month not in BURNING_MONTHS:
            return {"date": day.date().isoformat(), "count": 0, "frp": 0.0, "source": "outside burning months"}
        keys = [key for key in list_day(day) if granule_covers(key)]
        if not keys:
            return None  # no file covers the region: unknown, not zero
        results = [granule_fires(key) for key in keys]
        points.extend((day.date().isoformat(), *p) for r in results for p in r[2])
        return {"date": day.date().isoformat(), "count": sum(r[0] for r in results),
                "frp": round(sum(r[1] for r in results), 1), "granules": len(keys), "source": "NOAA-20 EFIRE"}

    rows = []
    for n, row in enumerate(pool.map(one, days), 1):
        if row:
            rows.append(row)
        if n % 30 == 0:
            print(f"{n}/{len(days)} days", flush=True)
    return pd.DataFrame(rows)


def firms_2025(points: list) -> pd.DataFrame:
    frames = []
    with HTTP.get(FIRMS_URL, stream=True, timeout=600) as response:
        response.raise_for_status()
        for chunk in pd.read_csv(response.raw, chunksize=200_000):
            day = chunk["daynight"] == "D"
            city = day & chunk["latitude"].between(*CITY_BOX["lat"]) & chunk["longitude"].between(*CITY_BOX["lon"])
            points.extend(
                (r.acq_date, r.latitude, r.longitude, r.frp) for r in chunk[city].itertuples()
                if int(r.acq_date[5:7]) in BURNING_MONTHS)
            keep = day & chunk["latitude"].between(*BOX["lat"]) & chunk["longitude"].between(*BOX["lon"])
            frames.append(chunk.loc[keep, ["acq_date", "frp"]])
    table = pd.concat(frames)
    daily = table.groupby("acq_date")["frp"].agg(["count", "sum"]).rename(columns={"sum": "frp"})
    daily = daily.reindex(pd.date_range("2025-01-01", "2025-12-31").strftime("%Y-%m-%d"), fill_value=0)
    daily.index.name = "date"
    daily.loc[~pd.to_datetime(daily.index).month.isin(BURNING_MONTHS), ["count", "frp"]] = 0
    return daily.reset_index().assign(source="FIRMS NOAA-20", frp=lambda d: d["frp"].round(1))


def main() -> None:
    points: list = []
    old = firms_2025(points)
    print(f"2025: {int(old['count'].sum())} daytime detections", flush=True)
    with ThreadPoolExecutor(32) as pool:
        check = noaa_days(pool, "2025-11-01", "2025-11-20", [])
        both = check.merge(old, on="date", suffixes=("_noaa", "_firms"))
        print("overlap check, Nov 2025 (count NOAA vs FIRMS):",
              both[["count_noaa", "count_firms"]].sum().to_dict(),
              "corr", round(float(both["count_noaa"].corr(both["count_firms"])), 3), flush=True)
        new = noaa_days(pool, START_2026, END, points)
    table = pd.concat([old, new], ignore_index=True)[["date", "count", "frp", "source"]]
    table.to_csv(STATION_DIR / "fires_daily.csv", index=False)
    city = pd.DataFrame(points, columns=["date", "lat", "lon", "frp"]).drop_duplicates()
    city.round({"lat": 5, "lon": 5, "frp": 1}).to_csv(STATION_DIR / "fire_points.csv", index=False)
    print(f"fire_points.csv: {len(city)} detections inside the city")
    print(f"fires_daily.csv: {len(table)} days, 2026 detections {int(new['count'].sum())}")


if __name__ == "__main__":
    main()
