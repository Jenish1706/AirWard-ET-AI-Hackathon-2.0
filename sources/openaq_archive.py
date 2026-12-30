"""
CPCB / state pollution board station readings, via OpenAQ's public data archive.

The archive (https://openaq-data-archive.s3.amazonaws.com) republishes the
CAAQMS measurements and needs no API key or account.  Layout::

    records/csv.gz/locationid=<id>/year=<yyyy>/month=<mm>/location-<id>-<yyyymmdd>.csv.gz

Each file holds one station-day of sub-hourly values for every parameter.
"""

from __future__ import annotations

import csv
import gzip
import io
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, Iterable, List, Optional, Tuple

import requests
from urllib3.util.retry import Retry

ARCHIVE_URL = "https://openaq-data-archive.s3.amazonaws.com/"
_KEY = re.compile(r"<Key>(.*?)</Key>")
_TOKEN = re.compile(r"<NextContinuationToken>(.*?)</NextContinuationToken>")
LOGGER = logging.getLogger(__name__)


def make_session(pool: int = 64) -> requests.Session:
    session = requests.Session()
    retry = Retry(total=5, backoff_factor=0.5, status_forcelist=(429, 500, 502, 503, 504))
    adapter = requests.adapters.HTTPAdapter(pool_connections=pool, pool_maxsize=pool, max_retries=retry)
    session.mount("https://", adapter)
    return session


def list_keys(session: requests.Session, prefix: str, limit: Optional[int] = None) -> List[str]:
    keys: List[str] = []
    params = {"list-type": 2, "prefix": prefix, "max-keys": limit or 1000}
    while True:
        response = session.get(ARCHIVE_URL, params=params, timeout=60)
        response.raise_for_status()
        keys.extend(_KEY.findall(response.text))
        token = _TOKEN.search(response.text)
        if limit or not token:
            return keys
        params["continuation-token"] = token.group(1)


def read_file(session: requests.Session, key: str) -> List[dict]:
    response = session.get(ARCHIVE_URL + key, timeout=60)
    response.raise_for_status()
    text = io.TextIOWrapper(gzip.GzipFile(fileobj=io.BytesIO(response.content)), encoding="utf-8")
    return list(csv.DictReader(text))


def read_day(session: requests.Session, key: str) -> List[dict]:
    """One station-day.  A damaged file is skipped with a warning; a download that
    keeps failing raises, so that a gap is never saved as if nothing was measured."""
    try:
        return read_file(session, key)
    except (gzip.BadGzipFile, EOFError, UnicodeDecodeError) as exc:
        LOGGER.warning("Skipped damaged file %s: %s", key, exc)
        return []


def discover_stations(
    bbox: Tuple[float, float, float, float],
    years: Iterable[int],
    id_range: Tuple[int, int] = (1, 14000),
    workers: int = 48,
) -> List[Dict]:
    """Locations inside ``bbox`` (south, west, north, east) with data in ``years``."""
    south, west, north, east = bbox
    session = make_session()
    unchecked: List[int] = []

    def probe(location_id: int) -> Optional[Dict]:
        for year in years:
            try:
                keys = list_keys(session, f"records/csv.gz/locationid={location_id}/year={year}/", limit=1)
                if not keys:
                    continue
                row = read_file(session, keys[0])[0]
                lat, lon = float(row["lat"]), float(row["lon"])
            except (requests.RequestException, OSError, KeyError, IndexError, ValueError):
                unchecked.append(location_id)
                return None
            if south <= lat <= north and west <= lon <= east:
                return {"station_id": location_id, "name": row["location"], "lat": lat, "lon": lon}
            return None
        return None

    with ThreadPoolExecutor(workers) as pool:
        found = [hit for hit in pool.map(probe, range(*id_range)) if hit]
    if unchecked:
        LOGGER.warning("%d locations could not be checked; run again to include them.", len(unchecked))
    return found


def fetch_station_values(
    location_id: int,
    years: Iterable[int],
    parameter: str = "pm25",
    session: Optional[requests.Session] = None,
    workers: int = 48,
) -> List[Tuple[str, float]]:
    """All ``(iso_datetime, value)`` pairs of one parameter for one station."""
    session = session or make_session()
    keys: List[str] = []
    for year in years:
        keys.extend(list_keys(session, f"records/csv.gz/locationid={location_id}/year={year}/"))

    def one(key: str) -> List[Tuple[str, float]]:
        rows = read_day(session, key)
        out = []
        for row in rows:
            if row.get("parameter") == parameter:
                try:
                    out.append((row["datetime"], float(row["value"])))
                except (KeyError, ValueError):
                    continue
        return out

    with ThreadPoolExecutor(workers) as pool:
        return [pair for chunk in pool.map(one, keys) for pair in chunk]


def fetch_station_rows(
    location_id: int,
    years: Iterable[int],
    parameters: Iterable[str],
    session: Optional[requests.Session] = None,
    workers: int = 48,
) -> List[Tuple[str, str, float]]:
    """``(iso_datetime, parameter, value)`` for several parameters of one station."""
    session = session or make_session()
    wanted = set(parameters)
    keys: List[str] = []
    for year in years:
        keys.extend(list_keys(session, f"records/csv.gz/locationid={location_id}/year={year}/"))

    def one(key: str) -> List[Tuple[str, str, float]]:
        rows = read_day(session, key)
        out = []
        for row in rows:
            if row.get("parameter") in wanted:
                try:
                    out.append((row["datetime"], row["parameter"], float(row["value"])))
                except (KeyError, ValueError):
                    continue
        return out

    with ThreadPoolExecutor(workers) as pool:
        return [item for chunk in pool.map(one, keys) for item in chunk]
