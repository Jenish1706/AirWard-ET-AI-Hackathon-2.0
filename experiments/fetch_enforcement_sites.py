"""
Fetch the OpenStreetMap features an inspector could be sent to.

Writes ``data/stations/enforcement_sites.csv`` (kind, name, lat, lon, osm_id).
OSM coverage is volunteer-mapped and incomplete; it is not a permit registry.

Usage
-----
python experiments/fetch_enforcement_sites.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import requests

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.cities import get_city  # noqa: E402

ENDPOINTS = (
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
)
SELECTORS = {
    "construction": ['["landuse"="construction"]', '["building"="construction"]'],
    "landfill": ['["landuse"="landfill"]'],
    "industrial": ['["landuse"="industrial"]', '["man_made"="works"]'],
    "power_plant": ['["power"="plant"]["plant:source"~"coal|gas|oil|waste"]'],
    "brickworks": ['["industrial"="brickyard"]', '["craft"="brickmaker"]'],
    "quarry": ['["landuse"="quarry"]'],
    "bus_depot": ['["amenity"="bus_depot"]', '["landuse"="depot"]'],
}


def query(selectors, bbox) -> list:
    box = ",".join(str(v) for v in bbox)
    body = "".join(f"nwr{s}({box});" for s in selectors)
    text = f"[out:json][timeout:120];({body});out center tags;"
    last = None
    for attempt in range(4):
        url = ENDPOINTS[attempt % len(ENDPOINTS)]
        try:
            response = requests.post(url, data={"data": text}, timeout=150,
                                     headers={"User-Agent": "airward-research-pipeline"})
            response.raise_for_status()
            return response.json()["elements"]
        except (requests.RequestException, ValueError, KeyError) as exc:
            last = exc
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"Overpass unavailable: {last}")


def main() -> None:
    city = get_city(sys.argv[1] if len(sys.argv) > 1 else "delhi")
    STATION_DIR = city.station_dir
    rows = []
    for kind, selectors in SELECTORS.items():
        for element in query(selectors, city.bbox):
            point = element.get("center", element)
            if "lat" not in point:
                continue
            tags = element.get("tags", {})
            rows.append({
                "kind": kind,
                "name": tags.get("name:en") or tags.get("name") or "",
                "lat": round(point["lat"], 6),
                "lon": round(point["lon"], 6),
                "osm_id": f"{element['type']}/{element['id']}",
            })
        print(kind, sum(r["kind"] == kind for r in rows), flush=True)

    STATION_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows).drop_duplicates(subset="osm_id")
    frame.to_csv(STATION_DIR / "enforcement_sites.csv", index=False)
    print(f"{len(frame)} sites -> {STATION_DIR / 'enforcement_sites.csv'}")


if __name__ == "__main__":
    main()
