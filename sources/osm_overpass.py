"""
OpenStreetMap Overpass API

Fetches:

- Roads
- Hospitals
- Schools
- Industrial Areas

Documentation
-------------
https://wiki.openstreetmap.org/wiki/Overpass_API

No API key required.

Please be respectful of the public Overpass servers.
"""

from __future__ import annotations

import json
import logging
import os
import time
import requests

from sources.config import (
    USER_AGENT,
    CITY_BBOX,
)
from sources.csv_utils import write_csv
from sources.http_utils import build_session, response_json
from sources.output_utils import raw_output_path

LOGGER = logging.getLogger(__name__)

# Kumi is retained as the established primary endpoint; the official public
# endpoint is a fallback for transient service outages. Queries are read-only.
OVERPASS_URLS = (
    "https://overpass.kumi.systems/api/interpreter",
    "https://overpass-api.de/api/interpreter",
)
OVERPASS_TIMEOUT = (
    float(os.getenv("OVERPASS_CONNECT_TIMEOUT", "3")),
    float(os.getenv("OVERPASS_READ_TIMEOUT", "10")),
)
# Retrying a long-running POST read can multiply the pipeline wall-clock time.
# Use endpoint failover instead, while retaining one retry for connection/status.
OVERPASS_SESSION = build_session(
    total_retries=1,
    connect_retries=1,
    read_retries=0,
    status_retries=1,
)

# ==========================================================
# Query Templates
# ==========================================================

QUERIES = {

    "roads": """
        [out:json][timeout:60];
        (
          way["highway"~"^(motorway|trunk|primary|secondary|tertiary)$"]({s},{w},{n},{e});
        );
        out geom;
    """,

    "hospitals": """
        [out:json][timeout:60];
        (
          node["amenity"="hospital"]({s},{w},{n},{e});
          way["amenity"="hospital"]({s},{w},{n},{e});
        );
        out center;
    """,

    "schools": """
        [out:json][timeout:60];
        (
          node["amenity"="school"]({s},{w},{n},{e});
          way["amenity"="school"]({s},{w},{n},{e});
        );
        out center;
    """,

    "industrial": """
        [out:json][timeout:60];
        (
          way["landuse"="industrial"]({s},{w},{n},{e});
          node["industrial"]({s},{w},{n},{e});
        );
        out center;
    """,
}

# ==========================================================
# Helpers
# ==========================================================

def _get_bbox(city: str):

    if city not in CITY_BBOX:
        raise ValueError(
            f"Unknown city '{city}'. "
            "Add it to CITY_BBOX in sources/config.py."
        )

    return CITY_BBOX[city]


# ==========================================================
# Fetch Layer
# ==========================================================

def fetch_layer(
    city: str,
    layer: str,
) -> dict:

    if layer not in QUERIES:
        raise ValueError(
            f"Unknown layer '{layer}'. "
            f"Available: {list(QUERIES.keys())}"
        )

    south, west, north, east = _get_bbox(city)

    query = QUERIES[layer].format(
        s=south,
        w=west,
        n=north,
        e=east,
    )

    errors = []
    for endpoint in OVERPASS_URLS:
        try:
            response = OVERPASS_SESSION.post(
                endpoint,
                data={"data": query},
                headers={"User-Agent": USER_AGENT},
                timeout=OVERPASS_TIMEOUT,
            )
            response.raise_for_status()
            data = response_json(response, "Overpass API")
            if "remark" in data:
                raise RuntimeError(f"Overpass API error: {data['remark']}")
            if not isinstance(data.get("elements", []), list):
                raise RuntimeError("Overpass API returned an invalid elements payload.")
            return data
        except requests.Timeout as exc:
            # A second public endpoint after a full read timeout would double
            # the layer's latency. Degrade this layer and continue the run.
            errors.append(str(exc))
            break
        except (requests.RequestException, RuntimeError) as exc:
            errors.append(str(exc))

    raise RuntimeError(
        "Overpass failed across all configured endpoints: "
        + "; ".join(errors)
    ) from None


# ==========================================================
# Convert Elements
# ==========================================================

def elements_to_rows(
    data: dict,
    layer: str,
) -> list[dict]:

    rows = []

    for element in data.get("elements", []):

        latitude = element.get("lat")
        longitude = element.get("lon")

        if latitude is None and "center" in element:

            latitude = element["center"].get("lat")
            longitude = element["center"].get("lon")

        tags = element.get("tags", {})
        if not isinstance(tags, dict):
            tags = {}

        geometry_wkt = _geometry_wkt(element.get("geometry"))
        row = {
            "layer": layer,
            "osm_type": element.get("type"),
            "osm_id": element.get("id"),
            "lat": latitude,
            "lon": longitude,
            "name": tags.get("name", ""),
            "geometry_wkt": geometry_wkt,
            "tags_json": json.dumps(tags, ensure_ascii=False, sort_keys=True),
        }

        rows.append(row)

    return rows


def _geometry_wkt(geometry: object) -> str | None:
    """Convert an Overpass way geometry into portable WKT, when supplied."""

    if not isinstance(geometry, list):
        return None

    coordinates = [
        (point.get("lon"), point.get("lat"))
        for point in geometry
        if isinstance(point, dict)
        and isinstance(point.get("lon"), (int, float))
        and isinstance(point.get("lat"), (int, float))
    ]
    if len(coordinates) < 2:
        return None

    values = ", ".join(f"{lon:.7f} {lat:.7f}" for lon, lat in coordinates)
    return f"LINESTRING ({values})"


# ==========================================================
# Save JSON
# ==========================================================

def save_json(
    data: dict,
    city: str,
    layer: str,
) -> str:

    output = raw_output_path(f"osm_{layer}", city, ".json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(data, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    return str(output)


# ==========================================================
# Save CSV
# ==========================================================

def save_csv(
    data: dict,
    city: str,
    layer: str,
) -> str:

    rows = elements_to_rows(data, layer)

    output = raw_output_path(f"osm_{layer}", city, ".csv")

    return write_csv(rows, output)


# ==========================================================
# Fetch Everything
# ==========================================================

def fetch_all_layers(
    city: str,
) -> dict[str, str]:

    paths = {}

    all_rows = []

    for layer in QUERIES:

        print(f"Downloading {layer}...")

        try:
            data = fetch_layer(city, layer)
            paths[layer] = save_csv(data, city, layer)
            all_rows.extend(elements_to_rows(data, layer))
        except Exception as exc:
            LOGGER.warning("Skipping OSM layer '%s': %s", layer, exc)
            print(f"[SKIPPED] OSM {layer}: {exc}")
        finally:
            # Respect shared public Overpass servers between layer requests.
            time.sleep(2)

    if not paths:
        raise RuntimeError("All OSM layers failed; no OSM artifact was produced.")

    combined = raw_output_path("osm_all_layers", city, ".csv")

    paths["combined"] = write_csv(
        all_rows,
        combined,
    )

    return paths


# ==========================================================
# CLI
# ==========================================================

if __name__ == "__main__":

    import sys

    city = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "delhi"
    )

    layer = (
        sys.argv[2]
        if len(sys.argv) > 2
        else None
    )

    if layer:

        data = fetch_layer(city, layer)

        print(
            save_csv(
                data,
                city,
                layer,
            )
        )

    else:

        outputs = fetch_all_layers(city)

        for layer_name, path in outputs.items():
            print(f"{layer_name}: {path}")
