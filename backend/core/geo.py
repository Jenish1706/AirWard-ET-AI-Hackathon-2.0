"""Map geometry: the 1 km grid, road points from OSM lines, and ward polygons."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import List, Tuple, Dict

import numpy as np
import pandas as pd

from core.config import GRID_RESOLUTION, ROAD_POINT_CAP, ROAD_SAMPLE_SPACING_KM

_WKT_COORDS = re.compile(r"(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def parse_wkt_coords(wkt: object) -> List[Tuple[float, float]]:
    """Return (lat, lon) vertices of a WKT LINESTRING/POLYGON (WKT is lon lat)."""
    if not isinstance(wkt, str) or not wkt:
        return []
    return [(float(lat), float(lon)) for lon, lat in _WKT_COORDS.findall(wkt)]


def _haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def _densify(arr: np.ndarray, seg_km: np.ndarray, spacing_km: float) -> np.ndarray:
    """Points along a polyline no more than ``spacing_km`` apart (incl. vertices)."""
    pieces = [arr[-1:]]
    for i, length in enumerate(seg_km):
        n = max(1, int(np.ceil(length / spacing_km)))
        t = (np.arange(n) / n)[:, None]
        pieces.append(arr[i] + t * (arr[i + 1] - arr[i]))
    return np.vstack(pieces[1:] + pieces[:1])


def road_points(df_roads: pd.DataFrame, cap: int = ROAD_POINT_CAP,
                spacing_km: float = ROAD_SAMPLE_SPACING_KM) -> Tuple[List[Tuple[float, float]], float]:
    """Points along the road network (for distance-to-road) and total length (km).

    Each road is sampled every ``spacing_km`` so nearest-road distances are
    accurate at sub-kilometer grid resolution; ``cap`` bounds memory.
    """
    chunks: List[np.ndarray] = []
    total_km = 0.0
    for wkt in df_roads.get("geometry_wkt", pd.Series(dtype=object)):
        coords = parse_wkt_coords(wkt)
        if not coords:
            continue
        arr = np.asarray(coords, dtype=float)
        if len(arr) >= 2:
            seg = _haversine_km(arr[:-1, 0], arr[:-1, 1], arr[1:, 0], arr[1:, 1])
            total_km += float(seg.sum())
            chunks.append(_densify(arr, seg, spacing_km))
        else:
            chunks.append(arr)
    if not chunks:
        return [], 0.0
    points = np.vstack(chunks)
    # Dense OSM vertices on curves are redundant: keep one point per lattice
    # cell of half the sample spacing (deterministic, no coverage gaps).
    lattice_deg = (spacing_km / 2.0) / 111.32
    _, keep = np.unique(np.round(points / lattice_deg).astype(np.int64), axis=0, return_index=True)
    points = points[np.sort(keep)]
    if len(points) > cap:
        rng = np.random.default_rng(42)
        points = points[np.sort(rng.choice(len(points), size=cap, replace=False))]
    return [(float(a), float(b)) for a, b in points], round(total_km, 1)


def grid_cells(bbox: Tuple[float, float, float, float], resolution: float = GRID_RESOLUTION) -> List[Dict[str, float]]:
    """Cell centres covering a (south, west, north, east) box."""
    south, west, north, east = bbox
    # round before ceil, so float error does not add a row outside the city
    rows = int(math.ceil(round((north - south) / resolution, 9)))
    cols = int(math.ceil(round((east - west) / resolution, 9)))
    return [{"lat": round(south + (r + 0.5) * resolution, 6), "lon": round(west + (c + 0.5) * resolution, 6)}
            for r in range(rows) for c in range(cols)]


def points_in_polygon(lat: np.ndarray, lon: np.ndarray, ring: np.ndarray) -> np.ndarray:
    """Ray casting; ``ring`` is (n, 2) of (lon, lat)."""
    inside = np.zeros(len(lat), dtype=bool)
    x1, y1 = ring[:-1, 0], ring[:-1, 1]
    x2, y2 = ring[1:, 0], ring[1:, 1]
    for a, b, c, d in zip(x1, y1, x2, y2):
        crosses = (b > lat) != (d > lat)
        if crosses.any():
            inside[crosses] ^= lon[crosses] < a + (lat[crosses] - b) * (c - a) / (d - b)
    return inside


def _ward_name(raw: str) -> str:
    """Title case, with roman numerals kept and stray spaces around dashes removed."""
    name = " ".join(str(raw).split()).title()
    name = re.sub(r"\s*-\s*", "-", name)
    return re.sub(r"\b(Ii|Iii|Iv|Vi)\b", lambda m: m.group(1).upper(), name)


class Wards:
    def __init__(self, path: Path, name_property: str, number_property: str,
                 bbox: Tuple[float, float, float, float]) -> None:
        features = json.loads(Path(path).read_text(encoding="utf-8"))["features"]
        south, west, north, east = bbox
        self.names: List[str] = []
        self.numbers: List[str] = []
        self.rings: List[List[np.ndarray]] = []  # outer rings per ward
        for feature in features:
            number = str(feature["properties"][number_property])
            name = str(feature["properties"][name_property] or "").strip()
            self.names.append(_ward_name(name) if name and name.lower() != "none" else f"Ward {number}")
            self.numbers.append(number)
            geometry = feature["geometry"]
            polygons = geometry["coordinates"] if geometry["type"] == "MultiPolygon" else [geometry["coordinates"]]
            self.rings.append([np.asarray(p[0], dtype=float)[:, :2] for p in polygons])
        # sample points per ward on a ~200 m lattice, so small wards get some
        res = 1.0 / 480.0
        lats = np.arange(south + res / 2, north, res)
        lons = np.arange(west + res / 2, east, res)
        self.samples: List[np.ndarray] = []
        for rings in self.rings:
            outline = np.vstack(rings)
            (lo_x, lo_y), (hi_x, hi_y) = outline.min(axis=0), outline.max(axis=0)
            la = lats[(lats >= lo_y) & (lats <= hi_y)]
            lo = lons[(lons >= lo_x) & (lons <= hi_x)]
            grid_lat, grid_lon = (a.ravel() for a in np.meshgrid(la, lo, indexing="ij"))
            inside = np.zeros(len(grid_lat), bool)
            for ring in rings:
                inside |= points_in_polygon(grid_lat, grid_lon, ring)
            points = np.column_stack([grid_lat[inside], grid_lon[inside]])
            if not len(points):
                points = outline[:, ::-1].mean(axis=0, keepdims=True)
            self.samples.append(points)
        self.centroids = np.array([p.mean(axis=0) for p in self.samples])

    def index_of(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Ward row for each point, -1 outside every ward."""
        lat, lon = np.atleast_1d(lat).astype(float), np.atleast_1d(lon).astype(float)
        out = np.full(len(lat), -1)
        for i, rings in enumerate(self.rings):
            for ring in rings:
                todo = np.flatnonzero((out < 0) & (lon >= ring[:, 0].min()) & (lon <= ring[:, 0].max())
                                      & (lat >= ring[:, 1].min()) & (lat <= ring[:, 1].max()))
                if len(todo):
                    out[todo[points_in_polygon(lat[todo], lon[todo], ring)]] = i
        return out
