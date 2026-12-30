"""
Monitoring-station readings, city weather and land-use features.

Data is written by ``experiments/fetch_stations.py`` (readings, ERA5 weather,
CAMS) and ``experiments/fetch_enforcement_sites.py``.
"""

from __future__ import annotations

import glob
from functools import lru_cache
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from core.config import CITY_CONFIG, ROAD_SAMPLE_SPACING_KM, STATION_DIR
from core.geo import parse_wkt_coords, road_points

# A station enters the model only if it reports at least this share of hours.
MIN_COVERAGE = 0.5
# A gap this short is filled with the last reading when a forecast is issued.
MAX_STALE_HOURS = 3
WEATHER_NAMES = {
    "temperature_2m": "temperature", "relative_humidity_2m": "humidity", "wind_speed_10m": "wind_speed",
    "wind_direction_10m": "wind_direction", "surface_pressure": "pressure",
}

KM_PER_DEG_LAT = 111.32
_LAT0 = (CITY_CONFIG["lat_min"] + CITY_CONFIG["lat_max"]) / 2.0


def to_km(lat, lon) -> np.ndarray:
    """(n, 2) local equirectangular kilometre coordinates."""
    lat = np.atleast_1d(np.asarray(lat, dtype=float))
    lon = np.atleast_1d(np.asarray(lon, dtype=float))
    # one reference latitude per city, so distances agree between calls
    reference = _LAT0 if not len(lat) or lat[0] > 24.0 else 19.1
    return np.column_stack([lat * KM_PER_DEG_LAT, lon * KM_PER_DEG_LAT * np.cos(np.radians(reference))])


class StationData:
    """Hourly station PM2.5 (wide frame) plus hourly city weather and CAMS."""

    def __init__(self, station_dir: Optional[Path] = None, ids=None) -> None:
        """``ids`` fixes the station columns (for older data, gaps and all), so that
        rows built from two periods refer to the same stations."""
        directory = Path(station_dir or STATION_DIR)
        stations = pd.read_csv(directory / "stations.csv")
        readings = pd.read_csv(directory / "pm25_hourly.csv.gz", index_col="timestamp", parse_dates=True)
        readings.columns = readings.columns.astype(int)
        first = readings.notna().any(axis=1).idxmax()
        readings = readings.loc[first:]
        if ids is None:
            keep = readings.columns[readings.notna().mean() >= MIN_COVERAGE]
        else:
            keep = pd.Index(ids)
            readings = readings.reindex(columns=keep)
        self.pm25 = readings[keep].astype(float)
        self.stations = stations.set_index("station_id").loc[keep]
        self.weather = self._load_weather(directory).reindex(self.pm25.index)
        self.directory = directory
        self.upwind = self._load_upwind(directory).reindex(self.pm25.index)
        self.fire = self._load_fire(directory).reindex(self.pm25.index)
        self.forecast_weather = self._load_forecast(directory)
        self.gases = self._load_gases(directory)

    def _load_upwind(self, directory: Path) -> pd.Series:
        """Mean PM2.5 at monitors north and west of the city (empty if none)."""
        path = directory / "upwind_pm25_hourly.csv.gz"
        if not path.exists():
            return pd.Series(np.nan, index=self.pm25.index)
        readings = pd.read_csv(path, index_col="timestamp", parse_dates=True)
        readings.columns = readings.columns.astype(int)
        places = pd.read_csv(directory / "upwind_stations.csv").set_index("station_id")
        chosen = places.index[((places["lat"] >= 28.9) & (places["lon"] <= 77.0)) | (places["lat"] >= 29.6)]
        chosen = [c for c in readings.columns if c in chosen]
        frame = readings[chosen].ffill(limit=MAX_STALE_HOURS)
        return frame.mean(axis=1).where(frame.count(axis=1) >= 3)

    def _load_fire(self, directory: Path) -> pd.Series:
        """Latest usable daily fire radiative power at each hour.

        The daytime overpass is around 13:30, so a day's total is used from
        17:00 that day onwards.
        """
        path = directory / "fires_daily.csv"
        if not path.exists():
            return pd.Series(np.nan, index=self.pm25.index)
        daily = pd.read_csv(path, parse_dates=["date"]).set_index("date")["frp"]
        hours = self.pm25.index
        day = (hours - pd.Timedelta(hours=17)).normalize()
        return pd.Series(daily.reindex(day).to_numpy(), index=hours)

    def _load_forecast(self, directory: Path) -> Dict[int, pd.DataFrame]:
        """{lead day: weather as forecast that many days before}, or {}."""
        path = directory / "forecast_weather.csv.gz"
        if not path.exists():
            return {}
        table = pd.read_csv(path, parse_dates=["time"]).set_index("time")
        out = {}
        for day in (1, 2, 3):
            frame = pd.DataFrame(index=table.index)
            frame["temperature"] = table[f"temperature_2m_previous_day{day}"]
            frame["humidity"] = table[f"relative_humidity_2m_previous_day{day}"]
            frame["wind_speed"] = table[f"wind_speed_10m_previous_day{day}"] / 3.6
            theta = np.radians(table[f"wind_direction_10m_previous_day{day}"])
            frame["wind_u"] = -frame["wind_speed"] * np.sin(theta)
            frame["wind_v"] = -frame["wind_speed"] * np.cos(theta)
            frame["pressure"] = table[f"surface_pressure_previous_day{day}"]
            frame["precipitation"] = table[f"precipitation_previous_day{day}"]
            out[day] = frame.reindex(self.pm25.index)
        return out

    def _load_gases(self, directory: Path) -> Dict[str, pd.DataFrame]:
        out = {}
        for name in ("pm10", "no", "no2", "so2", "co", "wind_speed", "wind_direction"):
            path = directory / f"{name}_hourly.csv.gz"
            if not path.exists():
                continue
            frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
            frame.columns = frame.columns.astype(int)
            out[name] = frame.reindex(index=self.pm25.index, columns=self.pm25.columns)
        return out

    @staticmethod
    def _load_weather(directory: Path) -> pd.DataFrame:
        frames = []
        for pattern, columns in (
            ("weather_*.csv", None),
            ("openmeteo_aq_*.csv", {"pm2_5": "cams_pm25", "pm10": "cams_pm10"}),
        ):
            files = sorted(glob.glob(str(directory / pattern)))
            if not files:
                raise FileNotFoundError(f"No {pattern} in {directory}")
            table = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
            table.index = pd.DatetimeIndex(pd.to_datetime(table["time"]))  # local (IST) hours
            if columns is None:
                table = table.drop(columns=["time"]).rename(columns=WEATHER_NAMES)
                table["wind_speed"] = table["wind_speed"] / 3.6  # Open-Meteo gives km/h
            else:
                table = table[list(columns)].rename(columns=columns)
            frames.append(table[~table.index.duplicated(keep="last")].apply(pd.to_numeric, errors="coerce"))
        weather = frames[0].join(frames[1], how="left").sort_index()
        theta = np.radians(weather["wind_direction"])
        weather["wind_u"] = -weather["wind_speed"] * np.sin(theta)
        weather["wind_v"] = -weather["wind_speed"] * np.cos(theta)
        return weather

    def latest(self, when: pd.Timestamp) -> pd.DataFrame:
        """Reading per station at ``when`` (or up to ``MAX_STALE_HOURS`` earlier)."""
        window = self.pm25.loc[when - pd.Timedelta(hours=MAX_STALE_HOURS): when]
        if window.empty:
            return pd.DataFrame(columns=["name", "lat", "lon", "pm25"])
        values = window.ffill().iloc[-1]
        out = self.stations.assign(pm25=values)
        return out[out["pm25"].notna()]


def get_station_data(city_key: str = "delhi") -> StationData:
    # one cache entry per city, whether or not the caller names it
    return _station_data(city_key)


@lru_cache(maxsize=4)
def _station_data(city_key: str) -> StationData:
    from core.cities import get_city

    return StationData(get_city(city_key).station_dir)


class LandUse:
    """Land-use densities around any point, from the OSM layers."""

    COLUMNS = ("road_km_500m", "industry_2km", "construction_1km", "schools_1km", "landfill_km")

    def __init__(self, spatial_features: Dict, sites: pd.DataFrame, schools: np.ndarray, hospitals: np.ndarray) -> None:
        def tree(lat, lon):
            return cKDTree(to_km(lat, lon)) if len(np.atleast_1d(lat)) else None

        roads = spatial_features.get("roads")
        roads = np.asarray(roads, dtype=float).reshape(-1, 2) if roads is not None and len(roads) else np.empty((0, 2))
        self.roads = tree(roads[:, 0], roads[:, 1])
        self.sites = sites
        self.by_kind = {
            kind: tree(group["lat"].to_numpy(), group["lon"].to_numpy()) for kind, group in sites.groupby("kind")
        }
        self.schools = tree(schools[:, 0], schools[:, 1]) if len(schools) else None
        self.hospitals = tree(hospitals[:, 0], hospitals[:, 1]) if len(hospitals) else None

    @staticmethod
    def _count(tree, points: np.ndarray, radius_km: float) -> np.ndarray:
        if tree is None:
            return np.zeros(len(points))
        return np.asarray(tree.query_ball_point(points, radius_km, return_length=True), dtype=float)

    def features(self, lat, lon) -> pd.DataFrame:
        points = to_km(lat, lon)
        industry = self._count(self.by_kind.get("industrial"), points, 2.0)
        industry += 3.0 * self._count(self.by_kind.get("power_plant"), points, 2.0)
        landfill = self.by_kind.get("landfill")
        return pd.DataFrame({
            "road_km_500m": self._count(self.roads, points, 0.5) * ROAD_SAMPLE_SPACING_KM,
            "industry_2km": industry,
            "construction_1km": self._count(self.by_kind.get("construction"), points, 1.0),
            "schools_1km": self._count(self.schools, points, 1.0),
            "landfill_km": landfill.query(points)[0] if landfill is not None else np.full(len(points), 50.0),
        })


def _osm_points(pattern: str, data_dir: Path) -> np.ndarray:
    """Point (or WKT-centroid) coordinates of one OSM snapshot layer."""
    files = sorted(glob.glob(str(data_dir / pattern)))
    if not files:
        return np.empty((0, 2))
    table = pd.read_csv(files[-1])
    points = []
    for lat, lon, wkt in zip(table.get("lat"), table.get("lon"), table.get("geometry_wkt")):
        if np.isfinite(lat) and np.isfinite(lon):
            points.append((lat, lon))
        else:
            coords = parse_wkt_coords(wkt)
            if coords:
                points.append(tuple(np.mean(coords, axis=0)))
    return np.asarray(points, dtype=float).reshape(-1, 2)


def load_sites(station_dir: Optional[Path] = None) -> pd.DataFrame:
    path = Path(station_dir or STATION_DIR) / "enforcement_sites.csv"
    if not path.exists():
        return pd.DataFrame(columns=["kind", "name", "lat", "lon", "osm_id"])
    return pd.read_csv(path).fillna({"name": ""})


def get_land_use(city_key: str = "delhi") -> LandUse:
    """Road, industry, school and site layers of one city."""
    return _land_use(city_key)


@lru_cache(maxsize=4)
def _land_use(city_key: str) -> LandUse:
    from core.cities import get_city

    city = get_city(city_key)
    directory = Path(city.osm_dir)

    for layer in ("roads", "schools", "hospitals"):
        # without a layer every prediction would change silently
        if not glob.glob(str(directory / f"osm_{layer}_{city.key}*.csv")):
            raise FileNotFoundError(f"No {layer} map layer for {city.name} in {directory}")
    roads = pd.read_csv(sorted(glob.glob(str(directory / f"osm_roads_{city.key}*.csv")))[-1])
    spatial = {"roads": np.asarray(road_points(roads)[0])}
    return LandUse(
        spatial,
        load_sites(city.station_dir),
        _osm_points(f"osm_schools_{city.key}*.csv", directory),
        _osm_points(f"osm_hospitals_{city.key}*.csv", directory),
    )
