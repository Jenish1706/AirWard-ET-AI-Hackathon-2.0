"""
Everything behind the single officer screen, for one city:
what is coming, why, where to send someone, and what happened.
"""

from __future__ import annotations

import json
import threading
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd

from core.aqi import aqi_category
from core.cities import City, get_city
from core.config import REGISTRY_DIR
from core.geo import Wards, grid_cells
from core.stations import get_land_use, get_station_data, load_sites, to_km
from forecast.source_signals import (
    ACTIONS, LABELS, TRACERS, SourceModel, direction_profile, sector_name, summarize, tracer_frames,
)
from forecast.station_model import Forecast, StationForecaster

# Which fingerprint each kind of mapped site would leave.
SITE_SOURCE = {
    "construction": "dust", "quarry": "dust", "industrial": "industry", "power_plant": "industry",
    "brickworks": "industry", "bus_depot": "traffic", "landfill": "burning",
}
# A site is only listed if a monitor this close shows its fingerprint.
EVIDENCE_RADIUS_KM = 4.0
# The replay is offered up to the last hour with at least this many monitors reporting.
MIN_REPORTING = 5


def rounded(value) -> Optional[float]:
    """One decimal, or None where there is no number (an hour nothing reported)."""
    return round(float(value), 1) if np.isfinite(value) else None


def display_names(names: pd.Series) -> Dict:
    """{station_id: place}, from "Place - AGENCY-code".

    Two monitors at one place keep their agency, so they can be told apart.
    """
    places = {sid: str(name).rsplit(" - ", 1)[0].replace(" - ", "-") for sid, name in names.items()}
    counts = Counter(places.values())
    for sid, name in names.items():
        if counts[places[sid]] > 1 and " - " in str(name):
            places[sid] += f" ({str(name).rsplit(' - ', 1)[1].split('-')[0]})"
    return places


def with_register(sites: pd.DataFrame, path) -> pd.DataFrame:
    """Add an official list of sources (``name,kind,lat,lon[,permit_id]``) if present.

    ``kind`` must be one of ``SITE_SOURCE``; other rows are ignored later.
    """
    if not path.exists():
        return sites
    register = pd.read_csv(path).dropna(subset=["name", "kind", "lat", "lon"])
    ids = register["permit_id"] if "permit_id" in register else pd.Series(register.index, index=register.index)
    register = register.assign(osm_id=[f"register/{i}" for i in ids])
    return pd.concat([register[["kind", "name", "lat", "lon", "osm_id"]], sites], ignore_index=True)


class OfficerService:
    def __init__(self, city: City) -> None:
        self.city = city
        self.data = get_station_data(city.key)
        self.land_use = get_land_use(city.key)
        self.forecaster = StationForecaster(self.data, self.land_use, city.station_model, city.station_meta)
        self.wards = Wards(city.wards_path, city.ward_name_property, city.ward_number_property, city.bbox)

        alert_path = city.models_dir / "alert_model.joblib"
        self.alerts = joblib.load(alert_path) if alert_path.exists() else None
        meta_path = city.models_dir / "alert_metadata.json"
        self.alert_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
        self.sources = None
        self.source_meta: Dict = {}
        if city.source_model.exists():
            self.source_meta = json.loads(city.source_model.read_text(encoding="utf-8"))
            self.sources = SourceModel.from_dict(self.source_meta)

        self.tracers = tracer_frames(self.data.pm25, self.data.gases)
        stations = self.data.stations
        self.names = display_names(stations["name"])
        # centres of the map cells inside the city, worked out once
        cells = grid_cells(city.bbox)
        lat, lon = np.array([c["lat"] for c in cells]), np.array([c["lon"] for c in cells])
        inside = self.wards.index_of(lat, lon) >= 0
        self.cell_lat, self.cell_lon = lat[inside], lon[inside]
        ward = self.wards.index_of(stations["lat"].to_numpy(), stations["lon"].to_numpy())
        self.station_ward = {sid: (self.wards.names[w] if w >= 0 else "Outside city wards")
                             for sid, w in zip(stations.index, ward)}
        self.station_in_city = {sid: w >= 0 for sid, w in zip(stations.index, ward)}
        self.station_xy = to_km(stations["lat"], stations["lon"])

        sites = with_register(load_sites(city.station_dir), REGISTRY_DIR / f"{city.key}.csv")
        # electric bus depots and metro rail depots are not combustion sources
        clean = sites["name"].str.contains(r"electric|metro.*depot", case=False, na=False)
        sites = sites[sites["kind"].isin(SITE_SOURCE) & ~clean].reset_index(drop=True)
        sites["ward"] = self.wards.index_of(sites["lat"].to_numpy(), sites["lon"].to_numpy())
        self.sites = sites[sites["ward"] >= 0].reset_index(drop=True)
        self.site_xy = to_km(self.sites["lat"], self.sites["lon"]) if len(self.sites) else np.empty((0, 2))
        self.receptors = self._receptors()
        fires_path = city.station_dir / "fire_points.csv"
        self.fire_points = (pd.read_csv(fires_path, parse_dates=["date"]) if fires_path.exists()
                            else pd.DataFrame(columns=["date", "lat", "lon", "frp"]))
        reporting = self.data.pm25.notna().sum(axis=1)
        usable = reporting[reporting >= min(MIN_REPORTING, len(self.data.pm25.columns))].index
        self.last_usable = usable[-1] if len(usable) else self.data.pm25.index[-1]
        self.directions = lru_cache(maxsize=256)(self._direction)
        self.forecast = lru_cache(maxsize=32)(self.forecaster.forecast)
        # an hour's screen never changes, and a case update asks for it again
        self.screen = lru_cache(maxsize=64)(self._screen)

    # ------------------------------------------------------------------ basics
    def clamp(self, timestamp) -> pd.Timestamp:
        when = pd.Timestamp(timestamp)
        if when.tzinfo is not None:  # the data is stamped in Indian time
            when = when.tz_convert("Asia/Kolkata").tz_localize(None)
        index = self.data.pm25.index
        return min(max(when.floor("h"), index[0] + pd.Timedelta(hours=24)), index[-1])

    def _receptors(self) -> List[int]:
        """Schools and hospitals within 500 m of each site."""
        out = np.zeros(len(self.sites), dtype=int)
        for tree in (self.land_use.schools, self.land_use.hospitals):
            if tree is not None and len(self.sites):
                out += np.asarray(tree.query_ball_point(self.site_xy, 0.5, return_length=True), dtype=int)
        return out.tolist()

    def wind(self, when: pd.Timestamp) -> Dict:
        row = self.data.weather.loc[when]
        speed, direction = float(row["wind_speed"]), float(row["wind_direction"])
        return {"speed_ms": round(speed, 1), "from_degrees": round(direction), "from": sector_name(direction),
                "calm": speed < 0.5}

    def _direction(self, station_id: int, tracer: str, until: pd.Timestamp) -> Optional[Dict]:
        level = self.tracers[tracer].get(station_id)
        gases = self.data.gases
        if level is None or "wind_direction" not in gases or "wind_speed" not in gases:
            return None
        direction, speed = gases["wind_direction"].get(station_id), gases["wind_speed"].get(station_id)
        if direction is None or speed is None:
            return None
        # only readings up to the replay time
        return direction_profile(level.loc[:until], direction.loc[:until], speed.loc[:until])

    # ----------------------------------------------------------------- sources
    def station_parts(self, when: pd.Timestamp) -> Optional[Dict[str, np.ndarray]]:
        """(draws, stations) µg/m³ by source at one hour."""
        if self.sources is None:
            return None
        ids = self.data.pm25.columns
        pm25 = self.data.pm25.loc[when].to_numpy(dtype=float)
        levels = {k: self.tracers[k].loc[when, ids].to_numpy(dtype=float) for k in TRACERS}
        return self.sources.contributions(pm25, levels)

    def city_sources(self, parts) -> List[Dict]:
        if parts is None:
            return []
        inside = np.array([self.station_in_city[s] for s in self.data.pm25.columns], dtype=float)
        return self._flag_unsupported(summarize(parts, inside))

    def station_sources(self, parts, position: int) -> List[Dict]:
        weights = np.zeros(len(self.data.pm25.columns))
        weights[position] = 1.0
        return self._flag_unsupported(summarize(parts, weights))

    def _flag_unsupported(self, rows: List[Dict]) -> List[Dict]:
        """Say so where a source failed its independent check against the inventory."""
        for row in rows:
            if row["key"] in TRACERS and row["flag"] is None and not self.sign_confirmed(row["key"]):
                row["flag"] = "Unconfirmed"
        return rows

    # ------------------------------------------------------------- inspections
    def sign_confirmed(self, tracer: str) -> bool:
        """Whether a fingerprint may put a site at the top of the list.

        The SO₂ (coal and heavy fuel) sign does not follow the emission inventory
        where that was checked, so it counts only in a city where it has passed.
        """
        if tracer != "industry":
            return True
        r = self.source_meta.get("checks", {}).get("industry_rank_correlation_with_inventory")
        return r is not None and r >= 0.4

    def inspections(self, when: pd.Timestamp, parts, forecast: Forecast, limit: int = 12) -> List[Dict]:
        """Sites next to a monitor that is showing their fingerprint now.

        score = that source's µg/m³ at the monitor x nearness x (monitor
        downwind of the site) x schools and hospitals next to the site
        """
        if parts is None or not len(self.sites):
            return []
        wind = self.wind(when)
        blowing = np.radians(wind["from_degrees"] + 180.0)
        downwind = np.array([np.cos(blowing), np.sin(blowing)])  # (north, east)
        ids = list(self.data.pm25.columns)
        ahead = self.forecaster.at_points(forecast, self.sites["lat"].to_numpy(), self.sites["lon"].to_numpy())
        ahead = ahead[1:25].mean(axis=0)

        rows = []
        for i, site in enumerate(self.sites.itertuples()):
            tracer = SITE_SOURCE[site.kind]
            offset = self.station_xy - self.site_xy[i]
            distance = np.linalg.norm(offset, axis=1)
            near = np.flatnonzero(distance <= EVIDENCE_RADIUS_KM)
            best = None
            for s in near:
                value = parts[tracer][0, s]
                if not np.isfinite(value) or value <= 1.0:
                    continue
                if wind["calm"] or distance[s] < 0.3:
                    align = 0.5
                else:
                    align = max(0.0, float(offset[s] @ downwind) / distance[s])  # 1 = straight downwind
                score = value * np.exp(-distance[s] / 2.0) * (0.3 + 0.7 * align)
                if best is None or score > best[0]:
                    best = (score, int(s), float(value), float(align))
            if best is None:
                continue
            score, s, value, align = best
            column = parts[tracer][:, s]
            sid = ids[s]
            rows.append({
                "site_key": str(site.osm_id), "kind": site.kind,
                "name": site.name or f"Unnamed {site.kind.replace('_', ' ')}",
                "lat": float(site.lat), "lon": float(site.lon), "ward": self.wards.names[site.ward],
                "source": LABELS[tracer], "action": ACTIONS[tracer],
                "unconfirmed_sign": not self.sign_confirmed(tracer),
                "score": float(score) * (1.0 + min(self.receptors[i], 10) / 10.0),
                "evidence": {
                    "monitor": self.names[sid],
                    "monitor_distance_km": round(float(distance[s]), 1),
                    "source_ugm3": round(value, 1),
                    "source_range": [round(min(float(np.quantile(column, 0.05)), value), 1),
                                     round(max(float(np.quantile(column, 0.95)), value), 1)],
                    "monitor_is_downwind": bool(align > 0.7) and not wind["calm"],
                    "schools_hospitals_within_500m": int(self.receptors[i]),
                    "forecast_pm25_next_24h": rounded(ahead[i]),
                },
            })
        # leads resting on a sign nothing independent has confirmed go after the rest
        rows.sort(key=lambda r: (r["unconfirmed_sign"], -r["score"]))

        # one entry per place, and at most four per monitor, so the list is not one street
        kept: List[Dict] = []
        per_monitor: Dict[str, int] = {}
        for row in rows:
            xy = to_km(row["lat"], row["lon"])[0]
            if any(np.linalg.norm(xy - to_km(k["lat"], k["lon"])[0]) < 0.6 for k in kept):
                continue
            monitor = row["evidence"]["monitor"]
            if per_monitor.get(monitor, 0) >= 4:
                continue
            per_monitor[monitor] = per_monitor.get(monitor, 0) + 1
            row["rank"] = len(kept) + 1
            row["score"] = round(row["score"], 1)
            kept.append(row)
            if len(kept) >= limit:
                break
        return kept

    # ------------------------------------------------------------------- fires
    def fires(self, when: pd.Timestamp, forecast: Forecast, limit: int = 4) -> List[Dict]:
        """Fires a satellite saw inside the city on the last two usable days.

        A day's afternoon overpass counts from 17:00, so nothing from the
        future is shown.  Detections within 500 m are one entry.
        """
        if self.fire_points.empty:
            return []
        latest = (when - pd.Timedelta(hours=17)).normalize()
        recent = self.fire_points[self.fire_points["date"].between(latest - pd.Timedelta(days=1), latest)]
        if recent.empty:
            return []
        ward = self.wards.index_of(recent["lat"].to_numpy(), recent["lon"].to_numpy())
        recent = recent.assign(ward=ward)
        recent = recent[recent["ward"] >= 0].sort_values(["date", "frp"], ascending=False)
        rows: List[Dict] = []
        for point in recent.itertuples():
            xy = to_km(point.lat, point.lon)[0]
            same = next((r for r in rows if np.linalg.norm(xy - to_km(r["lat"], r["lon"])[0]) < 0.5), None)
            if same:
                same["evidence"]["detections"] += 1
                continue
            if len(rows) >= limit:
                continue
            ahead = self.forecaster.at_points(forecast, [point.lat], [point.lon])[1:25, 0].mean()
            near = 0
            for tree in (self.land_use.schools, self.land_use.hospitals):
                if tree is not None:
                    near += len(tree.query_ball_point(xy, 0.5))
            rows.append({
                "site_key": f"fire/{point.date.date()}/{point.lat:.4f},{point.lon:.4f}", "kind": "fire",
                "name": "Fire seen by satellite", "lat": float(point.lat), "lon": float(point.lon),
                "ward": self.wards.names[point.ward], "source": LABELS["burning"],
                "action": ACTIONS["burning"], "score": float(point.frp),
                "evidence": {
                    "satellite_date": point.date.date().isoformat(), "fire_power_mw": round(float(point.frp), 1),
                    "detections": 1, "schools_hospitals_within_500m": int(near),
                    "forecast_pm25_next_24h": rounded(ahead),
                },
            })
        return rows

    def inspection_list(self, when: pd.Timestamp, parts, forecast: Forecast) -> List[Dict]:
        """Fires first (seen directly), then sites beside a monitor showing their sign."""
        rows = self.fires(when, forecast) + self.inspections(when, parts, forecast)
        for rank, row in enumerate(rows, 1):
            row["rank"] = rank
        return rows

    # ----------------------------------------------------------------- warnings
    def warnings(self, when: pd.Timestamp, forecast: Forecast) -> List[Dict]:
        """Stations expected to have a very poor or severe next 24 hours."""
        chances = {}
        if self.alerts is not None:
            row = self.forecaster.builder.position(when)
            chances = {w["station_id"]: w for w in self.alerts.warnings(self.forecaster.builder, row)}
        ahead = forecast.pm25[1:25].mean(axis=0)
        out = []
        for i, sid in enumerate(forecast.station_ids):
            # with no readings at all there is no forecast, so nothing to warn on
            if not self.station_in_city[sid] or int(sid) not in chances or not np.isfinite(ahead[i]):
                continue
            chance = chances[int(sid)]
            level = next((name for name in ("severe", "very_poor", "poor") if chance.get(f"{name}_alert")), None)
            if level is None:
                continue
            out.append({
                "station_id": int(sid), "station": self.names[sid],
                "ward": self.station_ward[sid], "lat": float(self.data.stations.loc[sid, "lat"]),
                "lon": float(self.data.stations.loc[sid, "lon"]), "level": level,
                "firm": bool(chance.get(f"{level}_firm")),
                "chance_poor": chance.get("poor"), "chance_very_poor": chance.get("very_poor"),
                "chance_severe": chance.get("severe"),
                "forecast_next_24h": round(float(ahead[i]), 1),
            })
        out.sort(key=lambda w: (w["level"] != "severe", not w["firm"], -(w["chance_severe"] or 0),
                                -(w["chance_very_poor"] or 0)))
        return out

    # ------------------------------------------------------------------ screen
    def _screen(self, when: pd.Timestamp) -> Dict:
        """Everything on the screen except cases.  Callers must not change it."""
        forecast = self.forecast(when)
        parts = self.station_parts(when)
        ids = list(self.data.pm25.columns)
        reading = self.data.pm25.loc[when].to_numpy(dtype=float)
        ahead = forecast.pm25[1:25].mean(axis=0)
        inside = np.array([self.station_in_city[s] for s in ids])
        current = reading[inside & np.isfinite(reading)]

        stations = []
        for i, sid in enumerate(ids):
            if not inside[i] or not np.isfinite(reading[i]):
                continue
            row = self.data.stations.loc[sid]
            top = None
            if parts is not None:
                local = [r for r in self.station_sources(parts, i) if r["key"] in TRACERS and r["ugm3"] > 1]
                if local:
                    best = local[0]
                    top = {**best, "direction": self.directions(sid, best["key"], when)}
            stations.append({
                "station_id": int(sid), "name": self.names[sid], "lat": float(row["lat"]),
                "lon": float(row["lon"]), "pm25": round(float(reading[i]), 1),
                "next_24h": rounded(ahead[i]), "category": aqi_category(reading[i]), "top_source": top,
            })

        median = float(np.median(current)) if len(current) else None
        upwind = self.data.upwind.loc[when]
        fire = self.data.fire.loc[when]
        return {
            "city": self.city.key, "city_name": self.city.name, "issued_at": when.isoformat(),
            "data_range": [self.data.pm25.index[0].isoformat(), self.last_usable.isoformat()],
            "now": {"median_pm25": None if median is None else round(median, 1),
                    "category": None if median is None else aqi_category(median),
                    "stations_reporting": len(stations)},
            "wind": self.wind(when),
            "inflow": {"upwind_pm25": None if not np.isfinite(upwind) else round(float(upwind), 1),
                       "fire_power_mw": None if not np.isfinite(fire) else round(float(fire))},
            "warnings": self.warnings(when, forecast),
            "warning_skill": self.alert_meta.get("levels", {}),
            "warning_period": [self.alert_meta.get("scored_from"), self.alert_meta.get("scored_to")],
            "source_explained_pct": self.source_meta.get("checks", {}).get("held_out_variation_explained_pct"),
            "warning_levels": list(self.alerts.models) if self.alerts is not None else [],
            "local_map_detail": self.forecaster.power > 0,
            # False where the SO₂ pattern was never compared with the inventory
            "industry_sign_checked": self.source_meta.get("checks", {}).get(
                "industry_rank_correlation_with_inventory") is not None,
            "sources": self.city_sources(parts),
            "inspections": self.inspection_list(when, parts, forecast),
            "stations": stations,
        }

    def station_forecast(self, when: pd.Timestamp, station_id: int) -> Dict:
        """One monitor: the last two days, the forecast with its 90 % band, and,
        because this is a replay, what the monitor went on to read."""
        position = list(self.data.pm25.columns).index(station_id)  # ValueError if unknown
        forecast = self.forecast(when)
        values = forecast.pm25[:, position]
        low, high = self.forecaster.interval(values, forecast.hours, "0.1", monitored=True)
        readings = self.data.pm25[station_id]

        def series(start, periods):
            hours = pd.date_range(start, periods=periods, freq="h")
            return [rounded(v) for v in readings.reindex(hours)]

        return {
            "station_id": int(station_id), "station": self.names[station_id],
            "issued_at": when.isoformat(),
            "past": series(when - pd.Timedelta(hours=48), 49),
            "forecast": [rounded(v) for v in values],
            "low": [rounded(v) for v in low], "high": [rounded(v) for v in high],
            "measured_later": series(when, len(values)),
        }

    def grid(self, when: pd.Timestamp, hours: int) -> List[Dict]:
        """About 1 km cells: interpolated reading now, or forecast ``hours`` ahead."""
        forecast = self.forecast(when)
        h = int(np.clip(hours, 0, len(forecast.pm25) - 1))
        one = Forecast(forecast.origin, forecast.hours[h:h + 1], forecast.pm25[h:h + 1],
                       forecast.station_ids, forecast.model)
        values = self.forecaster.at_points(one, self.cell_lat, self.cell_lon)[0]
        return [{"lat": float(a), "lon": float(o), "pm25": round(float(v), 1)}
                for a, o, v in zip(self.cell_lat, self.cell_lon, values) if np.isfinite(v)]


_LOADING = threading.Lock()
_SERVICES: Dict[str, OfficerService] = {}


def get_officer(city_key: str) -> OfficerService:
    # one load at a time: the screen asks for several things at once, and loading
    # the same city in parallel multiplies the memory used.  A city already
    # loaded is returned without waiting for another one to load.
    service = _SERVICES.get(city_key)
    if service is None:
        with _LOADING:
            service = _SERVICES.get(city_key)
            if service is None:
                service = _SERVICES[city_key] = OfficerService(get_city(city_key))
    return service
