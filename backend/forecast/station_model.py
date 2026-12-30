"""
Station-level PM2.5 forecaster, +1 h .. +72 h, and the map interpolation.

Every station and horizon is predicted directly (no feeding forecasts back
in).  A forecast issued at hour ``t`` uses the readings up to and including
``t``, the weather forecast for the target hour, monitors and crop fires
upwind, the CAMS value at ``t`` and the land use
around the station, and predicts the change from the latest reading as the mean
of two models: a linear one, which extrapolates to pollution levels higher than
it was trained on, and a LightGBM one on the *relative* change, which captures
the daily shape.  No physics prior is involved.

The same feature builder serves training (experiments/train_station.py) and
inference.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import joblib
import numpy as np
import pandas as pd

from core.config import MODELS_DIR
from core.stations import MAX_STALE_HOURS, LandUse, StationData, to_km

logger = logging.getLogger(__name__)

MAX_HORIZON = 72
LAGS = (1, 3, 6, 12, 24)
TARGET_WEATHER = ("temperature", "humidity", "wind_speed", "wind_u", "wind_v", "pressure", "precipitation")
# Smoke and dust on the way: monitors north-west of the city and crop fires.
INFLOW = ("upwind_now", "upwind_roll24", "upwind_change", "fire_1d", "fire_3d", "target_nw", "fire_nw")
STATIC = ("road_km_500m", "industry_2km", "construction_1km", "schools_1km")
ALPHAS = ("0.2", "0.1", "0.05")

FEATURES = (
    ["horizon", "latest"]
    + [f"lag{k}" for k in LAGS]
    + ["roll6", "roll24", "std24", "city_latest", "city_roll24", "deviation",
       "same_hour", "city_same_hour", "cams_now", "wind_now", "temp_now", "humidity_now"]
    + [f"target_{c}" for c in TARGET_WEATHER]
    + list(INFLOW)
    + ["hour_sin", "hour_cos", "doy_sin", "doy_cos", "dow", "lat", "lon"]
    + list(STATIC)
)


class FeatureBuilder:
    """Vectorised (origin hour, station, horizon) -> feature rows."""

    def __init__(self, data: StationData, land_use: LandUse) -> None:
        self.data = data
        self.index = data.pm25.index
        self.ids = list(data.pm25.columns)
        filled = data.pm25.ffill(limit=MAX_STALE_HOURS)
        self.observed = data.pm25.to_numpy(dtype=float)
        self.latest = filled.to_numpy(dtype=float)
        self.roll6 = filled.rolling(6, min_periods=1).mean().to_numpy()
        self.roll24 = filled.rolling(24, min_periods=6).mean().to_numpy()
        self.std24 = filled.rolling(24, min_periods=6).std().to_numpy()
        self.city = filled.mean(axis=1)
        self.city_roll24 = self.city.rolling(24, min_periods=6).mean().to_numpy()
        self.city = self.city.to_numpy()
        weather = data.weather
        self.weather = {c: weather[c].to_numpy(dtype=float) for c in weather.columns}
        hours = len(self.index)

        def series(name):
            value = getattr(data, name, None)
            return np.full(hours, np.nan) if value is None else value.to_numpy(dtype=float)

        upwind, fire = pd.Series(series("upwind")), pd.Series(series("fire"))
        self.upwind = upwind.to_numpy()
        self.upwind_roll24 = upwind.rolling(24, min_periods=6).mean().to_numpy()
        self.fire_1d = np.log1p(fire.to_numpy())
        self.fire_3d = np.log1p(fire.rolling(72, min_periods=1).mean().to_numpy())
        # weather for the target hour: the forecast made 1-3 days before it,
        # or observed weather where no forecast archive exists
        archive = getattr(data, "forecast_weather", None) or {}
        self.forecast = {
            day: {c: (archive[day][c] if day in archive else weather[c]).to_numpy(dtype=float)
                  for c in TARGET_WEATHER}
            for day in (1, 2, 3)
        }
        static = land_use.features(data.stations["lat"], data.stations["lon"])
        self.static = {c: static[c].to_numpy() for c in STATIC}
        self.lat = data.stations["lat"].to_numpy()
        self.lon = data.stations["lon"].to_numpy()

    def position(self, when: pd.Timestamp) -> int:
        """Row of the last hour at or before ``when``."""
        return int(np.clip(self.index.searchsorted(pd.Timestamp(when), side="right") - 1, 0, len(self.index) - 1))

    def rows(self, origin: np.ndarray, station: np.ndarray, horizon: np.ndarray) -> pd.DataFrame:
        origin, station, horizon = (np.asarray(a, dtype=int) for a in (origin, station, horizon))
        n_rows = len(self.index)

        def back(matrix, rows):
            return np.where(rows >= 0, matrix[np.clip(rows, 0, n_rows - 1), station], np.nan)

        target = origin + horizon
        # the most recent hour with the target's clock time that is already known
        same = target - 24 * ((horizon + 23) // 24)
        stamps = self.index[0] + pd.to_timedelta(target, unit="h")
        latest = self.latest[origin, station]
        city = self.city[origin]

        columns: Dict[str, np.ndarray] = {"horizon": horizon.astype(float), "latest": latest}
        for k in LAGS:
            columns[f"lag{k}"] = back(self.latest, origin - k)
        columns.update(
            roll6=self.roll6[origin, station], roll24=self.roll24[origin, station],
            std24=self.std24[origin, station], city_latest=city, city_roll24=self.city_roll24[origin],
            deviation=latest - city, same_hour=back(self.latest, same),
            city_same_hour=np.where(same >= 0, self.city[np.clip(same, 0, n_rows - 1)], np.nan),
            cams_now=self.weather["cams_pm25"][origin], wind_now=self.weather["wind_speed"][origin],
            temp_now=self.weather["temperature"][origin], humidity_now=self.weather["humidity"][origin],
        )
        # beyond the weather feed, hold the last available hour of the same clock time
        beyond = np.maximum(0, (target - (n_rows - 1) + 23) // 24)
        met_row = np.clip(target - 24 * beyond, 0, n_rows - 1)
        lead = np.clip((horizon + 23) // 24, 1, 3)
        for c in TARGET_WEATHER:
            columns[f"target_{c}"] = np.select(
                [lead == 1, lead == 2], [self.forecast[1][c][met_row], self.forecast[2][c][met_row]],
                self.forecast[3][c][met_row])
        u, v = columns["target_wind_u"], columns["target_wind_v"]
        # wind blowing from the north-west has positive u and negative v
        columns["target_nw"] = (u - v) / np.sqrt(2.0)
        columns["upwind_now"] = self.upwind[origin]
        columns["upwind_roll24"] = self.upwind_roll24[origin]
        columns["upwind_change"] = self.upwind[origin] - np.where(origin >= 24, self.upwind[np.maximum(origin - 24, 0)], np.nan)
        columns["fire_1d"] = self.fire_1d[origin]
        columns["fire_3d"] = self.fire_3d[origin]
        columns["fire_nw"] = self.fire_3d[origin] * np.clip(columns["target_nw"], 0.0, None)
        hour, doy = stamps.hour.to_numpy(), stamps.dayofyear.to_numpy()
        columns.update(
            hour_sin=np.sin(2 * np.pi * hour / 24), hour_cos=np.cos(2 * np.pi * hour / 24),
            doy_sin=np.sin(2 * np.pi * doy / 365.25), doy_cos=np.cos(2 * np.pi * doy / 365.25),
            dow=stamps.dayofweek.to_numpy().astype(float),
            lat=self.lat[station], lon=self.lon[station],
        )
        for c in STATIC:
            columns[c] = self.static[c][station]
        return pd.DataFrame(columns)[list(FEATURES)]


# -------------------------------------------------------------------------- model
# Keeps the relative change defined when the latest reading is near zero.
RELATIVE_OFFSET = 30.0


class ChangeModel:
    """PM2.5 change from the latest reading (µg/m³).

    ``parts`` chooses the ingredients; with both, their mean.  ``shrink[h]``
    scales the change at horizon ``h`` towards "stays as it is now".
    """

    def __init__(self, ridge: Optional[Dict] = None, booster=None) -> None:
        self.ridge = ridge
        self.booster = booster
        self.shrink = np.ones(MAX_HORIZON + 1)

    def raw(self, X: pd.DataFrame) -> np.ndarray:
        parts = []
        if self.ridge is not None:
            A = X[list(FEATURES)].to_numpy(float)
            A = np.where(np.isfinite(A), A, self.ridge["median"])
            A = (A - self.ridge["mean"]) / self.ridge["std"]
            parts.append(self.ridge["coef"][0] + A @ self.ridge["coef"][1:])
        if self.booster is not None:
            latest = X["latest"].to_numpy(float)
            latest = np.where(np.isfinite(latest), latest, X["city_latest"].to_numpy(float))
            parts.append(self.booster.predict(X[list(FEATURES)]) * (latest + RELATIVE_OFFSET))
        return np.mean(parts, axis=0)

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        hours = np.clip(X["horizon"].to_numpy().astype(int), 0, MAX_HORIZON)
        return self.raw(X) * self.shrink[hours]


# ------------------------------------------------------------------ interpolation
def idw_weights(station_xy: np.ndarray, target_xy: np.ndarray, power: float) -> np.ndarray:
    """(targets, stations) inverse-distance weights before normalisation."""
    d = np.linalg.norm(target_xy[:, None, :] - station_xy[None, :, :], axis=2)
    return 1.0 / np.maximum(d, 0.3) ** power


def interpolate(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
    """Weighted mean over the stations that have a value (NaNs ignored).

    ``values`` is (stations,) or (stations, k).
    """
    values = np.asarray(values, dtype=float)
    ok = np.isfinite(values)
    total = weights @ ok.astype(float)
    return (weights @ np.where(ok, values, 0.0)) / np.where(total > 0, total, np.nan)


# ---------------------------------------------------------------------- inference
@dataclass
class Forecast:
    """Station forecasts issued at ``origin``: rows are horizons 0..H."""

    origin: pd.Timestamp
    hours: np.ndarray
    pm25: np.ndarray  # (horizons, stations); row 0 is the latest reading
    station_ids: Sequence[int]
    model: str


class StationForecaster:
    def __init__(self, data: StationData, land_use: LandUse, model_path: Optional[str] = None,
                 meta_path: Optional[str] = None) -> None:
        self.builder = FeatureBuilder(data, land_use)
        self.data = data
        model_path = Path(model_path or MODELS_DIR / "lgbm_station.joblib")
        meta_path = Path(meta_path or MODELS_DIR / "station_metadata.json")
        self.model, self.meta = None, {}
        if model_path.exists() and meta_path.exists():
            self.model = joblib.load(model_path)
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        else:
            logger.error("Station model missing at %s: forecasts fall back to persistence.", model_path)
        self.power = float(self.meta.get("interpolation_power", 2.0))
        conformal = self.meta.get("conformal", {})
        self.kappa = float(conformal.get("kappa", 10.0))
        self.station_q = {a: np.asarray(v) for a, v in conformal.get("station", {}).items()}
        self.map_q = {a: np.asarray(v) for a, v in conformal.get("unmonitored", {}).items()}
        self.station_xy = to_km(data.stations["lat"], data.stations["lon"])

    @property
    def name(self) -> str:
        return "station LightGBM" if self.model is not None else "persistence (model missing)"

    def forecast(self, when: pd.Timestamp, hours: int = MAX_HORIZON) -> Forecast:
        t = self.builder.position(when)
        latest = self.builder.latest[t].copy()
        city = np.nanmean(latest) if np.isfinite(latest).any() else np.nan
        stations = len(self.builder.ids)
        out = np.tile(np.where(np.isfinite(latest), latest, city), (hours + 1, 1))
        if self.model is not None and hours > 0:
            h = np.repeat(np.arange(1, hours + 1), stations)
            s = np.tile(np.arange(stations), hours)
            X = self.builder.rows(np.full(len(h), t), s, h)
            # a station with no recent reading is anchored on the city mean
            anchor = np.where(np.isfinite(X["latest"]), X["latest"], city)
            out[1:] = np.maximum(0.0, anchor + self.model.predict(X)).reshape(hours, stations)
        return Forecast(self.builder.index[t], np.arange(hours + 1), out, self.builder.ids, self.name)

    def at_points(self, forecast: Forecast, lat, lon) -> np.ndarray:
        """(horizons, points) interpolated PM2.5 at arbitrary locations."""
        weights = idw_weights(self.station_xy, to_km(lat, lon), self.power)
        return interpolate(weights, forecast.pm25.T).T

    def interval(self, pm25: np.ndarray, hours: np.ndarray, alpha: str = "0.1", monitored: bool = False):
        """Conformal band at an unmonitored location (default) or a station."""
        table = (self.station_q if monitored else self.map_q).get(alpha)
        hours = np.asarray(hours, dtype=int)
        if table is None or not len(table):
            q = np.full(hours.shape, 0.5)
        else:
            q = table[np.clip(hours, 0, len(table) - 1)]
        half = q * (np.asarray(pm25, dtype=float) + self.kappa)
        return np.maximum(0.0, pm25 - half), pm25 + half
