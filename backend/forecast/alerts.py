"""
Next-day warnings: will the coming 24 hours average Very Poor or Severe?

A separate model from the hourly forecast.  The forecast minimises average
error, so it is cautious about extremes; a warning model is trained on the
yes/no question and its alarm level is chosen to catch most bad days.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import pandas as pd

from forecast.station_model import INFLOW, TARGET_WEATHER, FeatureBuilder

# CPCB PM2.5 limits (µg/m³) a warning is about.
LEVELS = {"poor": 90.0, "very_poor": 120.0, "severe": 250.0}
ORIGIN_FEATURES = (
    "latest", "lag1", "lag3", "lag6", "lag12", "lag24", "roll6", "roll24", "std24", "city_latest", "city_roll24",
    "deviation", "cams_now", "wind_now", "temp_now", "humidity_now", "lat", "lon", "road_km_500m", "industry_2km",
    "doy_sin", "doy_cos", "hour_sin", "hour_cos",
) + tuple(c for c in INFLOW if c not in ("target_nw", "fire_nw"))
AHEAD_HOURS = (3, 9, 15, 21)


def alert_features(builder: FeatureBuilder, origin: np.ndarray, station: np.ndarray) -> pd.DataFrame:
    """One row per (origin hour, station): now, plus forecast weather for the next day."""
    origin, station = np.asarray(origin, dtype=int), np.asarray(station, dtype=int)
    frames = [builder.rows(origin, station, np.full(len(origin), h)) for h in AHEAD_HOURS]
    out = frames[1][list(ORIGIN_FEATURES)].copy()
    for name in list(TARGET_WEATHER) + ["nw"]:
        column = "target_nw" if name == "nw" else f"target_{name}"
        values = np.column_stack([f[column].to_numpy() for f in frames])
        out[f"day_mean_{name}"] = values.mean(axis=1)
    speed = np.column_stack([f["target_wind_speed"].to_numpy() for f in frames])
    out["day_min_wind"] = speed.min(axis=1)
    out["day_fire_nw"] = out["fire_3d"] * np.clip(out["day_mean_nw"], 0.0, None)

    # the city as a whole, coarse particles and NO2 here, and two and three days ago
    gases = getattr(builder.data, "gases", None) or {}
    for gas in ("pm10", "no2"):
        if gas in gases:
            frame = gases[gas].reindex(columns=builder.ids).ffill(limit=3).to_numpy()
            out[f"{gas}_latest"] = frame[origin, station]
        else:
            out[f"{gas}_latest"] = np.nan
    hours, at = np.unique(origin, return_inverse=True)  # only the hours asked for
    latest = pd.DataFrame(builder.latest[hours])
    out["city_max"] = latest.max(axis=1).to_numpy()[at]
    out["city_floor"] = latest.quantile(0.1, axis=1).to_numpy()[at]
    out["city_change24"] = builder.city[origin] - builder.city[np.maximum(origin - 24, 0)]
    for k in (48, 72):
        out[f"lag{k}"] = np.where(origin - k >= 0, builder.observed[np.maximum(origin - k, 0), station], np.nan)
    return out


class AlertModel:
    """One classifier per level, with the probability at which it alarms.

    ``thresholds`` set an early "watch" that misses little; ``firm`` set a
    "warning" that is right at least half the time on past winters.
    """

    def __init__(self, models: Dict[str, object], thresholds: Dict[str, float],
                 firm: Dict[str, float] = None) -> None:
        self.models = models
        self.thresholds = thresholds
        self.firm = firm or {}

    def probabilities(self, X: pd.DataFrame) -> Dict[str, np.ndarray]:
        return {level: model.predict_proba(X)[:, 1] for level, model in self.models.items()}

    def warnings(self, builder: FeatureBuilder, when_row: int) -> List[Dict]:
        """Every station's chance of each level over the next 24 hours."""
        stations = np.arange(len(builder.ids))
        X = alert_features(builder, np.full(len(stations), when_row), stations)
        chance = self.probabilities(X)
        rows = []
        for i in stations:
            if not np.isfinite(X["latest"].iloc[i]):
                continue
            row = {"station_id": int(builder.ids[i])}
            for level in self.models:
                row[level] = round(float(chance[level][i]), 2)
                row[f"{level}_alert"] = bool(chance[level][i] >= self.thresholds[level])
                row[f"{level}_firm"] = level in self.firm and bool(chance[level][i] >= self.firm[level])
            rows.append(row)
        return rows
