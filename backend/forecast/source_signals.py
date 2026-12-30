"""
Source attribution from what the monitors measure right now.

Each local source leaves a different fingerprint in the gases and coarse
particles a station records:

    dust       coarse particles (PM10 - PM2.5): roads, soil, construction
    traffic    NO + NO2: fresh exhaust
    industry   SO2: coal and heavy fuel
    burning    CO beyond what NOx explains: waste and biomass fires

For every station and hour, each reading is compared with the city's cleanest
sites at that hour (the 10th percentile), which removes pollution everyone
shares, including what blows in from outside.  A model that may only rise as a
tracer rises (monotone gradient-boosted trees) links the local excess of PM2.5
to the local excess of the four tracers; a source's share is what the prediction
loses when its tracer is set to zero.  Refitting on resampled days gives a
range for each share.  A straight-line model was tried first and explained
almost none of the variation.

This is a tracer method, not chemical speciation: it shows which fingerprint is
elevated, not a measured mass from each source.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import lightgbm as lgb

TRACERS = ("dust", "traffic", "industry", "burning")
LABELS = {"dust": "Dust", "traffic": "Traffic", "industry": "Coal and heavy fuel (SO2)", "burning": "Burning",
          "other": "Local, cause not identified", "regional": "City-wide background"}
ACTIONS = {
    "dust": "Check road dust, uncovered soil and construction sites",
    "traffic": "Check congestion, idling diesel vehicles and truck movement",
    "industry": "Check fuel use and stacks at industrial units",
    "burning": "Look for open burning of waste or biomass",
}
BACKGROUND_QUANTILE = 0.10
# The model and the constants it needs are fitted on readings before this time,
# so a replayed hour in the holdout months uses nothing from after it.
FIT_UNTIL = pd.Timestamp("2026-07-23")
TREES = dict(objective="regression", learning_rate=0.08, num_leaves=15, min_data_in_leaf=300,
             monotone_constraints=[1, 1, 1, 1], verbosity=-1, seed=0, num_threads=4)
ROUNDS = 150
SAMPLE = 60_000
MIN_STATIONS = 8
SECTOR_NAMES = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


def sector_name(degrees: float) -> str:
    return SECTOR_NAMES[int(((degrees + 22.5) % 360) // 45)]


def _earlier(frame: pd.DataFrame) -> pd.DataFrame:
    """The part used to fit constants (all of it for data that starts later)."""
    before = frame[frame.index < FIT_UNTIL]
    return before if len(before) else frame


def _usable(frame: pd.DataFrame) -> pd.DataFrame:
    """Drop station series reported in a different unit from the rest."""
    medians = _earlier(frame).median()
    typical = medians[medians > 0].median()
    bad = medians.index[(medians > typical * 20) | (medians < typical / 20)]
    return frame.drop(columns=bad)


def _aligned(frame: Optional[pd.DataFrame], like: pd.DataFrame) -> pd.DataFrame:
    if frame is None:
        return pd.DataFrame(np.nan, index=like.index, columns=like.columns)
    return frame.reindex(index=like.index, columns=like.columns)


def tracer_frames(pm25: pd.DataFrame, gases: Dict[str, pd.DataFrame]) -> Dict[str, pd.DataFrame]:
    """(hours x stations) tracer levels aligned with ``pm25``."""
    gas = {k: _aligned(_usable(v), pm25) for k, v in gases.items() if k in ("pm10", "no", "no2", "so2", "co")}
    missing = _aligned(None, pm25)
    pm10, no, no2 = gas.get("pm10", missing), gas.get("no", missing), gas.get("no2", missing)
    so2, co = gas.get("so2", missing), gas.get("co", missing)
    nox = no.fillna(0.0) + no2
    # CO from traffic moves with NOx; what is left over points at burning
    old_co, old_nox = _earlier(co), _earlier(nox)
    ok = (old_co.notna() & old_nox.notna()).to_numpy()
    x, y = old_nox.to_numpy()[ok], old_co.to_numpy()[ok]
    slope = float(np.median(y[x > 1] / x[x > 1])) if (x > 1).any() else 0.0
    return {
        "dust": (pm10 - pm25).clip(lower=0.0),
        "traffic": nox,
        "industry": so2,
        "burning": (co - slope * nox).clip(lower=0.0),
    }


def excess(frame: pd.DataFrame) -> pd.DataFrame:
    """Reading minus the city's 10th percentile at the same hour (>= 0)."""
    background = frame.quantile(BACKGROUND_QUANTILE, axis=1)
    background[frame.notna().sum(axis=1) < MIN_STATIONS] = np.nan
    return frame.sub(background, axis=0).clip(lower=0.0)


class SourceModel:
    """An ensemble linking local tracer excess to local PM2.5 excess."""

    def __init__(self, boosters: List) -> None:
        self.boosters = boosters  # first fitted on all days, the rest on resampled days

    @classmethod
    def fit(cls, pm25: pd.DataFrame, gases: Dict[str, pd.DataFrame], draws: int = 20, seed: int = 0) -> "SourceModel":
        tracers = tracer_frames(pm25, gases)
        y = excess(pm25).stack(future_stack=True)
        X = pd.DataFrame({k: excess(tracers[k]).stack(future_stack=True) for k in TRACERS})
        keep = y.notna() & X.notna().all(axis=1)
        y, X = y[keep], X[keep]
        A, b = X.to_numpy(), y.to_numpy()
        codes, unique = pd.factorize(y.index.get_level_values(0).normalize())
        rows_of_day = [np.flatnonzero(codes == i) for i in range(len(unique))]
        rng = np.random.default_rng(seed)
        boosters = []
        for draw in range(draws + 1):
            if draw == 0:
                pick = np.arange(len(b))
            else:  # resample whole days, so correlated hours stay together
                pick = np.concatenate([rows_of_day[i] for i in rng.integers(0, len(unique), len(unique))])
            if len(pick) > SAMPLE:
                pick = rng.choice(pick, SAMPLE, replace=False)
            boosters.append(lgb.train(TREES, lgb.Dataset(A[pick], b[pick]), num_boost_round=ROUNDS))
        return cls(boosters)

    def to_dict(self) -> Dict:
        return {"tracers": list(TRACERS), "boosters": [m.model_to_string() for m in self.boosters]}

    @classmethod
    def from_dict(cls, payload: Dict) -> "SourceModel":
        return cls([lgb.Booster(model_str=text) for text in payload["boosters"]])

    def split(self, local: np.ndarray, tracers: np.ndarray, booster) -> np.ndarray:
        """(rows, 4) µg/m³ per tracer for one ensemble member.

        ``tracers`` is (rows, 4) excess values, NaN where not measured.  A
        source never gets more than the local excess actually observed.
        """
        x = np.where(np.isfinite(tracers), tracers, 0.0)
        cases = [x, np.zeros_like(x)]
        for k in range(len(TRACERS)):
            without = x.copy()
            without[:, k] = 0.0
            cases.append(without)
        out = booster.predict(np.vstack(cases), num_threads=1).reshape(len(cases), len(x))
        full, nothing = out[0], out[1]
        lost = np.clip((full - out[2:]).T, 0.0, None)  # what disappears without each tracer
        explained = np.clip(np.minimum(full - nothing, np.nan_to_num(local)), 0.0, None)
        total = lost.sum(axis=1)
        return lost * np.where(total > 0, explained / np.where(total > 0, total, 1.0), 0.0)[:, None]

    def contributions(self, pm25: np.ndarray, levels: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Split each station's PM2.5 at one hour.

        ``pm25`` is (stations,), ``levels`` the tracer values at that hour.
        Returns (draws, stations) µg/m³ per part; parts sum to the reading.
        """
        def above(values):
            finite = values[np.isfinite(values)]
            floor = np.quantile(finite, BACKGROUND_QUANTILE) if len(finite) >= MIN_STATIONS else np.nan
            return np.clip(values - floor, 0.0, None)

        pm25 = np.asarray(pm25, dtype=float)
        local = above(pm25)
        tracers = np.column_stack([above(np.asarray(levels[k], dtype=float)) for k in TRACERS])
        measured = np.isfinite(tracers)
        parts = np.stack([self.split(local, tracers, m) for m in self.boosters])  # (draws, stations, 4)
        regional = np.where(np.isfinite(pm25), pm25 - local, np.nan)
        out = {k: np.where(measured[:, i], parts[:, :, i], np.nan) for i, k in enumerate(TRACERS)}
        out["other"] = np.clip(local - parts.sum(axis=2), 0.0, None)
        out["regional"] = np.broadcast_to(regional, out["other"].shape)
        return out


def summarize(parts: Dict[str, np.ndarray], weights: np.ndarray) -> List[Dict]:
    """Weighted (near-station) mix of the parts with a 90% resampling range.

    The range shows how much the split moves when the fit is repeated on
    resampled days.  It does not show whether the split is right.
    """
    rows = []
    estimates = {}
    for key, values in parts.items():  # (draws, stations)
        finite = np.isfinite(values[0])
        w = np.where(finite, weights, 0.0)
        if w.sum() <= 0:
            continue
        mix = np.nan_to_num(values) @ w / w.sum()
        estimates[key] = mix
    total = sum(m[0] for m in estimates.values())
    for key, mix in estimates.items():
        value = float(mix[0])
        # the range from resampling, widened if needed to contain the all-data estimate
        low, high = min(float(np.quantile(mix, 0.05)), value), max(float(np.quantile(mix, 0.95)), value)
        flag = "Not detected" if key not in ("regional", "other") and high <= 0.05 else None
        rows.append({"source": LABELS[key], "key": key, "ugm3": round(value, 1), "low": round(low, 1),
                     "high": round(high, 1), "share": round(value / total, 3) if total > 0 else 0.0,
                     "flag": flag})
    return sorted(rows, key=lambda r: -r["ugm3"])


def direction_profile(level: pd.Series, wind_direction: pd.Series, wind_speed: pd.Series) -> Optional[Dict]:
    """Conditional probability function: from which direction do high values come?"""
    table = pd.DataFrame({"v": level, "d": wind_direction, "s": wind_speed}).dropna()
    table = table[table["s"] > 0.5]  # direction means little in calm air
    if len(table) < 500:
        return None
    high = table["v"] > table["v"].quantile(0.75)
    bins = (((table["d"] + 22.5) % 360) // 45).astype(int)
    share = high.groupby(bins).mean()
    count = bins.value_counts()
    share = share[count.reindex(share.index) >= 50]
    if share.empty:
        return None
    best = int(share.idxmax())
    return {"direction": SECTOR_NAMES[best], "lift": round(float(share.max() / 0.25), 2)}
