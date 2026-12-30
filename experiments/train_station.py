"""
Train and evaluate the station forecaster against monitoring-station readings.

Chronological protocol (Asia/Kolkata)
-------------------------------------
train        .. 2026-02-28        fit
validation   2026-03-01 .. 04-30  model, loss and interpolation choices
calibration  2026-05-01 .. 07-12  conformal quantiles only
(unused)     2026-07-13 .. 07-22  a gap, scored by nothing
holdout      2026-07-23 ..        not used to fit or to choose the forecaster

The holdout has been looked at more than once while the project was developed
(features and data were added between looks), so read it as a development
holdout, not as an untouched test set.

The shipped model is refit on train+validation.  A separate winter backtest
(fit before 2025-11-01, scored Nov-Feb) reports the hardest season.

Usage
-----
python experiments/train_station.py             # fit, calibrate, validate
python experiments/train_station.py --holdout   # also score the holdout
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from typing import Optional

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.cities import get_city  # noqa: E402
from core.stations import StationData, get_land_use, to_km  # noqa: E402
from forecast.station_model import (  # noqa: E402
    ALPHAS, FEATURES, MAX_HORIZON, RELATIVE_OFFSET, TARGET_WEATHER, ChangeModel, FeatureBuilder,
    idw_weights, interpolate,
)
from forecast.uncertainty import conformal_quantile  # noqa: E402

SEED = 42
TRAIN_END = pd.Timestamp("2026-03-01")
VAL_END = pd.Timestamp("2026-05-01")
CAL_END = pd.Timestamp("2026-07-13")
HOLDOUT_START = pd.Timestamp("2026-07-23")
WINTER = (pd.Timestamp("2025-11-01"), pd.Timestamp("2026-03-01"))
KAPPA = 10.0
EVAL_HOURS = (1, 3, 6, 12, 24, 48, 72)
REPORT_PATH = REPO_ROOT / "docs" / "station_model_report.md"

BASE = dict(learning_rate=0.05, num_leaves=63, objective="huber", alpha=0.4, subsample=0.8,
            subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, min_child_samples=400,
            random_state=SEED, verbose=-1, force_row_wise=True)
RIDGE_PENALTY = 10.0
# Where adding 2018-2022 lowered the error on spring validation and the winter
# backtest.  In Mumbai it did not (0.845 against 0.838 of persistence's error).
OLDER_FOR_FORECAST = {"delhi"}


def rmse(obs, pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(obs) - np.asarray(pred)) ** 2)))


class Pairs:
    """(origin, station, horizon) samples with observed targets."""

    def __init__(self, fb: FeatureBuilder, start, end, stride: int, hours=None, random_hours: int = 0):
        first = 24 if start is None else max(24, int(fb.index.searchsorted(start)))
        stop = int(fb.index.searchsorted(end))
        origins = np.arange(first, stop, stride)
        n_s = len(fb.ids)
        rng = np.random.default_rng(SEED)
        o = np.repeat(origins, n_s)
        s = np.tile(np.arange(n_s), len(origins))
        if random_hours:
            # log-uniform: short horizons are sampled as often as long ones
            h = np.floor(np.exp(rng.uniform(0, np.log(MAX_HORIZON + 1), size=(len(o), random_hours))))
            h = h.astype(int).clip(1, MAX_HORIZON).ravel()
            o, s = np.repeat(o, random_hours), np.repeat(s, random_hours)
        else:
            h = np.tile(np.asarray(hours), len(o))
            o, s = np.repeat(o, len(hours)), np.repeat(s, len(hours))
        keep = (o + h < stop) & np.isfinite(fb.latest[o, s])
        o, s, h = o[keep], s[keep], h[keep]
        keep = np.isfinite(fb.observed[o + h, s])
        self.o, self.s, self.h = o[keep], s[keep], h[keep]
        self.X = fb.rows(self.o, self.s, self.h)
        self.y = fb.observed[self.o + self.h, self.s]
        self.latest = self.X["latest"].to_numpy()


def older_builder(city, data: StationData, land_use) -> Optional[FeatureBuilder]:
    """The same stations in 2018-2022 (experiments/fetch_past.py), for fitting only."""
    folder = REPO_ROOT / "data" / "past" / city.key
    if not (folder / "pm25_hourly.csv.gz").exists():
        return None
    past = StationData(folder, ids=list(data.pm25.columns))
    past.stations = data.stations  # a station does not move between the two periods
    return FeatureBuilder(past, land_use)


def joined(a: Pairs, b: Optional[Pairs]) -> Pairs:
    if b is None:
        return a
    out = Pairs.__new__(Pairs)
    out.X = pd.concat([a.X, b.X], ignore_index=True)
    out.y, out.latest = np.concatenate([a.y, b.y]), np.concatenate([a.latest, b.latest])
    return out


def fit_ridge(train: Pairs) -> dict:
    """Linear model for the change from the latest reading."""
    medians = np.nan_to_num(train.X.median().to_numpy())  # a column may be all-missing
    A = train.X.to_numpy(float)
    A = np.where(np.isfinite(A), A, medians)
    mean, std = A.mean(0), A.std(0) + 1e-9
    A = np.column_stack([np.ones(len(A)), (A - mean) / std])
    coef = np.linalg.solve(A.T @ A + RIDGE_PENALTY * np.eye(A.shape[1]), A.T @ (train.y - train.latest))
    return {"median": medians, "mean": mean, "std": std, "coef": coef}


def fit_booster(train: Pairs, val: Pairs = None, rounds: int = 3000, drop=()):
    """LightGBM for the change relative to the latest reading."""
    target = (train.y - train.latest) / (train.latest + RELATIVE_OFFSET)
    model = lgb.LGBMRegressor(n_estimators=rounds, **BASE)
    X = train.X.assign(**{c: np.nan for c in drop})
    if val is None:
        model.fit(X, target)
    else:
        model.fit(X, target, eval_set=[(val.X.assign(**{c: np.nan for c in drop}),
                                        (val.y - val.latest) / (val.latest + RELATIVE_OFFSET))],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
    return model


def predict(model: ChangeModel, pairs: Pairs) -> np.ndarray:
    return np.maximum(0.0, pairs.latest + model.predict(pairs.X))


def shrink_weights(model: ChangeModel, evaluations) -> np.ndarray:
    """Per-horizon weight on the predicted change, least squares over the
    given (pre-holdout) evaluation sets, in [0, 1] and non-decreasing."""
    change = [model.raw(e.X) for e in evaluations]
    hours = sorted(set(evaluations[0].h))
    weights = []
    for h in hours:
        num = den = 0.0
        for e, d in zip(evaluations, change):
            m = e.h == h
            num += float(np.dot(d[m], (e.y - e.latest)[m]))
            den += float(np.dot(d[m], d[m]))
        weights.append(np.clip(num / max(den, 1e-9), 0.0, 1.0))
    weights = np.maximum.accumulate(weights)
    return np.r_[weights[0], np.interp(np.arange(1, MAX_HORIZON + 1), hours, weights)]


def baselines(fb: FeatureBuilder, pairs: Pairs, climatology_end) -> dict:
    stop = int(fb.index.searchsorted(climatology_end))
    clim = pd.DataFrame(fb.observed[:stop], index=fb.index[:stop]).groupby(fb.index[:stop].hour).mean().to_numpy()
    target = pairs.o + pairs.h
    same = pairs.X["same_hour"].to_numpy()
    cams = fb.weather["cams_pm25"][target]
    return {
        "Latest reading (persistence)": pairs.latest,
        "Same hour, latest day": np.where(np.isfinite(same), same, pairs.latest),
        "Station hourly average": clim[fb.index[target].hour, pairs.s],
        "CAMS model at target hour": np.where(np.isfinite(cams), cams, pairs.latest),
    }


def linear_inputs(fb: FeatureBuilder, pairs: Pairs, climatology: np.ndarray) -> np.ndarray:
    """Six obvious predictors, for a baseline anyone could build."""
    target = pairs.o + pairs.h
    same = pairs.X["same_hour"].to_numpy()
    columns = [np.ones(len(pairs.y)), pairs.latest, pairs.X["city_latest"].to_numpy(),
               np.where(np.isfinite(same), same, pairs.latest), pairs.X["target_wind_speed"].to_numpy(),
               np.where(np.isfinite(fb.weather["cams_pm25"][target]), fb.weather["cams_pm25"][target], pairs.latest),
               climatology[fb.index[target].hour, pairs.s]]
    return np.nan_to_num(np.column_stack(columns))


def simple_linear(fb: FeatureBuilder, fit: Pairs, score: Pairs, climatology_end) -> np.ndarray:
    """Least squares on the six predictors, one fit per horizon."""
    stop = int(fb.index.searchsorted(climatology_end))
    clim = pd.DataFrame(fb.observed[:stop], index=fb.index[:stop]).groupby(fb.index[:stop].hour).mean().to_numpy()
    A, B = linear_inputs(fb, fit, clim), linear_inputs(fb, score, clim)
    out = score.latest.copy()
    for h in np.unique(score.h):
        coef = np.linalg.lstsq(A[fit.h == h], fit.y[fit.h == h], rcond=None)[0]
        out[score.h == h] = np.maximum(0.0, B[score.h == h] @ coef)
    return out


def by_horizon(pairs: Pairs, predictions: dict) -> dict:
    out = {}
    for name, p in predictions.items():
        out[name] = {str(h): round(rmse(pairs.y[pairs.h == h], p[pairs.h == h]), 2) for h in EVAL_HOURS}
        out[name]["all"] = round(rmse(pairs.y, p), 2)
    return out


# ------------------------------------------------------------------- map accuracy
def loso(values: np.ndarray, xy: np.ndarray, power: float, static: np.ndarray = None) -> np.ndarray:
    """Predict each station's column of (times, stations) from the others only."""
    out = np.full(values.shape, np.nan)
    n = values.shape[1]
    for s in range(n):
        others = np.arange(n) != s
        weights = idw_weights(xy[others], xy[[s]], power)
        pred = interpolate(weights, values[:, others].T)[0]
        if static is not None:  # land-use correction fitted on the other stations
            mean_level = np.nanmean(values[:, others], axis=0)
            A = np.column_stack([np.ones(others.sum()), static[others]])
            keep = np.isfinite(mean_level)
            ratio = mean_level[keep] / np.mean(mean_level[keep]) - 1.0
            coef = np.linalg.solve(A[keep].T @ A[keep] + 5.0 * np.eye(A.shape[1]), A[keep].T @ ratio)
            own = float(np.r_[1.0, static[s]] @ coef)
            near = (weights[0] / weights[0].sum()) @ (A @ coef)
            pred = pred * (1.0 + own - near)
        out[:, s] = pred
    return out


def map_scores(values: np.ndarray, xy: np.ndarray, static: np.ndarray) -> dict:
    ok = np.isfinite(values)

    def score(p):
        m = ok & np.isfinite(p)
        return round(rmse(values[m], p[m]), 2)

    n = values.shape[1]
    total, count = np.nansum(values, axis=1, keepdims=True), ok.sum(axis=1, keepdims=True)
    city = (total - np.where(ok, values, 0.0)) / np.maximum(count - ok, 1)
    d = np.linalg.norm(xy[:, None] - xy[None], axis=2) + np.where(np.eye(n, dtype=bool), 1e9, 0.0)
    out = {"City average": score(city), "Nearest station": score(values[:, np.argmin(d, axis=1)])}
    for p in (1.0, 2.0, 3.0):
        out[f"IDW power {p:g}"] = score(loso(values, xy, p))
    out["IDW power 2 + land use"] = score(loso(values, xy, 2.0, static))
    return out


def station_predictions(fb, model, start, end, stride):
    """(origins, stations, horizons 0..72) forecasts and matching observations."""
    first, stop = int(fb.index.searchsorted(start)), int(fb.index.searchsorted(end))
    origins = np.arange(first, stop - 1, stride)
    n_s = len(fb.ids)
    o = np.repeat(origins, n_s * MAX_HORIZON)
    s = np.tile(np.repeat(np.arange(n_s), MAX_HORIZON), len(origins))
    h = np.tile(np.arange(1, MAX_HORIZON + 1), len(origins) * n_s)
    pred = np.full((len(origins), n_s, MAX_HORIZON + 1), np.nan)
    obs = np.full_like(pred, np.nan)
    pred[:, :, 0] = fb.latest[origins]
    obs[:, :, 0] = fb.observed[origins]
    X = fb.rows(o, s, h)
    values = np.maximum(0.0, X["latest"].to_numpy() + model.predict(X))
    values = np.where(np.isfinite(X["latest"].to_numpy()), values, np.nan)
    pred[:, :, 1:] = values.reshape(len(origins), n_s, MAX_HORIZON)
    inside = o + h < stop
    truth = np.full(len(o), np.nan)
    truth[inside] = fb.observed[(o + h)[inside], s[inside]]
    obs[:, :, 1:] = truth.reshape(len(origins), n_s, MAX_HORIZON)
    return pred, obs


def unmonitored(pred: np.ndarray, xy: np.ndarray, power: float) -> np.ndarray:
    """Leave-one-station-out interpolation of (origins, stations, horizons)."""
    out = np.empty_like(pred)
    for k in range(pred.shape[2]):
        out[:, :, k] = loso(pred[:, :, k], xy, power)
    return out


def quantiles(obs: np.ndarray, pred: np.ndarray) -> dict:
    scores = np.abs(obs - pred) / (pred + KAPPA)
    out = {}
    for alpha in ALPHAS:
        q = [conformal_quantile(scores[:, :, k][np.isfinite(scores[:, :, k])], float(alpha))
             if np.isfinite(scores[:, :, k]).any() else 0.0 for k in range(pred.shape[2])]
        q = np.asarray(q)
        q[1:] = np.maximum.accumulate(q[1:])
        out[alpha] = q.round(5).tolist()
    return out


def coverage(obs, pred, q90) -> dict:
    out = {}
    for k in (0,) + EVAL_HOURS:
        half = q90[k] * (pred[:, :, k] + KAPPA)
        m = np.isfinite(obs[:, :, k]) & np.isfinite(pred[:, :, k])
        if k == 0 and not (np.abs(obs[:, :, 0] - pred[:, :, 0])[m] > 0).any():
            continue
        out[str(k)] = round(float(np.mean(np.abs(obs[:, :, k] - pred[:, :, k])[m] <= half[m]) * 100), 1)
    return out


def coverage_by_level(obs, pred, q90) -> dict:
    """Share of observations inside the 90% band (all horizons), by how bad the hour was."""
    q = np.asarray(q90)[None, None, 1:]
    o, p = obs[:, :, 1:], pred[:, :, 1:]
    inside = np.abs(o - p) <= q * (p + KAPPA)
    ok = np.isfinite(o) & np.isfinite(p)
    out = {}
    for name, level in (("all", -1.0), ("above_120", 120.0), ("above_250", 250.0)):
        m = ok & (o > level)
        out[name] = round(float(inside[m].mean() * 100), 1) if m.any() else None
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--holdout", action="store_true")
    parser.add_argument("--city", default="delhi")
    args = parser.parse_args()
    city = get_city(args.city)
    global REPORT_PATH
    if city.key != "delhi":
        REPORT_PATH = REPO_ROOT / "docs" / f"station_model_report_{city.key}.md"

    data = StationData(city.station_dir)
    fb = FeatureBuilder(data, get_land_use(city.key))
    xy = to_km(data.stations["lat"], data.stations["lon"])
    static = get_land_use(city.key).features(data.stations["lat"], data.stations["lon"])
    static_cols = static[["road_km_500m", "industry_2km", "construction_1km", "schools_1km"]].to_numpy()
    static_z = (static_cols - static_cols.mean(0)) / (static_cols.std(0) + 1e-9)
    print(f"{len(fb.ids)} stations, {fb.index[0]} .. {fb.index[-1]}", flush=True)

    # 1) choose the design on validation and the winter backtest (both pre-holdout)
    train = Pairs(fb, None, TRAIN_END, stride=3, random_hours=5)
    val = Pairs(fb, TRAIN_END, VAL_END, stride=3, hours=EVAL_HOURS)
    winter_train = Pairs(fb, None, WINTER[0], stride=3, random_hours=5)
    winter_eval = Pairs(fb, WINTER[0], WINTER[1], stride=6, hours=EVAL_HOURS)
    # older winters, all of them before every period that is scored
    past = older_builder(city, data, get_land_use(city.key)) if city.key in OLDER_FOR_FORECAST else None
    older = None if past is None else Pairs(past, None, past.index[-1], stride=7, random_hours=5)
    train, winter_train = joined(train, older), joined(winter_train, older)
    print(f"train pairs {len(train.y):,} ({0 if older is None else len(older.y):,} from 2018-2022), "
          f"validation {len(val.y):,}, winter {len(winter_eval.y):,}", flush=True)

    booster = fit_booster(train, val)
    rounds = int(booster.best_iteration_ or 500)
    ridge = fit_ridge(train)
    winter_booster, winter_ridge = fit_booster(winter_train, rounds=rounds), fit_ridge(winter_train)
    designs = {
        "LightGBM only": ({"booster": booster}, {"booster": winter_booster}),
        "Linear (ridge) only": ({"ridge": ridge}, {"ridge": winter_ridge}),
        "Blend of both": ({"ridge": ridge, "booster": booster}, {"ridge": winter_ridge, "booster": winter_booster}),
    }
    scores = {}
    for name, (spring, winter_parts) in designs.items():
        scores[name] = float(np.mean([
            rmse(val.y, predict(ChangeModel(**spring), val)) / rmse(val.y, val.latest),
            rmse(winter_eval.y, predict(ChangeModel(**winter_parts), winter_eval)) / rmse(winter_eval.y, winter_eval.latest),
        ]))
        print(f"  {name}: error relative to persistence {scores[name]:.3f}", flush=True)
    best = min(scores, key=scores.get)
    spring_model, winter_model = ChangeModel(**designs[best][0]), ChangeModel(**designs[best][1])
    shrink = shrink_weights(spring_model, [val]) * 0.5 + shrink_weights(winter_model, [winter_eval]) * 0.5
    spring_model.shrink = winter_model.shrink = shrink

    no_weather = tuple(f"target_{c}" for c in TARGET_WEATHER)
    blind_train = Pairs.__new__(Pairs)
    blind_train.__dict__.update(train.__dict__)
    blind_train.X = train.X.assign(**{c: np.nan for c in no_weather})
    blind = ChangeModel(booster=fit_booster(train, val, drop=no_weather),
                        ridge=fit_ridge(blind_train) if "ridge" in designs[best][0] else None)
    blind.shrink = shrink
    blind_val = Pairs.__new__(Pairs)
    blind_val.__dict__.update(val.__dict__)
    blind_val.X = val.X.assign(**{c: np.nan for c in no_weather})
    table = {"Station model": predict(spring_model, val),
             "Same without target-hour weather": predict(blind, blind_val),
             "LightGBM only": predict(ChangeModel(booster=booster), val),
             "Linear (ridge) only": predict(ChangeModel(ridge=ridge), val)}
    table.update(baselines(fb, val, TRAIN_END))
    validation = by_horizon(val, table)
    print(pd.DataFrame(validation).T.to_string(), flush=True)

    table = {"Station model": predict(winter_model, winter_eval),
             "LightGBM only": predict(ChangeModel(booster=winter_booster), winter_eval),
             "Linear (ridge) only": predict(ChangeModel(ridge=winter_ridge), winter_eval)}
    table.update(baselines(fb, winter_eval, WINTER[0]))
    winter = by_horizon(winter_eval, table)
    print("winter backtest:\n", pd.DataFrame(winter).T.to_string(), flush=True)

    # 2) interpolation choice, on validation readings
    window = (fb.index >= TRAIN_END) & (fb.index < VAL_END)
    maps = map_scores(fb.observed[window], xy, static_z)
    print("map (leave one station out):", maps, flush=True)
    # power 0 is the city average: chosen when stations do not predict their neighbours any better
    choices = {k: v for k, v in maps.items() if k == "City average" or (k.startswith("IDW power") and "land" not in k)}
    chosen = min(choices, key=choices.get)
    power = 0.0 if chosen == "City average" else float(chosen.split()[-1])

    # 3) refit on train+validation, then calibrate on unseen months
    full = joined(Pairs(fb, None, VAL_END, stride=3, random_hours=5), older)
    parts = designs[best][0]
    model = ChangeModel(
        ridge=fit_ridge(full) if "ridge" in parts else None,
        booster=fit_booster(full, rounds=int(round(rounds * len(full.y) / len(train.y)))) if "booster" in parts else None,
    )
    model.shrink = shrink
    pred, obs = station_predictions(fb, model, VAL_END, CAL_END, stride=5)
    far = unmonitored(pred, xy, power)
    conformal = {"kappa": KAPPA, "station": quantiles(obs, pred), "unmonitored": quantiles(obs, far)}

    city.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, city.station_model)
    gain, total = [], 1.0
    if model.booster is not None:
        gain = sorted(zip(FEATURES, model.booster.booster_.feature_importance("gain")), key=lambda kv: -kv[1])
        total = sum(v for _, v in gain) or 1.0
    meta = {
        "model_version": f"Station forecaster v3.0 ({best.lower()})",
        "training_date": date.today().isoformat(),
        "city": city.name,
        "dataset": "Station PM2.5 (OpenAQ archive of CPCB monitors), weather forecasts, upwind monitors, "
                   "VIIRS fires, CAMS, OSM",
        "stations": len(fb.ids),
        "data_range": [str(fb.index[0]), str(fb.index[-1])],
        "older_training_data": None if older is None else {
            "range": [str(past.index[0]), str(past.index[-1])], "pairs": int(len(older.y)),
            "weather": "observed (no forecast archive for those years)"},
        "splits": {"train_end": str(TRAIN_END), "validation_end": str(VAL_END), "calibration_end": str(CAL_END),
                   "holdout_start": str(HOLDOUT_START)},
        "interpolation_power": power,
        "map_validation_rmse": maps,
        "validation_rmse": validation,
        "winter_backtest_rmse": winter,
        "design_scores": {k: round(v, 3) for k, v in scores.items()},
        "shrink_weights": {str(h): round(float(shrink[h]), 3) for h in EVAL_HOURS},
        "conformal": conformal,
        "feature_importance_gain_pct": {k: round(100 * v / total, 2) for k, v in gain[:12]},
    }

    if args.holdout:
        ev = Pairs(fb, HOLDOUT_START, fb.index[-1], stride=4, hours=EVAL_HOURS)
        table = {"Station model": predict(model, ev),
                 "LightGBM only": predict(ChangeModel(booster=model.booster), ev) if model.booster is not None else ev.latest,
                 "Linear (ridge) only": predict(ChangeModel(ridge=fit_ridge(full)), ev)}
        table["Simple linear, 6 inputs"] = simple_linear(
            fb, Pairs(fb, None, VAL_END, stride=3, hours=EVAL_HOURS), ev, VAL_END)
        table.update(baselines(fb, ev, VAL_END))
        hpred, hobs = station_predictions(fb, model, HOLDOUT_START, fb.index[-1], stride=11)
        hfar = unmonitored(hpred, xy, power)
        window = fb.index >= HOLDOUT_START
        daily = table["Station model"]
        months = fb.index[ev.o].to_period("M").astype(str)
        meta["holdout"] = {
            "start": str(HOLDOUT_START), "end": str(fb.index[-1]), "pairs": int(len(ev.y)),
            "rmse": by_horizon(ev, table),
            "by_month": {m: {"model": round(rmse(ev.y[months == m], daily[months == m]), 1),
                             "persistence": round(rmse(ev.y[months == m], ev.latest[months == m]), 1),
                             "mean_pm25": round(float(ev.y[months == m].mean()), 1)} for m in sorted(set(months))},
            "station_coverage_90": coverage(hobs, hpred, conformal["station"]["0.1"]),
            "unmonitored_coverage_90": coverage(hobs, hfar, conformal["unmonitored"]["0.1"]),
            "coverage_90_by_level": coverage_by_level(hobs, hpred, conformal["station"]["0.1"]),
            "map_rmse": map_scores(fb.observed[window], xy, static_z),
            "unmonitored_rmse": {str(k): round(rmse(hobs[:, :, k][m], hfar[:, :, k][m]), 2)
                                 for k in (0,) + EVAL_HOURS
                                 for m in [np.isfinite(hobs[:, :, k]) & np.isfinite(hfar[:, :, k])]},
        }
        day = ev.h == 24
        error = np.abs(ev.y[day] - daily[day])
        meta["holdout"]["mae_24h"] = round(float(error.mean()), 2)
        meta["holdout"]["mape_24h"] = round(float(100 * np.mean(error / np.maximum(ev.y[day], 1.0))), 1)
        half = np.asarray(conformal["station"]["0.1"])[24] * (daily[day] + KAPPA)
        meta["holdout"]["width_24h"] = round(float(np.mean(2 * half)), 1)
        print(json.dumps(meta["holdout"], indent=1), flush=True)

    city.station_meta.write_text(json.dumps(meta, indent=1), encoding="utf-8")
    write_report(meta)
    print(f"saved -> {city.station_model}")


def _table(rows: dict) -> list:
    heads = [f"+{h} h" for h in EVAL_HOURS] + ["All"]
    lines = ["| Model | " + " | ".join(heads) + " |", "|---" * (len(heads) + 1) + "|"]
    for name, values in rows.items():
        lines.append(f"| {name} | " + " | ".join(str(values[str(h)]) for h in EVAL_HOURS) + f" | {values['all']} |")
    return lines


def write_report(meta: dict) -> None:
    lines = [
        "# Station forecaster report", "",
        f"_Generated by `experiments/train_station.py` on {meta['training_date']}._", "",
        f"**Data:** {meta['dataset']}; {meta['stations']} stations, {meta['data_range'][0][:10]} to "
        f"{meta['data_range'][1][:10]}.  ",
        *([f"**Older winters, for fitting only:** {meta['older_training_data']['range'][0][:10]} to "
           f"{meta['older_training_data']['range'][1][:10]}, with observed weather.  "]
          if meta.get("older_training_data") else []),
        f"**Model:** {meta['model_version']}. RMSE in µg/m³ against station readings; lower is better.", "",
    ]
    if "holdout" in meta:
        h = meta["holdout"]
        lines += [f"## Development holdout ({h['start'][:10]} to {h['end'][:10]})", "",
                  "Not used to fit or choose the forecaster, but looked at more than once while the project "
                  "was developed, so it is not an untouched test set.", ""]
        lines += _table(h["rmse"])
        lines += ["", "| Month | Mean PM2.5 | Model | Latest reading |", "|---|---|---|---|"]
        lines += [f"| {m} | {v['mean_pm25']} | {v['model']} | {v['persistence']} |" for m, v in h["by_month"].items()]
        lines += ["", f"90% band coverage at stations by horizon: {h['station_coverage_90']}.  ",
                  f"At unmonitored locations (station left out): {h['unmonitored_coverage_90']}.  ",
                  f"Error at unmonitored locations by horizon: {h['unmonitored_rmse']}.", "",
                  f"Coverage of the 90% station band by how high the observed PM2.5 was: "
                  f"{h['coverage_90_by_level']}.  The bands are too narrow on the worst hours.", ""]
    lines += ["## Validation (Mar-Apr 2026, used to choose the model)", ""]
    lines += _table(meta["validation_rmse"])
    lines += ["", "## Winter backtest (fit before Nov 2025, scored Nov 2025 - Feb 2026)", "",
              "Also used to choose the design and the shrink weights, so it is not an independent test.", ""]
    lines += _table(meta["winter_backtest_rmse"])
    lines += ["", "## Map accuracy: each station predicted from the others (validation)", "",
              "| Method | RMSE |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in meta["map_validation_rmse"].items()]
    lines += [
        "", "## Caveats", "",
        "- Weather at the target hour is the forecast issued 1-3 days earlier (Open-Meteo previous runs), "
        "as it would be in live use.",
        "- CAMS values and the current hour's weather (ERA5) come from archives; live use would have a delay.",
        "- Which stations are included is decided from their coverage over the whole period.",
        "- Station readings are not independently quality-assured here beyond range and stuck-sensor checks.",
        "",
    ]
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
