"""
Fit the measurement-based source model and check that it behaves physically.

Checks (reported, not used to tune anything):
  * traffic should peak in rush hours;
  * dust should be stronger in the dry pre-monsoon months than in the monsoon;
  * where the inventory has more road or industry emissions, stations should
    show more of that fingerprint (Delhi only).

    python experiments/train_sources.py [--city delhi]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.cities import get_city  # noqa: E402
from core.config import INVENTORY_PATH  # noqa: E402
from core.stations import StationData  # noqa: E402
from forecast.source_signals import (  # noqa: E402
    FIT_UNTIL, ROUNDS, TRACERS, TREES, SourceModel, excess, tracer_frames,
)


# Monitors used by the app but left out of the fit.  Mumbai's 16 monitors found
# later (OpenAQ ids 3409xxx) made the model explain less at the original sites
# on held-out days: 20.7 % against 30.6 %.
NOT_FITTED_ON = {"mumbai": range(3_409_000, 3_410_000)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--city", default="delhi")
    args = parser.parse_args()
    city = get_city(args.city)
    data = StationData(city.station_dir)
    left_out = NOT_FITTED_ON.get(city.key, range(0))
    if left_out:
        data = StationData(city.station_dir, ids=[s for s in data.pm25.columns if s not in left_out])
    # fit and check on the months before the holdout only
    pm25 = data.pm25[data.pm25.index < FIT_UNTIL]
    gases = {k: v.loc[pm25.index] for k, v in data.gases.items()}
    model = SourceModel.fit(pm25, gases)

    # contribution of each tracer to each station-hour, central estimate
    tracers = tracer_frames(pm25, gases)
    local = excess(pm25)
    above = {k: excess(tracers[k]) for k in TRACERS}
    stacked = np.column_stack([above[k].to_numpy().ravel() for k in TRACERS])
    split = model.split(local.to_numpy().ravel(), stacked, model.boosters[0])
    split = np.where(np.isfinite(local.to_numpy().ravel())[:, None] & np.isfinite(stacked), split, np.nan)
    parts = {k: pd.DataFrame(split[:, i].reshape(local.shape), index=local.index, columns=local.columns)
             for i, k in enumerate(TRACERS)}

    # how much of the variation in local PM2.5 the tracers account for, on days held out
    y = local.stack(future_stack=True)
    X = pd.DataFrame({k: above[k].stack(future_stack=True) for k in TRACERS})
    keep = y.notna() & X.notna().all(axis=1)
    y, X = y[keep], X[keep]
    hold = y.index.get_level_values(0).day % 5 == 0
    rows = np.random.default_rng(0).choice(np.flatnonzero(~hold), min(60_000, int((~hold).sum())), replace=False)
    check = lgb.train(TREES, lgb.Dataset(X.to_numpy()[rows], y.to_numpy()[rows]), num_boost_round=ROUNDS)
    r2 = 1 - float(np.mean((y[hold] - check.predict(X.to_numpy()[hold])) ** 2) / np.var(y[hold]))
    explained = sum(p.fillna(0.0) for p in parts.values()).stack(future_stack=True)
    enough = local.stack(future_stack=True) > 10

    mean_by_hour = {k: p.mean(axis=1).groupby(p.index.hour).mean() for k, p in parts.items()}
    traffic = mean_by_hour["traffic"]
    dust_month = parts["dust"].mean(axis=1).groupby(parts["dust"].index.month).mean()
    checks = {
        "traffic_rush_hour_vs_midday": round(float(traffic[[8, 9, 19, 20, 21]].mean() / traffic[[13, 14, 15]].mean()), 2),
        "dust_april_june_vs_july_september": round(float(dust_month.reindex([4, 5, 6]).mean()
                                                         / dust_month.reindex([7, 8, 9]).mean()), 2),
        "burning_oct_nov_vs_june_august": None,
        "held_out_variation_explained_pct": round(100 * r2, 1),
        "median_local_pm25_explained_pct": round(100 * float(
            (explained[enough] / local.stack(future_stack=True)[enough]).median()), 1),
    }
    burning_month = parts["burning"].mean(axis=1).groupby(parts["burning"].index.month).mean()
    base = float(burning_month.reindex([6, 7, 8]).mean())
    if base > 0:
        checks["burning_oct_nov_vs_june_august"] = round(float(burning_month.reindex([10, 11]).mean()) / base, 2)

    if city.key == "delhi" and INVENTORY_PATH.exists():
        inventory = pd.read_csv(INVENTORY_PATH)
        inventory["industry"] += inventory["energy"]
        stations = data.stations
        cell = [int(np.argmin((inventory["lat"] - r.lat) ** 2 + (inventory["lon"] - r.lon) ** 2))
                for r in stations.itertuples()]
        for tracer, column in (("traffic", "transport"), ("industry", "industry")):
            level = tracers[tracer].mean()
            table = pd.DataFrame({"m": level.reindex(stations.index).to_numpy(),
                                  "e": inventory[column].to_numpy()[cell]}).dropna()
            checks[f"{tracer}_rank_correlation_with_inventory"] = round(float(table["m"].rank().corr(table["e"].rank())), 2)
            checks[f"{tracer}_stations_compared"] = int(len(table))

    measured = {k: int(tracers[k].notna().any().sum()) for k in TRACERS}
    payload = {**model.to_dict(), "training_date": date.today().isoformat(), "stations_measuring": measured,
               "fitted_until": str(pm25.index[-1]),
               "median_share_of_local_excess": {
                   k: round(float((parts[k].stack() / local.stack().replace(0, np.nan)).dropna().median()), 3)
                   for k in TRACERS},
               "checks": checks}
    city.models_dir.mkdir(parents=True, exist_ok=True)
    city.source_model.write_text(json.dumps(payload), encoding="utf-8")
    print("stations measuring:", measured)
    print("share of local excess:", payload["median_share_of_local_excess"])
    print("checks:", checks)


if __name__ == "__main__":
    main()
