"""
Did past GRAP restrictions change anything?

For every order that imposed or lifted a construction ban or GRAP Stage III/IV, compare Delhi with
monitors outside the restricted region (Punjab and Chandigarh), before and
after the order (difference-in-differences):

    gap(day)  = log(Delhi median) - log(outside median)
    change    = mean gap, days +1..+k  -  mean gap, days -k..-1

Weather and smoke that hit both areas cancel out; what is left of the
weather and season is then removed by a linear fit on days away from orders.  A negative change after an
order imposing restrictions means Delhi improved relative to outside.  Each
change is compared with the same statistic on ordinary dates of the same season
(placebo test), because pollution moves a lot by itself.

Limits: restrictions are imposed when pollution is already high, so some fall
afterwards would happen anyway; the two regions are not identical; there are few
events.  Writes ``data/grap/grap_effects.json``.

    python experiments/grap_effects.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.config import STATION_DIR  # noqa: E402

GRAP_DIR = REPO_ROOT / "data" / "grap"
PAST_DIR = REPO_ROOT / "data" / "past" / "delhi"
WINDOWS = (3, 7)
POLLUTANTS = {"PM2.5": "pm25", "PM10": "pm10", "NO2": "no2"}
# Monitors outside the National Capital Region, so never under GRAP.
OUTSIDE = ("PPCB", "Chandigarh", "CPCC")
MIN_STATIONS = 5


def daily_median(path: Path, keep=None) -> pd.Series:
    frame = pd.read_csv(path, index_col="timestamp", parse_dates=True)
    frame.columns = frame.columns.astype(int)
    if keep is not None:
        frame = frame[[c for c in frame.columns if c in keep]]
    daily = frame.resample("D").mean().where(frame.resample("D").count() >= 12)
    return daily.median(axis=1).where(daily.count(axis=1) >= MIN_STATIONS)


def change(gap: pd.Series, day: pd.Timestamp, k: int):
    before = gap.loc[day - pd.Timedelta(days=k): day - pd.Timedelta(days=1)].dropna()
    after = gap.loc[day + pd.Timedelta(days=1): day + pd.Timedelta(days=k)].dropna()
    if len(before) < max(2, k // 2) or len(after) < max(2, k // 2):
        return None
    return float(after.mean() - before.mean())


def weather_of(directory: Path) -> pd.DataFrame:
    """Daily city weather of one period."""
    table = pd.concat([pd.read_csv(f, parse_dates=["time"]) for f in sorted(directory.glob("weather_*.csv"))])
    theta = np.radians(table["wind_direction_10m"])
    table["u"] = -table["wind_speed_10m"] * np.sin(theta)
    table["v"] = -table["wind_speed_10m"] * np.cos(theta)
    daily = table.set_index("time").resample("D")
    out = daily[["wind_speed_10m", "u", "v", "temperature_2m", "relative_humidity_2m"]].mean()
    out["rain"] = np.log1p(daily["precipitation"].sum())
    return out


def without_weather(gap: pd.Series, weather: pd.DataFrame, excluded: set) -> pd.Series:
    """The part of the Delhi-outside gap that weather and season do not explain,
    fitted on days away from every order."""
    day = 2 * np.pi * gap.index.dayofyear.to_numpy() / 365.25
    A = np.column_stack([np.ones(len(gap)), weather.reindex(gap.index).to_numpy(), np.sin(day), np.cos(day),
                         (gap.index.year >= 2025).astype(float)])
    y = gap.to_numpy()
    usable = np.isfinite(y) & np.isfinite(A).all(axis=1)
    fit = usable & ~gap.index.isin(list(excluded))
    coef = np.linalg.lstsq(A[fit], y[fit], rcond=None)[0]
    return pd.Series(np.where(usable, y - A @ coef, np.nan), index=gap.index)


def order_events(files) -> pd.DataFrame:
    orders = pd.concat([pd.read_csv(f, parse_dates=["date"]) for f in files], ignore_index=True)
    strong = orders[orders["stage"] >= 3]
    # one event per day and direction: III and IV imposed together count once
    events = strong.groupby(["date", "action"])["stage"].max().reset_index()
    # orders of the same kind a few days apart share their windows: keep the first
    gap_days = events.groupby("action")["date"].diff().dt.days
    return events[~(gap_days <= 3)].reset_index(drop=True)


def study(gap: pd.Series, raw: pd.Series, events: pd.DataFrame, k: int) -> dict:
    season = gap[gap.index.month.isin((10, 11, 12, 1, 2))].dropna().index
    near_order = {d + pd.Timedelta(days=i) for d in events["date"] for i in range(-3, 4)}
    placebo = np.array([c for d in season if d not in near_order for c in [change(gap, d, k)] if c is not None])
    rows = []
    for event in events.itertuples():
        c = change(gap, event.date, k)
        if c is not None:
            rows.append({"date": event.date.date().isoformat(), "action": event.action,
                         "stage": int(event.stage), "change_pct": round(100 * (np.exp(c) - 1), 1),
                         "raw_delhi_change_pct": round(100 * (np.exp(change(raw, event.date, k) or 0) - 1), 1)})
    summary = {}
    for action in ("invoked", "revoked"):
        values = [np.log1p(r["change_pct"] / 100) for r in rows if r["action"] == action]
        if not values:
            continue
        mean = float(np.mean(values))
        rng = np.random.default_rng(0)
        draws = rng.choice(placebo, (20000, len(values))).mean(axis=1)
        p = float(np.mean(np.abs(draws - placebo.mean()) >= abs(mean - placebo.mean())))
        summary[action] = {
            "events": len(values), "mean_change_pct": round(100 * (np.exp(mean) - 1), 1),
            "ordinary_dates_range_pct": [round(float(100 * (np.exp(q) - 1)), 1)
                                         for q in np.quantile(draws, [0.05, 0.95])],
            "p_value": round(p, 3),
            # a real change this large would have been caught about 8 times in 10
            "smallest_detectable_change_pct": round(float(100 * (1 - np.exp(-2.8 * draws.std()))), 1),
        }
    return {"summary": summary, "events": rows, "placebo_dates": int(len(placebo))}


def main() -> None:
    stations = pd.read_csv(STATION_DIR / "stations.csv")
    delhi_ids = set(stations[stations["name"].str.contains("Delhi")
                             & ~stations["name"].str.contains("UPPCB|HSPCB")]["station_id"])
    upwind = pd.read_csv(STATION_DIR / "upwind_stations.csv")
    outside_ids = set(upwind[upwind["name"].str.contains("|".join(OUTSIDE))]["station_id"])
    print(f"Delhi stations {len(delhi_ids)}, comparison stations {len(outside_ids)}")

    periods = [p for p in (PAST_DIR, STATION_DIR) if (p / "pm25_hourly.csv.gz").exists()]
    weather = pd.concat([weather_of(p) for p in periods])
    orders = [GRAP_DIR / "grap_orders.csv"]
    all_orders = orders + [f for f in [GRAP_DIR / "older_orders.csv"] if PAST_DIR in periods and f.exists()]

    variants, results = {}, {}
    for label, name in POLLUTANTS.items():
        gaps, raws = [], []
        for directory in periods:
            delhi = daily_median(directory / f"{name}_hourly.csv.gz", delhi_ids)
            outside = daily_median(directory / f"upwind_{name}_hourly.csv.gz", outside_ids)
            gaps.append((np.log(delhi) - np.log(outside)).replace([np.inf, -np.inf], np.nan))
            raws.append(np.log(delhi))
        gap, raw = pd.concat(gaps), pd.concat(raws)
        recent = gap[gap.index >= "2025-01-01"]
        results[label], variants[label] = {}, {}
        for k in WINDOWS:
            every = order_events(all_orders)
            excluded = {d + pd.Timedelta(days=i) for d in every["date"] for i in range(-k, k + 1)}
            adjusted = without_weather(gap, weather, excluded)
            table = {
                "all winters, weather removed": study(adjusted, raw, every, k),
                "all winters": study(gap, raw, every, k),
                "since 2025 only": study(recent, raw, order_events(orders), k),
            }
            results[label][str(k)] = table["all winters, weather removed"]
            variants[label][str(k)] = {key: value["summary"] for key, value in table.items()}
            for key, value in table.items():
                print(label, f"+/-{k} days", key, json.dumps(value["summary"]))

    payload = {
        "method": "Difference-in-differences, Delhi vs Punjab/Chandigarh monitors, weather removed, "
                  "with a placebo test",
        "winters": "2018-2022 and 2025-2026 (2023-2024 missing from the archive)" if PAST_DIR in periods
                   else "2025-2026",
        "delhi_stations": len(delhi_ids), "comparison_stations": len(outside_ids),
        "results": results, "variants": variants,
    }
    (GRAP_DIR / "grap_effects.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
