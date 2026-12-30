"""
Train and score the next-day warning model.

Choices are made only on data before 23 July 2026: the model is fitted leaving
out one month at a time, every month in turn, so alarm levels reflect how rare
bad days are across a whole year.  The "watch" level has the best F2 score
(recall counts twice), except where a city is set to catch a given share of bad
days (``WATCH_CATCHES``); the "warning" level is fixed
at a 50 % chance ("more likely than not").  The final model is fitted on everything before 23 July
and scored on the later months.

Station-days from 2018-2022 (experiments/fetch_past.py), where present, are
added to every fit; no month of those years is scored.

    python experiments/train_alerts.py [--city delhi]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.cities import get_city  # noqa: E402
from core.stations import StationData, get_land_use  # noqa: E402
from forecast.alerts import LEVELS, AlertModel, alert_features  # noqa: E402
from forecast.station_model import FeatureBuilder  # noqa: E402
from train_station import older_builder  # noqa: E402

HOLDOUT_START = pd.Timestamp("2026-07-23")
FIRM_CHANCE = 0.5  # a warning rather than a watch: more likely than not
# Where the team chose a watch that catches bad days over one that spares false alarms: the
# highest level that still catches this share on left-out months (not F2).
WATCH_CATCHES = {"mumbai": 0.80}
PARAMS = dict(n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=300, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=10.0, random_state=42, verbose=-1)


def samples(fb: FeatureBuilder, hours) -> dict:
    """(origin, station) pairs with the observed mean of the following 24 hours."""
    observed = pd.DataFrame(fb.observed, index=fb.index)
    ahead = observed[::-1].rolling(24, min_periods=18).mean()[::-1].shift(-1)  # mean of t+1..t+24
    before = observed.rolling(24, min_periods=18).mean()
    origins = np.flatnonzero(np.isin(fb.index.hour, hours))
    origins = origins[(origins >= 24) & (origins + 24 < len(fb.index))]
    o = np.repeat(origins, len(fb.ids))
    s = np.tile(np.arange(len(fb.ids)), len(origins))
    target, previous = ahead.to_numpy()[o, s], before.to_numpy()[o, s]
    keep = np.isfinite(target) & np.isfinite(previous) & np.isfinite(fb.latest[o, s])
    o, s = o[keep], s[keep]
    return {"o": o, "s": s, "y": target[keep], "yesterday": previous[keep], "time": fb.index[o],
            "X": alert_features(fb, o, s)}


def scores(event: np.ndarray, alarm: np.ndarray, yesterday: np.ndarray, limit: float) -> dict:
    new = event & (yesterday <= limit)
    hit = int((alarm & event).sum())
    return {
        "events": int(event.sum()), "caught_pct": round(100 * hit / max(event.sum(), 1), 1),
        "false_alarm_pct": round(100 * float((alarm & ~event).sum()) / max(alarm.sum(), 1), 1),
        "new_episodes": int(new.sum()),
        "new_caught_pct": round(100 * float((alarm & new).sum()) / max(new.sum(), 1), 1),
    }


def best_threshold(event: np.ndarray, probability: np.ndarray) -> float:
    best, chosen = -1.0, 0.5
    for t in np.arange(0.05, 0.71, 0.01):
        alarm = probability >= t
        hit = (alarm & event).sum()
        if not hit:
            continue
        precision, recall = hit / alarm.sum(), hit / event.sum()
        f2 = 5 * precision * recall / (4 * precision + recall)
        if f2 > best:
            best, chosen = f2, float(round(t, 2))
    return chosen


def catching_threshold(event: np.ndarray, probability: np.ndarray, share: float) -> float:
    """The highest alarm level that catches at least ``share`` of the events."""
    for t in np.arange(0.70, 0.005, -0.01):
        if ((probability >= t) & event).sum() >= share * event.sum():
            return float(round(t, 2))
    return 0.01


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--city", default="delhi")
    args = parser.parse_args()
    city = get_city(args.city)
    data = StationData(city.station_dir)
    fb = FeatureBuilder(data, get_land_use(city.key))
    train_all = samples(fb, range(0, 24, 3))
    morning = samples(fb, [8])  # one warning a day is what gets scored
    past = older_builder(city, data, get_land_use(city.key))
    older = None if past is None else samples(past, range(0, 24, 3))
    print(f"{len(train_all['y']):,} training rows, {0 if older is None else len(older['y']):,} from 2018-2022",
          flush=True)

    def fit_on(rows: np.ndarray, limit: float):
        """Fit on the chosen current rows plus every older one."""
        X, y = train_all["X"][rows], train_all["y"][rows] > limit
        if older is not None:
            X = pd.concat([X, older["X"]], ignore_index=True)
            y = np.concatenate([y, older["y"] > limit])
        return lgb.LGBMClassifier(**PARAMS).fit(X, y)

    models, thresholds, firm, report = {}, {}, {}, {}
    month_all = train_all["time"].strftime("%Y-%m")
    month_morning = morning["time"].strftime("%Y-%m")
    before = train_all["time"] < HOLDOUT_START - pd.Timedelta(hours=24)
    for level in city.warning_levels:
        limit = LEVELS[level]
        positive = int((train_all["y"][before] > limit).sum())
        if older is not None:
            positive += int((older["y"] > limit).sum())
        if positive < 300:  # too few examples to learn from
            print(f"{level}: only {positive} positive rows, no model", flush=True)
            continue
        held_event, held_probability = [], []
        for month in sorted(set(month_all[before])):
            fit = before & (month_all != month)
            ev = (month_morning == month) & (morning["time"] < HOLDOUT_START - pd.Timedelta(hours=24))
            if not ev.any():
                continue
            model = fit_on(fit, limit)
            held_probability.append(model.predict_proba(morning["X"][ev])[:, 1])
            held_event.append(morning["y"][ev] > limit)
        event, probability = np.concatenate(held_event), np.concatenate(held_probability)
        if event.sum() < 50:  # too few bad days left out to set or trust an alarm level
            print(f"{level}: only {int(event.sum())} events to set the alarm level, no model", flush=True)
            continue
        catches = WATCH_CATCHES.get(city.key)
        threshold = (best_threshold(event, probability) if catches is None
                     else catching_threshold(event, probability, catches))
        print(f"{level}: past months, watch {threshold}, share of days bad {event.mean():.3f}", flush=True)
        models[level] = fit_on(before, limit)
        thresholds[level] = threshold

        if level == "severe" and FIRM_CHANCE > threshold:
            firm[level] = FIRM_CHANCE

        ev = morning["time"] >= HOLDOUT_START
        chance = models[level].predict_proba(morning["X"][ev])[:, 1]
        report[level] = {
            "limit": limit, "threshold": threshold,
            "warning_model": scores(morning["y"][ev] > limit, chance >= threshold, morning["yesterday"][ev], limit),
            "repeat_yesterday": scores(morning["y"][ev] > limit, morning["yesterday"][ev] > limit,
                                       morning["yesterday"][ev], limit),
        }
        if level in firm:
            report[level]["firm_threshold"] = firm[level]
            report[level]["firm_warning"] = scores(morning["y"][ev] > limit, chance >= firm[level],
                                                   morning["yesterday"][ev], limit)
            false = (chance >= firm[level]) & (morning["y"][ev] <= limit)
            if false.any():  # how wrong were the false ones?
                report[level]["firm_warning"]["false_still_very_poor_pct"] = round(
                    100 * float(np.mean(morning["y"][ev][false] > LEVELS["very_poor"])), 1)
        print(level, json.dumps(report[level]), flush=True)

    city.models_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(AlertModel(models, thresholds, firm), city.models_dir / "alert_model.joblib")
    payload = {"training_date": date.today().isoformat(), "scored_from": str(HOLDOUT_START.date()),
               "scored_to": str(fb.index[-1].date()),
               "older_training_data": None if older is None else
               [str(past.index[0].date()), str(past.index[-1].date())],
               "levels": report}
    (city.models_dir / "alert_metadata.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
