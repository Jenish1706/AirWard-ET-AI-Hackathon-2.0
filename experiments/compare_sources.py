"""
Season shares from the tracer method, to set beside published Delhi studies
(docs/attribution_check.md).

    python experiments/compare_sources.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend"))

from core.officer import get_officer  # noqa: E402
from forecast.source_signals import TRACERS, excess  # noqa: E402

SEASONS = {"Winter (Nov 2025 - Feb 2026)": ("2025-11-01", "2026-03-01"),
           "Summer (Apr - Jun 2026)": ("2026-04-01", "2026-07-01")}


def main() -> None:
    officer = get_officer("delhi")
    pm25 = officer.data.pm25
    inside = [s for s in pm25.columns if officer.station_in_city[s]]
    local = excess(pm25)
    above = np.column_stack([excess(officer.tracers[k]).to_numpy().ravel() for k in TRACERS])
    split = officer.sources.split(local.to_numpy().ravel(), above, officer.sources.boosters[0])
    split = np.where(np.isfinite(local.to_numpy().ravel())[:, None] & np.isfinite(above), split, np.nan)
    parts = {k: pd.DataFrame(split[:, i].reshape(local.shape), index=pm25.index, columns=pm25.columns)[inside]
             for i, k in enumerate(TRACERS)}

    for season, (start, end) in SEASONS.items():
        rows = (pm25.index >= start) & (pm25.index < end)
        total = float(np.nanmean(pm25.loc[rows, inside].to_numpy()))
        background = float(np.nanmean((pm25 - local).loc[rows, inside].to_numpy()))
        named = {k: float(np.nanmean(parts[k].loc[rows].to_numpy())) for k in TRACERS}
        print(f"{season}: mean PM2.5 {total:.0f}; city-wide background {100 * background / total:.0f}%; "
              f"named sources {100 * sum(named.values()) / total:.0f}%")
        for key, value in named.items():
            print(f"   {key:9s} {100 * value / total:5.1f}% of PM2.5   {100 * value / sum(named.values()):5.1f}% of named")


if __name__ == "__main__":
    main()
