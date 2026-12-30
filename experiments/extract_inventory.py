"""
Cut the Delhi window out of the HTAP v3.2 PM2.5 emission inventory.

HTAP v3.2 (EDGAR-based; uses REAS for Asia) is published under CC BY 4.0 at
https://zenodo.org/records/17086684.  The member needed is
``annual/edgar_HTAPv32_2020_PM2.5.zip`` inside
``gridmaps_01x01_emissions_PM2.5`` (0.1 degree, tonnes/year per cell).

Usage (needs h5py, which the app itself does not)
-----
python experiments/extract_inventory.py path/to/edgar_HTAPv32_2020_PM2.5.nc
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "backend"))

from core.config import CITY_CONFIG, INVENTORY_PATH  # noqa: E402

GROUPS = {
    "transport": ["5_1_Road_Transport", "5_2_Brake_and_Tyre_wear", "5_4_Other_ground_transport",
                  "2_1_1_Domestic_Aviation_LTO", "2_2_1_International_Aviation_LTO"],
    "industry": ["4_1_Industry", "4_2_Fugitive", "4_3_Solvents"],
    "energy": ["3_Energy"],
    "residential": ["6_Residential"],
    "waste": ["7_Waste"],
    "agriculture": ["8_1_Agricultural_waste_burning", "8_2_Agriculture_livestock", "8_3_Agriculture_crops"],
}


def main(path: str) -> None:
    import h5py

    with h5py.File(path, "r") as nc:
        lat, lon = nc["lat"][:], nc["lon"][:]
        lon = np.where(lon > 180, lon - 360, lon)
        # every 0.1 degree cell that overlaps the city box
        rows = np.flatnonzero((lat + 0.05 > CITY_CONFIG["lat_min"]) & (lat - 0.05 < CITY_CONFIG["lat_max"]))
        cols = np.flatnonzero((lon + 0.05 > CITY_CONFIG["lon_min"]) & (lon - 0.05 < CITY_CONFIG["lon_max"]))
        table = {
            "lat": np.repeat(np.round(lat[rows], 3), len(cols)),
            "lon": np.tile(np.round(lon[cols], 3), len(rows)),
        }
        for group, names in GROUPS.items():
            total = np.zeros((len(rows), len(cols)))
            for name in names:
                data = nc[f"HTAPv3_{name}"][rows.min(): rows.max() + 1, cols.min(): cols.max() + 1]
                total += np.where(np.isfinite(data) & (data < 1e30), data, 0.0)
            table[group] = np.round(total.ravel(), 3)

    INVENTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(table)
    frame.to_csv(INVENTORY_PATH, index=False)
    totals = frame[list(GROUPS)].sum()
    print(f"{len(frame)} cells -> {INVENTORY_PATH}")
    print((totals / totals.sum()).round(3).to_string())
    print("total t/yr:", round(totals.sum()))


if __name__ == "__main__":
    main(sys.argv[1])
