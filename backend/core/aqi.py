"""PM2.5 concentration -> CPCB National AQI sub-index and category."""

from typing import Tuple

from core.config import NAQI_PM25_BREAKPOINTS


def pm25_to_aqi(pm25: float) -> Tuple[int, str]:
    """Linear interpolation within CPCB PM2.5 breakpoints; 500 caps 'Severe'.

    Breakpoint ranges are contiguous, so every non-negative concentration maps
    to exactly one category (the old lookup returned 'Unknown' for e.g. 50.5).
    """
    value = max(0.0, float(pm25))
    for c_lo, c_hi, i_lo, i_hi, category in NAQI_PM25_BREAKPOINTS:
        if value <= c_hi:
            aqi = i_lo + (i_hi - i_lo) * (value - c_lo) / (c_hi - c_lo)
            return int(round(aqi)), category
    return 500, NAQI_PM25_BREAKPOINTS[-1][4]


def aqi_category(pm25: float) -> str:
    return pm25_to_aqi(pm25)[1]
