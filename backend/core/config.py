"""Where the data, models and case log live.  Every path can be overridden."""

from os import getenv
from pathlib import Path

_BACKEND_ROOT = Path(__file__).resolve().parent.parent
_REPO_ROOT = _BACKEND_ROOT.parent

DATA_ROOT = _REPO_ROOT / "data"
# Delhi's station readings, weather, fires and mapped sites (experiments/fetch_*.py).
STATION_DIR = Path(getenv("AIRWARD_STATION_DIR", str(DATA_ROOT / "stations")))
MODELS_DIR = Path(getenv("AIRWARD_MODELS_DIR", str(_BACKEND_ROOT / "assets" / "models")))
INVENTORY_PATH = DATA_ROOT / "inventory" / "htap_v3.2_pm25_2020_delhi.csv"
# Inspection cases (local database, not in git).
CASES_DB = Path(getenv("AIRWARD_CASES_DB", str(DATA_ROOT / "cases" / "cases.db")))
# Optional official registry of sources: CSV files with name,kind,lat,lon[,permit_id].
REGISTRY_DIR = DATA_ROOT / "registry"
# Other web origins allowed to call the API (the deployed screen is same-origin).
CORS_ORIGINS = [o.strip() for o in
                getenv("AIRWARD_CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173").split(",")
                if o.strip()]

# Delhi's box, used for distances and the attribution grid.
CITY_CONFIG = {"lat_min": 28.4, "lat_max": 28.9, "lon_min": 76.8, "lon_max": 77.4}
# Map cells of 30 arc-seconds, the usual "1 km" raster.
GRID_RESOLUTION = 1.0 / 120.0
# Roads are sampled every 100 m for distance-to-road; the cap bounds memory.
ROAD_SAMPLE_SPACING_KM = 0.1
ROAD_POINT_CAP = 150_000

# CPCB National AQI breakpoints for 24-h PM2.5 (µg/m³):
# (conc_low, conc_high, aqi_low, aqi_high, category)
NAQI_PM25_BREAKPOINTS = [
    (0.0, 30.0, 0, 50, "Good"),
    (30.0, 60.0, 51, 100, "Satisfactory"),
    (60.0, 90.0, 101, 200, "Moderate"),
    (90.0, 120.0, 201, 300, "Poor"),
    (120.0, 250.0, 301, 400, "Very Poor"),
    (250.0, 380.0, 401, 500, "Severe"),
]
