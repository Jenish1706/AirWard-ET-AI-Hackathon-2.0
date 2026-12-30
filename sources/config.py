"""Settings shared by the download helpers.  None of the sources needs a key."""

from pathlib import Path

# ==========================================================
# City Bounding Boxes
# south, west, north, east
# ==========================================================

CITY_BBOX = {
    "delhi": (28.40, 76.84, 28.88, 77.35),
    "kolkata": (22.40, 88.20, 22.72, 88.50),
    "mumbai": (18.89, 72.77, 19.28, 72.99),
    "bengaluru": (12.83, 77.45, 13.14, 77.75),
    "chennai": (12.90, 80.10, 13.23, 80.35),
}

# ==========================================================
# City Coordinates
# ==========================================================

CITY_POINT = {
    "delhi": (28.6139, 77.2090),
    "kolkata": (22.5726, 88.3639),
    "mumbai": (19.0760, 72.8777),
    "bengaluru": (12.9716, 77.5946),
    "chennai": (13.0827, 80.2707),
}

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where the stand-alone download commands write (not in git).
RAW_DIR = PROJECT_ROOT / "data" / "raw"

# ==========================================================
# Networking
# ==========================================================

# Connect quickly to unreachable hosts, while allowing normal API responses time
# to stream.  Each source uses this explicit (connect, read) tuple.
HTTP_TIMEOUT = (10.0, 30.0)

USER_AGENT = (
    "airward-data/1.0 "
    "(Python Requests)"
)
