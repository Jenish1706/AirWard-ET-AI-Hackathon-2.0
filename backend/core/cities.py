"""
The cities the platform covers.  Adding one means adding a profile here and
running the fetch and training scripts with ``--city``.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

from core.config import MODELS_DIR, STATION_DIR

_DATA = STATION_DIR.parent


@dataclass(frozen=True)
class City:
    key: str
    name: str
    bbox: Tuple[float, float, float, float]  # south, west, north, east
    centre: Tuple[float, float]
    station_dir: Path
    osm_dir: Path
    wards_path: Path
    models_dir: Path
    ward_name_property: str
    ward_number_property: str
    # PM2.5 levels worth warning about here (keys of forecast.alerts.LEVELS)
    warning_levels: Tuple[str, ...] = ("very_poor", "severe")

    @property
    def station_model(self) -> Path:
        return self.models_dir / "lgbm_station.joblib"

    @property
    def station_meta(self) -> Path:
        return self.models_dir / "station_metadata.json"

    @property
    def source_model(self) -> Path:
        return self.models_dir / "source_model.json"

    def is_ready(self) -> bool:
        return (self.station_dir / "pm25_hourly.csv.gz").exists() and self.station_model.exists()

    def missing_files(self) -> List[str]:
        """Files the screen needs that are not there (names only)."""
        needed = [self.station_dir / "pm25_hourly.csv.gz", self.station_dir / "stations.csv",
                  self.station_dir / "enforcement_sites.csv", self.wards_path, self.station_model, self.station_meta,
                  self.source_model, self.models_dir / "alert_model.joblib", self.models_dir / "alert_metadata.json"]
        missing = [path.name for path in needed if not path.exists()]
        missing += [f"osm_{layer}_{self.key}*.csv" for layer in ("roads", "schools", "hospitals")
                    if not any(self.osm_dir.glob(f"osm_{layer}_{self.key}*.csv"))]
        return missing


CITIES: Dict[str, City] = {
    "delhi": City(
        key="delhi", name="Delhi", bbox=(28.40, 76.80, 28.90, 77.40), centre=(28.6139, 77.2090),
        station_dir=STATION_DIR, osm_dir=_DATA / "cities" / "delhi", wards_path=_DATA / "geo" / "delhi_wards.geojson",
        models_dir=MODELS_DIR, ward_name_property="Ward_Name", ward_number_property="Ward_No",
    ),
    "mumbai": City(
        key="mumbai", name="Mumbai", bbox=(18.89, 72.77, 19.30, 73.00), centre=(19.0760, 72.8777),
        station_dir=_DATA / "cities" / "mumbai", osm_dir=_DATA / "cities" / "mumbai",
        wards_path=_DATA / "geo" / "mumbai_wards.geojson", models_dir=MODELS_DIR / "mumbai",
        ward_name_property="name", ward_number_property="name", warning_levels=("poor",),
    ),
}
DEFAULT_CITY = "delhi"


def get_city(key: str) -> City:
    return CITIES[key]
