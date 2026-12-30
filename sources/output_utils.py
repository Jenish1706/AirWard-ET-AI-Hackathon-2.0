"""Safe, consistent naming helpers for pipeline artifacts."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path

from sources.config import RAW_DIR


def utc_timestamp() -> str:
    """Return a collision-resistant, timezone-explicit timestamp for filenames."""

    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")


def safe_component(value: str) -> str:
    """Convert externally supplied text into one safe filename component."""

    component = re.sub(r"[^A-Za-z0-9_-]+", "-", value.strip()).strip("-_")
    if not component:
        raise ValueError("Filename component must contain letters or numbers.")
    return component.lower()


def raw_output_path(prefix: str, city: str, suffix: str) -> Path:
    """Build a path within ``data/raw`` without allowing path traversal."""

    filename = (
        f"{safe_component(prefix)}_{safe_component(city)}_{utc_timestamp()}{suffix}"
    )
    return RAW_DIR / filename
