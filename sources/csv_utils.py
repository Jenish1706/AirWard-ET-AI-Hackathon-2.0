"""
Shared CSV writer.

Handles rows with slightly different keys (e.g. OSM elements have
inconsistent tag sets) without crashing by taking the union of all
keys seen, preserving first-seen order.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


def _csv_value(value: Any) -> Any:
    """Serialize nested values deterministically instead of using Python repr."""

    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, ensure_ascii=False, sort_keys=True)
    return value


def write_csv(rows: Sequence[Mapping[str, Any]], path: str | Path) -> str:
    """
    Write a list of dictionaries to a CSV file.

    Parameters
    ----------
    rows : list[dict]
        List of dictionaries to write.

    path : str | Path
        Output CSV path.

    Returns
    -------
    str
        Path to the saved CSV file.
    """

    path = Path(path)

    path.parent.mkdir(parents=True, exist_ok=True)

    if not rows:
        path.write_text("", encoding="utf-8")
        return str(path)

    fieldnames = []
    seen = set()

    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=fieldnames,
            extrasaction="ignore",
        )

        writer.writeheader()
        writer.writerows(
            {
                key: _csv_value(value)
                for key, value in row.items()
            }
            for row in rows
        )

    return str(path)
