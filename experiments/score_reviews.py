"""Compare a filled inspection rating sheet with the system's order.

    python experiments/score_reviews.py docs/review/inspection_rating.csv
"""
import sys
from pathlib import Path

import pandas as pd

REVIEW = Path(__file__).resolve().parent.parent / "docs" / "review"


def score(sheet: pd.DataFrame, key: pd.DataFrame) -> dict:
    """Ratings against the system's rank; blank rows are ignored."""
    rating = next(c for c in sheet.columns if c.startswith("worth sending"))
    data = sheet.merge(key, on="item", validate="one_to_one")
    data[rating] = pd.to_numeric(data[rating], errors="coerce")
    data = data.dropna(subset=[rating])
    if data.empty:
        raise ValueError("no ratings filled in")
    if not data[rating].between(1, 5).all():
        raise ValueError("ratings must be from 1 to 5")
    top = data[data["system rank"] <= 2][rating]
    rest = data[data["system rank"] > 2][rating]
    return {"rated": len(data), "mean_rating": round(float(data[rating].mean()), 2),
            "share_rated_4_or_5": round(float((data[rating] >= 4).mean()), 2),
            "mean_rating_system_top_2": round(float(top.mean()), 2),
            "mean_rating_system_others": round(float(rest.mean()), 2)}


if __name__ == "__main__":
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else REVIEW / "inspection_rating.csv"
    result = score(pd.read_csv(path, encoding="utf-8-sig"),
                   pd.read_csv(REVIEW / "inspection_key_do_not_send.csv", encoding="utf-8-sig"))
    for name, value in result.items():
        print(f"{name}: {value}")
