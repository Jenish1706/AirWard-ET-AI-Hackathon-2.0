"""Write the sheets that outside reviewers fill in (docs/review).

    python experiments/make_review_packs.py
"""
import csv
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from core.officer import get_officer  # noqa: E402
from core.advisory import CATEGORIES, LANGUAGES, _TEXT  # noqa: E402

OUT = ROOT / "docs" / "review"
TIMES = ("2026-11-08T08:00", "2026-11-20T08:00", "2026-12-05T08:00", "2026-12-18T17:00",
         "2026-05-05T18:00", "2026-04-15T08:00", "2026-10-25T17:00", "2026-09-10T08:00")
TOP = 5


def write(path, rows):
    # utf-8-sig so that Excel shows the Indian scripts correctly
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def items(language):
    names, messages, school, hospital, worker = _TEXT[language]
    for category, name in zip(CATEGORIES, names):
        yield f"{category}: name", name
    for category, message in zip(CATEGORIES, messages):
        yield f"{category}: advice", message
    yield "Schools line", school
    yield "Hospitals line", hospital
    yield "Outdoor workers line", worker


def translations():
    english = dict(items("en"))
    for code in LANGUAGES:
        if code == "en":
            continue
        write(OUT / f"translation_{code}.csv",
              [{"item": key, "English": english[key], "translation": text,
                "correct and natural? (yes/no)": "", "suggested wording": ""} for key, text in items(code)])


def inspections():
    officer = get_officer("delhi")
    sheet, key = [], []
    for time in TIMES:
        screen = officer.screen(officer.clamp(time))
        listed = screen["inspections"][:TOP]
        order = list(range(len(listed)))
        random.Random(time).shuffle(order)  # the reviewer must not see the system's order
        for position, i in enumerate(order, 1):
            site, evidence = listed[i], listed[i]["evidence"]
            item = f"{time[5:10]}-{position}"
            if site.get("kind") == "fire":
                why = f"Satellite fire detection {evidence['satellite_date']}, {evidence['fire_power_mw']} MW"
            else:
                why = (f"{site['source']} sign {evidence['source_ugm3']} µg/m³ at {evidence['monitor']}, "
                       f"{evidence['monitor_distance_km']} km away"
                       + (", monitor downwind" if evidence["monitor_is_downwind"] else ""))
            sheet.append({"item": item, "time": time.replace("T", " "), "site": site["name"], "ward": site["ward"],
                          "map": f"https://www.openstreetmap.org/?mlat={site['lat']}&mlon={site['lon']}#map=17/{site['lat']}/{site['lon']}",
                          "evidence shown to the officer": why,
                          "schools and hospitals within 500 m": evidence["schools_hospitals_within_500m"],
                          "worth sending someone? (1 no - 5 certainly)": "", "comment": ""})
            key.append({"item": item, "system rank": site["rank"]})
    write(OUT / "inspection_rating.csv", sheet)
    write(OUT / "inspection_key_do_not_send.csv", key)
    return len(sheet)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    translations()
    print(f"{len(LANGUAGES) - 1} translation sheets, {inspections()} sites to rate, in {OUT}")
