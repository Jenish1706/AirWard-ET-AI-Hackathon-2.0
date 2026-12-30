"""
Inspection cases: from a warning to a recorded result, with every step timed.

Response time is measured between the moment a case is raised and the moment
it is assigned, visited and closed.  Times are real clock times (UTC);
``signal_at`` records which forecast raised the case.

``owner`` separates visitors of a public demo: each sees only the cases made in
their own browser session.  A team's own server leaves it empty, so everyone
shares one log.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Callable, Dict, List, Optional

from core.config import CASES_DB

STATUSES = ("open", "assigned", "visited", "closed")
OUTCOMES = ("violation found", "no violation", "could not inspect")
_NEXT = {"open": ("assigned",), "assigned": ("visited",), "visited": ("closed",), "closed": ()}
# A public demo keeps at most this many practice cases, the oldest going first,
# and this many for one visitor, so that one cannot push out everyone else's.
PRACTICE_LIMIT = 500
VISITOR_LIMIT = 40


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class CaseStore:
    def __init__(self, path: Path = CASES_DB, clock: Callable[[], str] = _now) -> None:
        self.path = Path(path)
        self.clock = clock
        with self._connect():
            pass  # fail at startup if the database cannot be written

    @contextmanager
    def _connect(self):
        # checked on every use, so a removed or replaced database is recreated
        self.path.parent.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                db.execute(
                    "CREATE TABLE IF NOT EXISTS cases (id INTEGER PRIMARY KEY AUTOINCREMENT, city TEXT NOT NULL, "
                    "status TEXT NOT NULL, created_at TEXT NOT NULL, signal_at TEXT, site_key TEXT NOT NULL, "
                    "site TEXT NOT NULL, assignee TEXT, outcome TEXT, notes TEXT, assigned_at TEXT, "
                    "visited_at TEXT, closed_at TEXT, owner TEXT NOT NULL DEFAULT '')"
                )
                if "owner" not in {row["name"] for row in db.execute("PRAGMA table_info(cases)")}:
                    db.execute("ALTER TABLE cases ADD COLUMN owner TEXT NOT NULL DEFAULT ''")
                # the database, not a read-then-write, keeps one unfinished case per site
                db.execute(
                    "CREATE UNIQUE INDEX IF NOT EXISTS one_open_case ON cases (owner, city, site_key) "
                    "WHERE status != 'closed'"
                )
                yield db
        finally:
            db.close()

    @staticmethod
    def _row(row: sqlite3.Row) -> Dict:
        out = dict(row)
        out["site"] = json.loads(out["site"])
        del out["owner"]
        return out

    def get(self, case_id: int, owner: str = "") -> Optional[Dict]:
        with self._connect() as db:
            row = db.execute("SELECT * FROM cases WHERE id = ? AND owner = ?", (case_id, owner)).fetchone()
        return self._row(row) if row else None

    def list(self, city: str, owner: str = "") -> List[Dict]:
        """Unfinished cases first, then closed ones, newest first within each."""
        with self._connect() as db:
            rows = db.execute(
                "SELECT * FROM cases WHERE city = ? AND owner = ? ORDER BY status = 'closed', id DESC", (city, owner)
            ).fetchall()
        return [self._row(r) for r in rows]

    def create(self, city: str, site_key: str, site: Dict, signal_at: Optional[str], owner: str = "") -> Dict:
        """Raise a case; an unfinished case for the same site is returned instead."""
        with self._connect() as db:
            db.execute(
                "INSERT OR IGNORE INTO cases (city, status, created_at, signal_at, site_key, site, owner) "
                "VALUES (?, 'open', ?, ?, ?, ?, ?)",
                (city, self.clock(), signal_at, site_key, json.dumps(site), owner),
            )
            row = db.execute(
                "SELECT * FROM cases WHERE owner = ? AND city = ? AND site_key = ? AND status != 'closed'",
                (owner, city, site_key),
            ).fetchone()
            if owner:
                db.execute(
                    "DELETE FROM cases WHERE owner = ? AND id <= "
                    "(SELECT id FROM cases WHERE owner = ? ORDER BY id DESC LIMIT 1 OFFSET ?)",
                    (owner, owner, VISITOR_LIMIT),
                )
                db.execute(
                    "DELETE FROM cases WHERE owner != '' AND id <= "
                    "(SELECT id FROM cases WHERE owner != '' ORDER BY id DESC LIMIT 1 OFFSET ?)", (PRACTICE_LIMIT,)
                )
        return self._row(row)

    def advance(self, case_id: int, status: str, assignee: Optional[str] = None,
                outcome: Optional[str] = None, notes: Optional[str] = None, owner: str = "") -> Dict:
        """Move a case one step on.  Raises ``KeyError`` / ``ValueError``."""
        case = self.get(case_id, owner)
        if case is None:
            raise KeyError(case_id)
        if status not in _NEXT[case["status"]]:
            raise ValueError(f"A case that is {case['status']} cannot become {status}.")
        if status == "assigned" and not (assignee or "").strip():
            raise ValueError("Name the person the case is assigned to.")
        if status == "closed" and outcome not in OUTCOMES:
            raise ValueError(f"Outcome must be one of: {', '.join(OUTCOMES)}.")
        updates = {"status": status, f"{status}_at": self.clock()}
        if assignee:
            updates["assignee"] = assignee.strip()
        if status == "closed":
            updates["outcome"] = outcome
        if notes:
            updates["notes"] = notes
        columns = ", ".join(f"{k} = ?" for k in updates)  # keys are fixed names above
        with self._connect() as db:
            changed = db.execute(
                f"UPDATE cases SET {columns} WHERE id = ? AND status = ?",
                (*updates.values(), case_id, case["status"]),
            ).rowcount
        if not changed:
            raise ValueError("Someone else changed this case. Reload and try again.")
        return self.get(case_id, owner)

    def metrics(self, city: str, owner: str = "") -> Dict:
        cases = self.list(city, owner)

        def hours(field):
            gaps = [
                (datetime.fromisoformat(c[field]) - datetime.fromisoformat(c["created_at"])).total_seconds() / 3600
                for c in cases if c[field]
            ]
            return {"cases": len(gaps), "median_hours": round(median(gaps), 2) if gaps else None}

        return {
            "total": len(cases),
            "by_status": {s: sum(c["status"] == s for c in cases) for s in STATUSES},
            "by_outcome": {o: sum(c["outcome"] == o for c in cases) for o in OUTCOMES},
            "to_assignment": hours("assigned_at"),
            "to_visit": hours("visited_at"),
            "to_closure": hours("closed_at"),
        }
