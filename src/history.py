"""Saved checks, kept in a local SQLite file."""
import json
import sqlite3
from contextlib import closing
from pathlib import Path

DB = Path(__file__).resolve().parent.parent / "listingpass.db"


def connect(path=None):
    db = sqlite3.connect(path or DB)
    db.execute(
        "CREATE TABLE IF NOT EXISTS checks ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "created TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
        "listing TEXT NOT NULL, report TEXT NOT NULL)")
    return closing(db)


def save(listing, report, path=None):
    with connect(path) as db, db:
        return db.execute("INSERT INTO checks (listing, report) VALUES (?, ?)",
                          (listing, json.dumps(report))).lastrowid


def recent(limit=20, path=None):
    with connect(path) as db:
        rows = db.execute("SELECT id, created, listing, report FROM checks ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    out = []
    for check_id, created, listing, report in rows:
        data = json.loads(report)
        out.append({"id": check_id, "created": created + "Z", "title": listing.splitlines()[0][:80],
                    "found": data["found"], "needed": data["needed"]})
    return out


def get(check_id, path=None):
    with connect(path) as db:
        row = db.execute("SELECT listing, report FROM checks WHERE id = ?", (check_id,)).fetchone()
    return {"listing": row[0], "report": json.loads(row[1])} if row else None


def clear(path=None):
    with connect(path) as db, db:
        db.execute("DELETE FROM checks")
