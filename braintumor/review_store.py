"""SQLite log of slices the demo has processed."""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS reviews (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    scan_id TEXT NOT NULL,
    tumor_pixels INTEGER NOT NULL,
    tumor_fraction REAL NOT NULL,
    estimated_slice_volume_ml REAL NOT NULL,
    spacing_mm REAL NOT NULL,
    thickness_mm REAL NOT NULL,
    probability REAL NOT NULL,
    flagged INTEGER NOT NULL,
    inference_seconds REAL NOT NULL,
    flag_rule TEXT NOT NULL
)
"""


class ReviewStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute(SCHEMA)
        self._conn.commit()

    def insert(self, row: dict) -> int:
        cursor = self._conn.execute(
            """
            INSERT INTO reviews (
                scan_id, tumor_pixels, tumor_fraction, estimated_slice_volume_ml,
                spacing_mm, thickness_mm, probability, flagged, inference_seconds, flag_rule
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["scan_id"],
                int(row["tumor_pixels"]),
                float(row["tumor_fraction"]),
                float(row["estimated_slice_volume_ml"]),
                float(row["spacing_mm"]),
                float(row["thickness_mm"]),
                float(row["probability"]),
                1 if row["flagged"] else 0,
                float(row["inference_seconds"]),
                row["flag_rule"],
            ),
        )
        self._conn.commit()
        return int(cursor.lastrowid)

    def list_rows(self, limit: int = 200) -> list[dict]:
        cursor = self._conn.execute(
            "SELECT * FROM reviews ORDER BY id DESC LIMIT ?",
            (int(limit),),
        )
        rows = []
        for record in cursor.fetchall():
            item = dict(record)
            item["flagged"] = bool(item["flagged"])
            rows.append(item)
        return rows

    def close(self) -> None:
        self._conn.close()
