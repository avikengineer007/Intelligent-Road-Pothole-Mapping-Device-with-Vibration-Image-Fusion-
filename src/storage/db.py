"""SQLite storage and CSV / GeoJSON export for pothole detections."""

import csv
import json
from pathlib import Path
import sqlite3
from typing import Any, Dict, List, Optional


class PotholeDatabase:
    """SQLite persistence layer for pothole events."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS potholes (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL NOT NULL,
                    latitude REAL NOT NULL,
                    longitude REAL NOT NULL,
                    speed REAL NOT NULL,
                    type TEXT NOT NULL,
                    confidence REAL NOT NULL,
                    severity TEXT NOT NULL,
                    image_path TEXT,
                    poor_fix INTEGER DEFAULT 0
                )
                """
            )
            conn.commit()

    def insert_event(self, record: Dict[str, Any]) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO potholes (
                    timestamp, latitude, longitude, speed, type,
                    confidence, severity, image_path, poor_fix
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    float(record["timestamp"]),
                    float(record["latitude"]),
                    float(record["longitude"]),
                    float(record["speed"]),
                    str(record["type"]),
                    float(record["confidence"]),
                    str(record["severity"]),
                    record.get("image_path"),
                    int(bool(record.get("poor_fix", False))),
                ),
            )
            conn.commit()
            return int(cur.lastrowid)

    def fetch_all(
        self,
        severity: Optional[str] = None,
        event_type: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM potholes WHERE 1=1"
        params: List[Any] = []
        if severity:
            query += " AND severity = ?"
            params.append(severity)
        if event_type:
            query += " AND type = ?"
            params.append(event_type)
        query += " ORDER BY timestamp DESC"
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    def export_csv(self, out_path: str | Path) -> Path:
        rows = self.fetch_all()
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "id",
            "timestamp",
            "latitude",
            "longitude",
            "speed",
            "type",
            "confidence",
            "severity",
            "image_path",
            "poor_fix",
        ]
        with out.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        return out

    def export_geojson(self, out_path: str | Path) -> Path:
        rows = self.fetch_all()
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        features = []
        for r in rows:
            features.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "Point",
                        "coordinates": [r["longitude"], r["latitude"]],
                    },
                    "properties": {
                        "id": r["id"],
                        "timestamp": r["timestamp"],
                        "speed": r["speed"],
                        "type": r["type"],
                        "confidence": r["confidence"],
                        "severity": r["severity"],
                        "image_path": r["image_path"],
                        "poor_fix": bool(r["poor_fix"]),
                    },
                }
            )
        fc = {"type": "FeatureCollection", "features": features}
        out.write_text(json.dumps(fc, indent=2), encoding="utf-8")
        return out
