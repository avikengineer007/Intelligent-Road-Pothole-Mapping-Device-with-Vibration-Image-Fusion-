"""Unit tests for Module 7 & 8: SQLite storage, exports, and Flask dashboard."""

import json
from src.config import load_config
from src.dashboard import create_app
from src.storage import PotholeDatabase


def test_sqlite_insert_filter_and_export(tmp_path):
    db = PotholeDatabase(tmp_path / "test.db")
    db.insert_event(
        {
            "timestamp": 100.0,
            "latitude": 12.9716,
            "longitude": 77.5946,
            "speed": 8.5,
            "type": "confirmed",
            "confidence": 0.88,
            "severity": "high",
            "image_path": "img1.jpg",
            "poor_fix": False,
        }
    )
    db.insert_event(
        {
            "timestamp": 105.0,
            "latitude": 12.9720,
            "longitude": 77.5950,
            "speed": 9.0,
            "type": "vision_only",
            "confidence": 0.65,
            "severity": "low",
            "image_path": None,
            "poor_fix": True,
        }
    )

    assert len(db.fetch_all()) == 2
    assert len(db.fetch_all(severity="high")) == 1
    assert len(db.fetch_all(event_type="vision_only")) == 1

    csv_path = db.export_csv(tmp_path / "out.csv")
    geojson_path = db.export_geojson(tmp_path / "out.geojson")
    assert csv_path.exists()
    gj = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 2


def test_dashboard_api_returns_potholes_and_segments(tmp_path):
    cfg = load_config("config.yaml")
    cfg["device"]["db_path"] = str(tmp_path / "dash.db")
    cfg["device"]["images_dir"] = str(tmp_path / "images")
    db = PotholeDatabase(cfg["device"]["db_path"])
    db.insert_event(
        {
            "timestamp": 100.0,
            "latitude": 12.9716,
            "longitude": 77.5946,
            "speed": 8.5,
            "type": "confirmed",
            "confidence": 0.88,
            "severity": "medium",
            "image_path": None,
            "poor_fix": False,
        }
    )

    app = create_app(cfg)
    client = app.test_client()
    res = client.get("/api/potholes?severity=medium")
    assert res.status_code == 200
    data = res.get_json()
    assert len(data["potholes"]) == 1
    assert len(data["segments"]) == 1
    assert data["segments"][0]["score"] == 85.0
