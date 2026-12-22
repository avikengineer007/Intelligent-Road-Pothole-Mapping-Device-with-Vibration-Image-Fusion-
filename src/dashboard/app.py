"""Flask dashboard for pothole map visualization and road condition scoring."""

from pathlib import Path
from typing import Any, Dict, List
from flask import Flask, jsonify, render_template, request, send_from_directory

from src.localization.geo import haversine_distance_m
from src.storage.db import PotholeDatabase


def compute_segment_scores(
    events: List[Dict[str, Any]], segment_length_m: float = 100.0
) -> List[Dict[str, Any]]:
    """Group ordered events into road segments and compute a 0-100 condition score."""
    if not events:
        return []
    ordered = sorted(events, key=lambda e: e["timestamp"])
    weights = {"low": 5.0, "medium": 15.0, "high": 30.0}

    segments: List[Dict[str, Any]] = []
    seg_start = ordered[0]
    seg_events: List[Dict[str, Any]] = []

    for ev in ordered:
        dist = haversine_distance_m(
            seg_start["latitude"], seg_start["longitude"], ev["latitude"], ev["longitude"]
        )
        if dist > segment_length_m and seg_events:
            penalty = sum(weights.get(x["severity"], 5.0) for x in seg_events)
            segments.append(
                {
                    "start_lat": seg_start["latitude"],
                    "start_lon": seg_start["longitude"],
                    "count": len(seg_events),
                    "score": max(0.0, 100.0 - penalty),
                }
            )
            seg_start = ev
            seg_events = [ev]
        else:
            seg_events.append(ev)

    if seg_events:
        penalty = sum(weights.get(x["severity"], 5.0) for x in seg_events)
        segments.append(
            {
                "start_lat": seg_start["latitude"],
                "start_lon": seg_start["longitude"],
                "count": len(seg_events),
                "score": max(0.0, 100.0 - penalty),
            }
        )
    return segments


def create_app(cfg: Dict[str, Any]) -> Flask:
    app = Flask(__name__, template_folder="templates")
    db = PotholeDatabase(cfg["device"]["db_path"])
    images_dir = Path(cfg["device"]["images_dir"]).resolve()
    seg_len = float(cfg["localization"].get("segment_length_m", 100.0))

    @app.route("/")
    def index():
        return render_template("index.html")

    @app.route("/api/potholes")
    def api_potholes():
        severity = request.args.get("severity") or None
        ev_type = request.args.get("type") or None
        rows = db.fetch_all(severity=severity, event_type=ev_type)
        return jsonify({"potholes": rows, "segments": compute_segment_scores(rows, seg_len)})

    @app.route("/images/<path:filename>")
    def serve_image(filename: str):
        return send_from_directory(images_dir, filename)

    return app
