"""Evaluate vision_only, vibration_only, and fusion (Precision, Recall, F1, Location Error)."""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

from src.localization.geo import haversine_distance_m


def evaluate_predictions(
    preds: List[Dict],
    ground_truth: List[Dict],
    match_radius_m: float = 5.0,
) -> Dict[str, float]:
    matched_gt = set()
    tp = 0
    errors_m: List[float] = []

    for p in preds:
        best_idx = None
        best_dist = match_radius_m + 1.0
        for idx, gt in enumerate(ground_truth):
            if idx in matched_gt:
                continue
            d = haversine_distance_m(p["latitude"], p["longitude"], gt["latitude"], gt["longitude"])
            if d <= match_radius_m and d < best_dist:
                best_dist = d
                best_idx = idx
        if best_idx is not None:
            matched_gt.add(best_idx)
            tp += 1
            errors_m.append(best_dist)

    fp = len(preds) - tp
    fn = len(ground_truth) - tp
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    mean_err = sum(errors_m) / len(errors_m) if errors_m else 0.0

    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_location_error_m": mean_err,
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate pothole detection modes.")
    parser.add_argument("--gt", type=Path, required=True, help="Ground-truth JSON list")
    parser.add_argument("--pred", type=Path, required=True, help="Predictions JSON list")
    parser.add_argument("--radius", type=float, default=5.0)
    args = parser.parse_args()

    gt = json.loads(args.gt.read_text(encoding="utf-8"))
    preds = json.loads(args.pred.read_text(encoding="utf-8"))

    for mode in ("vision_only", "vibration_only", "confirmed"):
        subset = [p for p in preds if p.get("type") == mode]
        metrics = evaluate_predictions(subset, gt, match_radius_m=args.radius)
        print(f"[{mode}] {metrics}")

    all_metrics = evaluate_predictions(preds, gt, match_radius_m=args.radius)
    print(f"[fusion_all] {all_metrics}")


if __name__ == "__main__":
    main()
