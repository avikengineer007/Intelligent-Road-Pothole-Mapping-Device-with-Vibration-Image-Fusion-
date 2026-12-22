"""Main device runner for Raspberry Pi 4 hardware or laptop simulation."""

import argparse
import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import cv2
import numpy as np

from src.config import load_config
from src.fusion import FusionEngine
from src.localization import deduplicate_events, interpolate_gps
from src.sensors import CameraSensor, GPSSensor, IMUSensor
from src.severity import SeverityScorer
from src.storage import PotholeDatabase
from src.vibration import VibrationDetector, compute_tilt_rotation_matrix
from src.vision import VisionDetector


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Intelligent Road Pothole Mapping Device.")
    parser.add_argument("--config", type=str, default="config.yaml")
    parser.add_argument("--simulate", action="store_true", help="Force simulation mode")
    parser.add_argument("--duration", type=float, default=0.0, help="Run duration in seconds (0=forever)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logging.basicConfig(
        level=getattr(logging, cfg["device"].get("log_level", "INFO")),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    logger = logging.getLogger("run_device")

    simulate = args.simulate or (cfg["device"].get("mode", "simulate") == "simulate")
    images_dir = Path(cfg["device"]["images_dir"])
    images_dir.mkdir(parents=True, exist_ok=True)

    cam = CameraSensor(cfg["sensors"]["camera"], simulate=simulate)
    imu = IMUSensor(cfg["sensors"]["imu"], simulate=simulate)
    gps = GPSSensor(cfg["sensors"]["gps"], simulate=simulate)

    cam.start()
    imu.start()
    gps.start()

    # Wait briefly for IMU calibration samples
    cal_n = int(cfg["sensors"]["imu"].get("calibration_samples", 100))
    time.sleep(1.5)
    cal_samples = imu.buffer.get_latest(cal_n)
    rot_matrix = compute_tilt_rotation_matrix(cal_samples) if cal_samples else np.eye(3)
    logger.info("IMU tilt calibration complete (%d samples).", len(cal_samples))

    vib_det = VibrationDetector(cfg["vibration"], cfg["sensors"]["imu"]["sample_rate_hz"])
    vis_det = VisionDetector(cfg["vision"], cfg["sensors"]["camera"], simulate=simulate)
    fusion = FusionEngine(cfg["fusion"])
    scorer = SeverityScorer(cfg["severity"])
    db = PotholeDatabase(cfg["device"]["db_path"])

    t_start = time.monotonic()
    pending_records = []

    try:
        while True:
            if args.duration > 0 and (time.monotonic() - t_start) >= args.duration:
                break

            latest_gps = gps.buffer.get_latest(1)
            speed_mps = latest_gps[0].speed_mps if latest_gps else 0.0

            frames = cam.buffer.get_latest(1)
            vision_dets = []
            latest_frame = None
            if frames:
                latest_frame = frames[0]
                vision_dets = vis_det.detect(
                    latest_frame.frame, latest_frame.timestamp, latest_frame.frame_id
                )

            imu_window = imu.buffer.get_latest(int(cfg["sensors"]["imu"]["sample_rate_hz"]))
            vib_events = vib_det.detect(imu_window, rot_matrix, speed_mps)

            fused_events = fusion.fuse(vision_dets, vib_events, speed_mps)
            gps_history = gps.buffer.get_all()

            for fev in fused_events:
                loc = interpolate_gps(gps_history, fev.timestamp, fev.distance_m)
                if loc is None:
                    continue
                img_path = None
                if fev.vision is not None and latest_frame is not None:
                    img_file = images_dir / f"pothole_{int(fev.timestamp * 1000)}.jpg"
                    cv2.imwrite(str(img_file), latest_frame.frame)
                    img_path = str(img_file)

                rec = {
                    "timestamp": fev.timestamp,
                    "latitude": loc.latitude,
                    "longitude": loc.longitude,
                    "speed": loc.speed_mps,
                    "type": fev.event_type,
                    "confidence": fev.confidence,
                    "severity": scorer.score(fev),
                    "image_path": img_path,
                    "poor_fix": loc.poor_fix,
                }
                pending_records.append(rec)

            if len(pending_records) >= 5:
                deduped = deduplicate_events(
                    pending_records, radius_m=float(cfg["localization"]["dedup_radius_m"])
                )
                for r in deduped:
                    db.insert_event(r)
                pending_records.clear()

            time.sleep(0.2)
    except KeyboardInterrupt:
        logger.info("Stopping device...")
    finally:
        if pending_records:
            for r in deduplicate_events(
                pending_records, radius_m=float(cfg["localization"]["dedup_radius_m"])
            ):
                db.insert_event(r)
        cam.stop()
        imu.stop()
        gps.stop()


if __name__ == "__main__":
    main()
