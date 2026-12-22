"""Export trained YOLOv8n weights to NCNN format for Raspberry Pi 4."""

import argparse
from pathlib import Path
from ultralytics import YOLO


def main() -> None:
    parser = argparse.ArgumentParser(description="Export YOLOv8n to NCNN.")
    parser.add_argument("--weights", type=Path, required=True, help="Path to best.pt")
    parser.add_argument("--imgsz", type=int, default=640)
    args = parser.parse_args()

    model = YOLO(str(args.weights))
    exported = model.export(format="ncnn", imgsz=args.imgsz)
    print(f"Exported NCNN model to: {exported}")


if __name__ == "__main__":
    main()
