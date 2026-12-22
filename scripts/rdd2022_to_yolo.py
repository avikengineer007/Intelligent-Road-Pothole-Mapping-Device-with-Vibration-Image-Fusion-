"""Convert RDD2022 Pascal VOC XML annotations (class D40: pothole) to YOLO format."""

import argparse
from pathlib import Path
import shutil
import xml.etree.ElementTree as ET


def convert_xml_to_yolo(xml_path: Path, target_class: str = "D40") -> list[str]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    size = root.find("size")
    if size is None:
        return []
    w = float(size.findtext("width", "0"))
    h = float(size.findtext("height", "0"))
    if w <= 0 or h <= 0:
        return []

    lines: list[str] = []
    for obj in root.findall("object"):
        name = (obj.findtext("name") or "").strip()
        if name != target_class:
            continue
        bnd = obj.find("bndbox")
        if bnd is None:
            continue
        xmin = float(bnd.findtext("xmin", "0"))
        ymin = float(bnd.findtext("ymin", "0"))
        xmax = float(bnd.findtext("xmax", "0"))
        ymax = float(bnd.findtext("ymax", "0"))
        xc = ((xmin + xmax) / 2.0) / w
        yc = ((ymin + ymax) / 2.0) / h
        bw = max(0.0, (xmax - xmin) / w)
        bh = max(0.0, (ymax - ymin) / h)
        lines.append(f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert RDD2022 D40 annotations to YOLO.")
    parser.add_argument("--rdd-dir", type=Path, required=True, help="Path to RDD2022 split dir")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output YOLO dataset dir")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    args = parser.parse_args()

    xml_files = sorted(args.rdd_dir.rglob("*.xml"))
    split_idx = int(len(xml_files) * (1.0 - args.val_ratio))

    for idx, xml_path in enumerate(xml_files):
        subset = "train" if idx < split_idx else "val"
        img_out = args.out_dir / "images" / subset
        lbl_out = args.out_dir / "labels" / subset
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        stem = xml_path.stem
        img_candidates = list(xml_path.parent.parent.glob(f"images/{stem}.*"))
        if not img_candidates:
            continue
        img_path = img_candidates[0]
        yolo_lines = convert_xml_to_yolo(xml_path)
        shutil.copy2(img_path, img_out / img_path.name)
        (lbl_out / f"{stem}.txt").write_text("\n".join(yolo_lines), encoding="utf-8")

    yaml_text = (
        f"path: {args.out_dir.resolve()}\n"
        "train: images/train\n"
        "val: images/val\n"
        "names:\n"
        "  0: pothole\n"
    )
    (args.out_dir / "data.yaml").write_text(yaml_text, encoding="utf-8")
    print(f"Converted {len(xml_files)} annotations to {args.out_dir}")


if __name__ == "__main__":
    main()
