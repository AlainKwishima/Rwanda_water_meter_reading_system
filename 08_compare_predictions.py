#!/usr/bin/env python3
"""
08_compare_predictions.py

Create side-by-side comparison images that show:
- ground-truth labels on the left
- model predictions on the right

This helps you visually inspect how close the model outputs are to the real
annotations from the test split.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable

import cv2


ROOT = Path(__file__).resolve().parent
TEST_IMAGES_DIR = ROOT / "dataset" / "images" / "test"
GT_LABELS_DIR = ROOT / "dataset" / "labels" / "test"
PRED_LABELS_DIR = ROOT / "prediction_outputs" / "test_predictions" / "labels"
OUTPUT_DIR = ROOT / "comparison_outputs" / "pred_vs_gt"

CLASS_NAMES = [
    "meter",
    "window",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "unknown",
]

GT_COLOR = (0, 200, 0)
PRED_COLOR = (0, 0, 255)
TEXT_COLOR = (255, 255, 255)
HEADER_BG = (40, 40, 40)
FONT = cv2.FONT_HERSHEY_SIMPLEX

VALID_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(folder: Path) -> Iterable[Path]:
    for path in sorted(folder.iterdir()):
        if path.is_file() and path.suffix.lower() in VALID_IMAGE_EXTS:
            yield path


def load_yolo_boxes(label_path: Path, width: int, height: int) -> list[tuple[int, float, float, float, float, float | None]]:
    if not label_path.exists():
        return []

    boxes = []
    for raw in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        raw = raw.strip()
        if not raw:
            continue
        parts = raw.split()
        if len(parts) not in (5, 6):
            continue
        cls = int(float(parts[0]))
        x_center = float(parts[1]) * width
        y_center = float(parts[2]) * height
        box_w = float(parts[3]) * width
        box_h = float(parts[4]) * height
        conf = float(parts[5]) if len(parts) == 6 else None
        boxes.append((cls, x_center, y_center, box_w, box_h, conf))
    return boxes


def draw_boxes(image, boxes, color, title: str):
    canvas = image.copy()
    h, w = canvas.shape[:2]

    cv2.rectangle(canvas, (0, 0), (w, 36), HEADER_BG, -1)
    cv2.putText(canvas, title, (10, 24), FONT, 0.7, TEXT_COLOR, 2, cv2.LINE_AA)

    for cls, x_center, y_center, box_w, box_h, conf in boxes:
        x1 = max(0, int(round(x_center - box_w / 2)))
        y1 = max(0, int(round(y_center - box_h / 2)))
        x2 = min(w - 1, int(round(x_center + box_w / 2)))
        y2 = min(h - 1, int(round(y_center + box_h / 2)))

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = CLASS_NAMES[cls] if 0 <= cls < len(CLASS_NAMES) else str(cls)
        if conf is not None:
            label = f"{label} {conf:.2f}"

        text_y = max(40, y1 - 6)
        cv2.putText(canvas, label, (x1, text_y), FONT, 0.5, color, 2, cv2.LINE_AA)

    return canvas


def build_side_by_side(image, gt_boxes, pred_boxes):
    gt = draw_boxes(image, gt_boxes, GT_COLOR, "Ground Truth")
    pred = draw_boxes(image, pred_boxes, PRED_COLOR, "Prediction")

    if gt.shape[0] != pred.shape[0]:
        target_h = max(gt.shape[0], pred.shape[0])
        gt = cv2.resize(gt, (gt.shape[1], target_h), interpolation=cv2.INTER_LINEAR)
        pred = cv2.resize(pred, (pred.shape[1], target_h), interpolation=cv2.INTER_LINEAR)

    return cv2.hconcat([gt, pred])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare predicted boxes against ground truth labels.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max number of images to process (0 = all)")
    args = parser.parse_args()

    if not TEST_IMAGES_DIR.exists():
        raise FileNotFoundError(f"Test images directory not found: {TEST_IMAGES_DIR}")
    if not GT_LABELS_DIR.exists():
        raise FileNotFoundError(f"Ground-truth labels directory not found: {GT_LABELS_DIR}")
    if not PRED_LABELS_DIR.exists():
        raise FileNotFoundError(f"Prediction labels directory not found: {PRED_LABELS_DIR}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    images = list(iter_images(TEST_IMAGES_DIR))
    if args.limit and args.limit > 0:
        images = images[: args.limit]

    print("========== PREDICTION VS GROUND TRUTH ==========")
    print(f"Test images:     {TEST_IMAGES_DIR}")
    print(f"GT labels:       {GT_LABELS_DIR}")
    print(f"Pred labels:     {PRED_LABELS_DIR}")
    print(f"Output folder:   {OUTPUT_DIR}")
    print(f"Images to build: {len(images)}")
    print()

    written = 0
    for image_path in images:
        image = cv2.imread(str(image_path))
        if image is None:
            print(f"Skipping unreadable image: {image_path.name}")
            continue

        h, w = image.shape[:2]
        stem = image_path.stem
        gt_boxes = load_yolo_boxes(GT_LABELS_DIR / f"{stem}.txt", w, h)
        pred_boxes = load_yolo_boxes(PRED_LABELS_DIR / f"{stem}.txt", w, h)

        comparison = build_side_by_side(image, gt_boxes, pred_boxes)
        out_path = OUTPUT_DIR / f"{stem}_compare.jpg"
        cv2.imwrite(str(out_path), comparison)
        written += 1

        print(
            f"{image_path.name}: GT {len(gt_boxes)} box(es), "
            f"Pred {len(pred_boxes)} box(es) -> {out_path.name}"
        )

    print()
    print(f"Done. Wrote {written} comparison image(s) to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
