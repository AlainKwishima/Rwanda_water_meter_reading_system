#!/usr/bin/env python3
"""
10_finalize_training.py

Run a short final continuation from the latest checkpoint into a fresh output
folder so the last save step is isolated from the original run directory.
"""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
LAST_PT = ROOT / "training_runs" / "water_meter_yolov8n" / "weights" / "last.pt"
DATA_YAML = ROOT / "dataset" / "data.yaml"


def main() -> None:
    if not LAST_PT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {LAST_PT}")
    if not DATA_YAML.exists():
        raise FileNotFoundError(f"data.yaml not found: {DATA_YAML}")

    print("Starting final continuation from:")
    print(f"  {LAST_PT}")
    print("Output folder:")
    print("  training_runs/water_meter_yolov8n_final")

    model = YOLO(str(LAST_PT))
    model.train(
        data=str(DATA_YAML),
        epochs=1,
        imgsz=640,
        batch=8,
        project=str(ROOT / "training_runs"),
        name="water_meter_yolov8n_final",
        exist_ok=True,
    )


if __name__ == "__main__":
    main()
