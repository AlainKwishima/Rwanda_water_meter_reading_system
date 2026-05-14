#!/usr/bin/env python3
"""
07_resume_training.py

Resume the latest YOLO training run from its saved last.pt checkpoint.
"""

from __future__ import annotations

from pathlib import Path

from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
LAST_PT = ROOT / "training_runs" / "water_meter_yolov8n" / "weights" / "last.pt"


def main() -> None:
    if not LAST_PT.exists():
        raise FileNotFoundError(f"Checkpoint not found: {LAST_PT}")

    print("Resuming training from:")
    print(f"  {LAST_PT}")

    model = YOLO(str(LAST_PT))
    model.train(resume=True)


if __name__ == "__main__":
    main()
