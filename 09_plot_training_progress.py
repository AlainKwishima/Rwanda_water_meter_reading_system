#!/usr/bin/env python3
"""
09_plot_training_progress.py

Plot YOLO training metrics from results.csv so you can visually track how the
model is changing over time.
"""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
RESULTS_CSV = ROOT / "training_runs" / "water_meter_yolov8n" / "results.csv"
OUTPUT_DIR = ROOT / "comparison_outputs"
OUTPUT_FILE = OUTPUT_DIR / "training_progress.png"


def load_rows(path: Path) -> list[dict[str, float]]:
    rows: list[dict[str, float]] = []
    with path.open("r", encoding="utf-8", errors="replace", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            parsed: dict[str, float] = {}
            for key, value in row.items():
                if value is None or value == "":
                    continue
                try:
                    parsed[key] = float(value)
                except ValueError:
                    pass
            rows.append(parsed)
    return rows


def main() -> None:
    if not RESULTS_CSV.exists():
        raise FileNotFoundError(f"results.csv not found: {RESULTS_CSV}")

    rows = load_rows(RESULTS_CSV)
    if not rows:
        raise RuntimeError(f"No rows found in {RESULTS_CSV}")

    epochs = [row["epoch"] for row in rows]

    train_box = [row.get("train/box_loss") for row in rows]
    train_cls = [row.get("train/cls_loss") for row in rows]
    train_dfl = [row.get("train/dfl_loss") for row in rows]
    val_box = [row.get("val/box_loss") for row in rows]
    val_cls = [row.get("val/cls_loss") for row in rows]
    val_dfl = [row.get("val/dfl_loss") for row in rows]
    precision = [row.get("metrics/precision(B)") for row in rows]
    recall = [row.get("metrics/recall(B)") for row in rows]
    map50 = [row.get("metrics/mAP50(B)") for row in rows]
    map5095 = [row.get("metrics/mAP50-95(B)") for row in rows]
    time_spent = [row.get("time") for row in rows]
    lr = [row.get("lr/pg0") for row in rows]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    plt.style.use("seaborn-v0_8-darkgrid")
    fig, axes = plt.subplots(3, 2, figsize=(16, 14), constrained_layout=True)
    fig.suptitle("Rwanda Water Meter YOLO Training Progress", fontsize=18, fontweight="bold")

    ax = axes[0, 0]
    ax.plot(epochs, train_box, label="train box loss", color="#d1495b")
    ax.plot(epochs, train_cls, label="train cls loss", color="#edae49")
    ax.plot(epochs, train_dfl, label="train dfl loss", color="#00798c")
    ax.set_title("Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()

    ax = axes[0, 1]
    ax.plot(epochs, val_box, label="val box loss", color="#d1495b", linestyle="--")
    ax.plot(epochs, val_cls, label="val cls loss", color="#edae49", linestyle="--")
    ax.plot(epochs, val_dfl, label="val dfl loss", color="#00798c", linestyle="--")
    ax.set_title("Validation Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend()

    ax = axes[1, 0]
    ax.plot(epochs, precision, label="precision", color="#2a9d8f")
    ax.plot(epochs, recall, label="recall", color="#e76f51")
    ax.set_title("Precision / Recall")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()

    ax = axes[1, 1]
    ax.plot(epochs, map50, label="mAP50", color="#264653")
    ax.plot(epochs, map5095, label="mAP50-95", color="#6a4c93")
    ax.set_title("Detection Quality")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend()

    ax = axes[2, 0]
    ax.plot(epochs, time_spent, label="cumulative time (s)", color="#457b9d")
    ax.set_title("Training Time")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Seconds")
    ax.legend()

    ax = axes[2, 1]
    ax.plot(epochs, lr, label="learning rate", color="#8d99ae")
    ax.set_title("Learning Rate")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("LR")
    ax.legend()

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_FILE, dpi=200)

    print(f"Saved training progress chart to: {OUTPUT_FILE}")
    print(f"Rows plotted: {len(rows)}")
    print(f"Last epoch: {int(epochs[-1])}")


if __name__ == "__main__":
    main()
