#!/usr/bin/env python3
"""
06_train_overnight.py

Resilient training launcher for overnight runs.

What it does:
- checks required dependencies
- installs missing packages when possible
- prepares the dataset if needed
- starts YOLO training
- watches for common recoverable failures
- repairs the environment and retries

This is intended to reduce the chance that an overnight run dies on a
simple missing dependency or a corrupt checkpoint download.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parent
RAW_DATASET = ROOT / "raw_dataset" / "raw_dataset"
DATASET_DIR = ROOT / "dataset"
TRAINING_ROOT = ROOT / "training_runs"
TRAIN_SCRIPT = ROOT / "03_train.py"
PREP_SCRIPT = ROOT / "scripts" / "02_prepare_dataset.py"
WEIGHTS_CACHE = ROOT / "yolov8n.pt"

REQUIRED_PACKAGES = {
    "ultralytics": "ultralytics",
    "cv2": "opencv-python",
    "PySide6": "PySide6",
    "polars": "polars",
}

MISSING_MODULE_RE = re.compile(r"No module named ['\"]([^'\"]+)['\"]")
REQUIREMENTS_RE = re.compile(r"ERROR: (?:THESE PACKAGES DO NOT MATCH|.*hashes from the requirements file)")
CORRUPT_WEIGHT_RE = re.compile(r"PytorchStreamReader failed reading zip archive")
FILE_NOT_FOUND_RE = re.compile(r"FileNotFoundError: (.+)")


@dataclass
class RunResult:
    code: int
    stdout: str
    stderr: str


def run_command(args: list[str], *, cwd: Path | None = None) -> RunResult:
    proc = subprocess.run(
        args,
        cwd=str(cwd) if cwd else None,
        text=True,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    return RunResult(proc.returncode, proc.stdout, proc.stderr)


def pip_install(packages: Iterable[str]) -> RunResult:
    args = [
        sys.executable,
        "-m",
        "pip",
        "install",
        "--no-cache-dir",
        "--disable-pip-version-check",
        "--index-url",
        "https://pypi.org/simple",
        *packages,
    ]
    return run_command(args, cwd=ROOT)


def ensure_package(import_name: str, pip_name: str) -> bool:
    if importlib.util.find_spec(import_name) is not None:
        return True

    result = pip_install([pip_name])
    print(result.stdout)
    print(result.stderr, file=sys.stderr)
    return importlib.util.find_spec(import_name) is not None


def preflight_dependencies() -> None:
    missing = []
    for import_name, pip_name in REQUIRED_PACKAGES.items():
        if importlib.util.find_spec(import_name) is None:
            missing.append((import_name, pip_name))

    if not missing:
        return

    print("Missing dependencies detected:")
    for import_name, pip_name in missing:
        print(f"  - {import_name} -> {pip_name}")

    for import_name, pip_name in missing:
        if not ensure_package(import_name, pip_name):
            raise RuntimeError(f"Unable to install required dependency: {pip_name}")


def prepare_dataset_if_needed() -> None:
    data_yaml = DATASET_DIR / "data.yaml"
    if data_yaml.exists():
        return

    if not RAW_DATASET.exists():
        raise FileNotFoundError(f"Raw dataset not found: {RAW_DATASET}")

    print("Preparing dataset from raw_dataset/raw_dataset ...")
    result = run_command(
        [sys.executable, str(PREP_SCRIPT), str(RAW_DATASET), str(DATASET_DIR)],
        cwd=ROOT,
    )
    print(result.stdout)
    print(result.stderr, file=sys.stderr)
    if result.code != 0:
        raise RuntimeError("Dataset preparation failed during preflight")


def parse_missing_modules(text: str) -> list[str]:
    found = MISSING_MODULE_RE.findall(text)
    if found:
        return sorted(set(found))
    return []


def repair_known_failure(stdout: str, stderr: str) -> bool:
    combined = f"{stdout}\n{stderr}"

    missing_modules = parse_missing_modules(combined)
    if missing_modules:
        print("Repairing missing modules:", ", ".join(missing_modules))
        repaired_any = False
        for module in missing_modules:
            pip_name = REQUIRED_PACKAGES.get(module, module)
            if module == "yaml":
                pip_name = "PyYAML"
            if ensure_package(module, pip_name):
                repaired_any = True
        return repaired_any

    if REQUIREMENTS_RE.search(combined):
        # A retry with no cache often clears bad wheel metadata problems.
        print("Repairing pip cache / wheel mismatch issues by reinstalling known deps.")
        for import_name, pip_name in REQUIRED_PACKAGES.items():
            ensure_package(import_name, pip_name)
        return True

    if CORRUPT_WEIGHT_RE.search(combined):
        print("Repairing corrupt checkpoint download by removing local weight cache.")
        if WEIGHTS_CACHE.exists():
            try:
                WEIGHTS_CACHE.unlink()
            except OSError:
                pass
        return True

    if "data.yaml not found" in combined.lower():
        print("Repairing missing dataset by preparing it again.")
        prepare_dataset_if_needed()
        return True

    return False


def launch_training() -> RunResult:
    args = [
        sys.executable,
        str(TRAIN_SCRIPT),
        "--data",
        str(DATASET_DIR / "data.yaml"),
        "--model",
        "yolov8n.pt",
        "--epochs",
        "100",
        "--imgsz",
        "640",
        "--batch",
        "8",
        "--project",
        str(TRAINING_ROOT),
        "--name",
        "water_meter_yolov8n",
    ]
    return run_command(args, cwd=ROOT)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run resilient overnight YOLO training.")
    parser.add_argument("--max-retries", type=int, default=20)
    parser.add_argument("--retry-sleep", type=int, default=30)
    args = parser.parse_args()

    preflight_dependencies()
    prepare_dataset_if_needed()

    attempt = 0
    while attempt <= args.max_retries:
        attempt += 1
        print(f"\n=== Training attempt {attempt} ===")
        result = launch_training()

        print(result.stdout)
        print(result.stderr, file=sys.stderr)

        if result.code == 0:
            print("Training completed successfully.")
            return

        print(f"Training failed with exit code {result.code}. Analyzing...")
        if not repair_known_failure(result.stdout, result.stderr):
            raise RuntimeError(
                "Training failed with a non-recoverable error. "
                "See logs above for details."
            )

        if attempt <= args.max_retries:
            print(f"Retrying in {args.retry_sleep} seconds...")
            time.sleep(args.retry_sleep)

    raise RuntimeError("Reached maximum retry count without a successful training run.")


if __name__ == "__main__":
    main()
