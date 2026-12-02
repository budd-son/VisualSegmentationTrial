"""Generate deterministic shot-level baselines for every annotated film."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io_util import save_scenes

DATA_DIR = PROJECT_ROOT / "data"
SHOTS_DIR = DATA_DIR / "shots"
GT_DIR = DATA_DIR / "ground_truth"


def load_shots(path: Path):
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    import csv
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"start_time", "end_time"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Expected columns {sorted(required)} in {path}")
        shots = [
            (float(row["start_time"]), float(row["end_time"]))
            for row in reader
        ]

    if not shots:
        raise ValueError(f"No shot intervals in {path}")
    for index, (start, end) in enumerate(shots):
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid shot interval {index} in {path}: {start}..{end}")
        if index and start < shots[index - 1][1] - 1e-3:
            raise ValueError(f"Overlapping or unordered shot intervals in {path}")
    return shots


def all_cuts(shots, duration):
    return [start for start, _ in shots[1:] if 0 < start < duration]


def grid(shots, duration, step=30.0):
    if not math.isfinite(float(step)) or step <= 0:
        raise ValueError("Grid step must be finite and positive")
    return [float(time) for time in np.arange(step, duration, step)]


def boundaries_to_scenes(boundaries, duration):
    duration = float(duration)
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration: {duration}")
    values = []
    for boundary in boundaries:
        boundary = float(boundary)
        if not math.isfinite(boundary):
            raise ValueError("Baseline boundary must be finite")
        if 0 < boundary < duration:
            values.append(boundary)
    points = [0.0, *sorted(set(values)), duration]
    return [
        {
            "scene_id": index,
            "start_time": start,
            "end_time": end,
            "cuts": 1,
        }
        for index, (start, end) in enumerate(zip(points, points[1:]))
        if end > start
    ]


def build(step=30.0):
    if not math.isfinite(float(step)) or step <= 0:
        raise ValueError("Baseline grid step must be finite and positive")
    if not GT_DIR.is_dir():
        raise FileNotFoundError(f"Ground-truth directory not found: {GT_DIR}")
    gt_files = sorted(GT_DIR.glob("*.csv"))
    if not gt_files:
        raise RuntimeError(f"No GT CSV files found in {GT_DIR}")

    methods = {"allcuts": all_cuts, "grid": lambda shots, duration: grid(shots, duration, step)}
    count = 0

    for gt_path in gt_files:
        video = gt_path.stem
        shot_path = SHOTS_DIR / f"{video}_shots.csv"
        shots = load_shots(shot_path)
        if len(shots) < 2:
            raise ValueError(f"{video}: at least two shots are required for baselines")

        duration = shots[-1][1]
        for method_name, make_boundaries in methods.items():
            output_dir = DATA_DIR / f"result_{method_name}"
            output_dir.mkdir(parents=True, exist_ok=True)
            scenes = boundaries_to_scenes(
                make_boundaries(shots, duration), duration
            )
            save_scenes(scenes, output_dir / f"{video}_data.csv")
            count += 1

    print(f"Generated {count} baseline files for {len(gt_files)} annotated films.")
    return count


if __name__ == "__main__":
    build()
