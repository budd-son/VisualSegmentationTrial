"""Experimental OR/AND combination of two boundary predictors."""
from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.io_util import save_scenes
DATA_DIR = PROJECT_ROOT / "data"
SHOTS_DIR = DATA_DIR / "shots"
GT_DIR = DATA_DIR / "ground_truth"


def load_boundaries(csv_path):
    path = Path(csv_path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        rows = list(reader)
    if not rows:
        return []
    end_key = next((key for key in rows[0] if key.startswith("end")), None)
    if end_key is None:
        raise ValueError(f"No end-time column in {path}")
    values = [float(row[end_key]) for row in rows[:-1]]
    if any(not math.isfinite(value) for value in values):
        raise ValueError(f"Non-finite boundary timestamp in {path}")
    return values


def load_shots(video_name):
    path = SHOTS_DIR / f"{video_name}_shots.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not {"start_time", "end_time"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid shot CSV columns in {path}")
        intervals = [
            (float(row["start_time"]), float(row["end_time"]))
            for row in reader
        ]
    for index, (start, end) in enumerate(intervals):
        if not (
            math.isfinite(start) and math.isfinite(end) and 0 <= start < end
        ):
            raise ValueError(f"Invalid shot interval {index} in {path}")
        if index and start < intervals[index - 1][1] - 1e-3:
            raise ValueError(f"Overlapping/unordered shots in {path}")
    return [start for start, _ in intervals]

def get_shot_idx(time, shots):
    if not shots:
        return -1
    import bisect
    idx = bisect.bisect_left(shots, time)
    if idx == 0:
        return 0
    if idx == len(shots):
        return len(shots) - 1
    return idx if shots[idx] - time < time - shots[idx - 1] else idx - 1


def _valid_cut_indices(boundaries, shots):
    return sorted({
        get_shot_idx(time, shots)
        for time in boundaries
        if 0 < get_shot_idx(time, shots) < len(shots)
    })


def combine_two_methods(m1_bounds, m2_bounds, shots, mode="or", tol=1):
    """Combine boundaries in shot-index space with deterministic matching."""
    if len(shots) < 2:
        return []
    if int(tol) != tol or tol < 0:
        raise ValueError("tol must be a non-negative integer")

    first = _valid_cut_indices(m1_bounds, shots)
    second = _valid_cut_indices(m2_bounds, shots)

    if mode == "and":
        combined = []
        i = j = 0
        while i < len(first) and j < len(second):
            delta = first[i] - second[j]
            if abs(delta) <= tol:
                combined.append(int(round((first[i] + second[j]) / 2)))
                i += 1
                j += 1
            elif delta < -tol:
                i += 1
            else:
                j += 1
        indices = sorted(set(combined))
    elif mode == "or":
        all_indices = sorted(set(first) | set(second))
        clusters = []
        for index in all_indices:
            if not clusters or index - clusters[-1][-1] > tol:
                clusters.append([index])
            else:
                clusters[-1].append(index)
        indices = [cluster[(len(cluster) - 1) // 2] for cluster in clusters]
    else:
        raise ValueError("mode must be 'or' or 'and'")

    return [shots[index] for index in indices if 0 < index < len(shots)]


def save_boundaries(bounds, video_name, out_dir):
    shots_path = SHOTS_DIR / f"{video_name}_shots.csv"
    if not shots_path.is_file():
        raise FileNotFoundError(shots_path)

    with shots_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows or "end_time" not in rows[-1]:
        raise ValueError(f"Cannot determine video duration from {shots_path}")
    duration = float(rows[-1]["end_time"])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError(f"Invalid video duration in {shots_path}")

    valid = sorted({
        float(value) for value in bounds
        if math.isfinite(float(value)) and 0 < float(value) < duration
    })
    points = [0.0, *valid, duration]
    scenes = [
        {
            "scene_id": index,
            "start_time": start,
            "end_time": end,
            "cuts": 1,
        }
        for index, (start, end) in enumerate(zip(points, points[1:]))
        if end > start
    ]
    out_path = Path(out_dir) / f"{video_name}_data.csv"
    save_scenes(scenes, out_path)

def main():
    videos = sorted(path.stem for path in GT_DIR.glob("*.csv"))
    combinations = [
        ("hsv_dino_or", "hsv", "dino", "or"),
        ("hsv_clip_or", "hsv", "clip", "or"),
        ("hsv_dino_and", "hsv", "dino", "and"),
    ]

    for output_name, method_a, method_b, mode in combinations:
        output_dir = DATA_DIR / f"result_{output_name}"
        print(f"\n=== {method_a.upper()} + {method_b.upper()} ({mode.upper()}) ===")
        for video in videos:
            shots = load_shots(video)
            if len(shots) < 2:
                print(f"[skip] {video}: missing shot timestamps")
                continue
            bounds_a = load_boundaries(
                DATA_DIR / f"result_{method_a}" / f"{video}_data.csv"
            )
            bounds_b = load_boundaries(
                DATA_DIR / f"result_{method_b}" / f"{video}_data.csv"
            )
            combined = combine_two_methods(bounds_a, bounds_b, shots, mode, tol=1)
            save_boundaries(combined, video, output_dir)
        print(f"Saved to {output_dir}")


if __name__ == "__main__":
    main()
