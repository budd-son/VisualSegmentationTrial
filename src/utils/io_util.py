from __future__ import annotations

import csv
import math
import os
from pathlib import Path


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def scenes_to_rows(scenes):
    if not scenes:
        raise ValueError("Cannot serialize an empty scene list")

    rows = []
    previous_end = None
    for index, scene in enumerate(scenes):
        start = float(scene["start_time"])
        end = float(scene["end_time"])
        if not (math.isfinite(start) and math.isfinite(end) and start < end):
            raise ValueError(
                f"Invalid scene interval at index {index}: {start}..{end}"
            )
        if previous_end is not None and start < previous_end - 1e-3:
            raise ValueError(
                f"Overlapping or unordered scenes at index {index}: "
                f"start={start}, previous_end={previous_end}"
            )
        rows.append({
            "scene_id": index,
            "start_time": round(start, 6),
            "end_time": round(end, 6),
            "cuts": int(scene.get("cuts", 1)),
        })
        previous_end = end
    return rows


def save_scenes(scenes, csv_path):
    path = Path(csv_path)
    rows = scenes_to_rows(scenes)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        with temporary.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(
                file,
                fieldnames=["scene_id", "start_time", "end_time", "cuts"],
            )
            writer.writeheader()
            writer.writerows(rows)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
