"""Validate GT and shot-cache coverage against the video stream duration."""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw"
GT_DIR = ROOT / "data" / "ground_truth"
SHOTS_DIR = ROOT / "data" / "shots"
VIDEO_EXTENSIONS = {".mp4", ".mkv", ".avi", ".mov", ".webm", ".flv"}


def _positive_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and number > 0 else None


def probe_video(path: Path):
    command = [
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=duration,duration_ts,time_base,nb_frames,avg_frame_rate,r_frame_rate:format=duration",
        "-of", "json", str(path),
    ]
    completed = subprocess.run(
        command, check=True, capture_output=True, text=True
    )
    payload = json.loads(completed.stdout)
    streams = payload.get("streams") or []
    if not streams:
        raise ValueError(f"No video stream found in {path}")
    stream = streams[0]

    stream_duration = _positive_float(stream.get("duration"))
    source = "video_stream.duration"
    if stream_duration is None:
        duration_ts = _positive_float(stream.get("duration_ts"))
        time_base = stream.get("time_base")
        if duration_ts is not None and time_base:
            try:
                stream_duration = duration_ts * float(Fraction(time_base))
                source = "video_stream.duration_ts*time_base"
            except (ValueError, ZeroDivisionError):
                stream_duration = None
    if stream_duration is None:
        frame_count = _positive_float(stream.get("nb_frames"))
        frame_rate = stream.get("avg_frame_rate") or stream.get("r_frame_rate")
        try:
            rate = float(Fraction(frame_rate)) if frame_rate else 0.0
        except (ValueError, ZeroDivisionError):
            rate = 0.0
        if frame_count and rate > 0:
            stream_duration = frame_count / rate
            source = "video_stream.nb_frames/frame_rate"

    format_duration = _positive_float(
        (payload.get("format") or {}).get("duration")
    )
    if stream_duration is None:
        if format_duration is None:
            raise ValueError(f"Cannot determine duration for {path}")
        stream_duration = format_duration
        source = "format.duration_fallback"

    return stream_duration, format_duration, source


def find_video(stem: str):
    matches = sorted(
        path for path in RAW_DIR.glob(f"{stem}.*")
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    )
    if len(matches) > 1:
        raise ValueError(f"Multiple raw video files found for {stem}: {matches}")
    if not matches:
        raise FileNotFoundError(f"Raw video not found for {stem}")
    return matches[0]


def read_gt_duration(path: Path):
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"Empty GT file: {path}")
    end_key = next((key for key in rows[0] if key.startswith("end")), None)
    if end_key is None:
        raise ValueError(f"No end-time column in {path}")
    ends = [float(row[end_key]) for row in rows]
    if any(not math.isfinite(value) for value in ends):
        raise ValueError(f"Non-finite GT timestamps in {path}")
    if ends[0] <= 0 or any(b <= a for a, b in zip(ends, ends[1:])):
        raise ValueError(f"GT scene ends must be strictly increasing in {path}")
    return ends[-1], len(ends)


def read_shot_coverage(path: Path):
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if not {"start_time", "end_time"}.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid shot CSV columns in {path}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"Empty shot file: {path}")

    intervals = [
        (float(row["start_time"]), float(row["end_time"]))
        for row in rows
    ]
    for index, (start, end) in enumerate(intervals):
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid shot interval {index} in {path}")
        if index and start < intervals[index - 1][1] - 1e-3:
            raise ValueError(f"Overlapping/unordered shots in {path}")
    max_gap = max(
        [max(0.0, start - intervals[index - 1][1])
         for index, (start, _) in enumerate(intervals) if index > 0]
        or [0.0]
    )
    return intervals[-1][1], len(intervals), max_gap


def validate(tolerance=1.0):
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("tolerance must be finite and non-negative")
    if not GT_DIR.is_dir():
        raise FileNotFoundError(GT_DIR)

    rows = []
    errors = []
    gt_files = sorted(GT_DIR.glob("*.csv"))
    if not gt_files:
        raise RuntimeError(f"No GT CSV files found in {GT_DIR}")
    for gt_path in gt_files:
        stem = gt_path.stem
        status = []
        try:
            video_path = find_video(stem)
            video_duration, format_duration, duration_source = probe_video(video_path)
            gt_duration, gt_scenes = read_gt_duration(gt_path)
            shot_path = SHOTS_DIR / f"{stem}_shots.csv"
            shot_duration, shot_count, max_shot_gap = read_shot_coverage(shot_path)

            gt_delta = video_duration - gt_duration
            shot_delta = video_duration - shot_duration
            if gt_delta > tolerance:
                status.append("GT_SHORTER_THAN_VIDEO")
            elif gt_delta < -tolerance:
                status.append("GT_EXCEEDS_VIDEO")

            if shot_delta > tolerance:
                status.append("SHOT_CACHE_SHORT")
            elif shot_delta < -tolerance:
                status.append("SHOT_CACHE_EXCEEDS_VIDEO")
            if max_shot_gap > tolerance:
                status.append("SHOT_CACHE_HAS_GAPS")

            if (
                format_duration is not None
                and format_duration - video_duration > tolerance
            ):
                status.append("CONTAINER_LONGER_THAN_VIDEO_STREAM")
            if duration_source == "format.duration_fallback":
                status.append("VIDEO_STREAM_DURATION_UNAVAILABLE")

            rows.append({
                "film": stem,
                "video_file": video_path.name,
                "duration_source": duration_source,
                "video_stream_duration_sec": round(video_duration, 3),
                "container_duration_sec": (
                    round(format_duration, 3) if format_duration is not None else ""
                ),
                "gt_duration_sec": round(gt_duration, 3),
                "gt_scene_count": gt_scenes,
                "shot_coverage_sec": round(shot_duration, 3),
                "shot_count": shot_count,
                "max_shot_gap_sec": round(max_shot_gap, 3),
                "video_minus_gt_sec": round(gt_delta, 3),
                "video_minus_shots_sec": round(shot_delta, 3),
                "status": ";".join(status) if status else "OK",
            })
        except Exception as exc:
            errors.append((stem, str(exc)))
            rows.append({"film": stem, "status": f"ERROR: {exc}"})

    output = ROOT / "results" / "dataset_validation.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "film", "video_file", "duration_source",
        "video_stream_duration_sec", "container_duration_sec",
        "gt_duration_sec", "gt_scene_count", "shot_coverage_sec",
        "shot_count", "max_shot_gap_sec",
        "video_minus_gt_sec", "video_minus_shots_sec", "status",
    ]
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(f"{'film':<28} {'video':>10} {'GT':>10} {'shots':>10} status")
    for row in rows:
        print(
            f"{row['film']:<28} "
            f"{str(row.get('video_stream_duration_sec', '—')):>10} "
            f"{str(row.get('gt_duration_sec', '—')):>10} "
            f"{str(row.get('shot_coverage_sec', '—')):>10} "
            f"{row['status']}"
        )
    print(f"\nReport saved: {output}")

    if errors:
        raise SystemExit(1)
    if any(
        "SHOT_CACHE_SHORT" in row["status"]
        or "SHOT_CACHE_EXCEEDS_VIDEO" in row["status"]
        or "SHOT_CACHE_HAS_GAPS" in row["status"]
        or "GT_EXCEEDS_VIDEO" in row["status"]
        for row in rows
    ):
        raise SystemExit(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tolerance", type=float, default=1.0)
    args = parser.parse_args()
    validate(args.tolerance)
