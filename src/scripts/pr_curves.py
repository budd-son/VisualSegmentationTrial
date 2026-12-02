"""Exploratory precision-recall sweeps using the canonical boundary scorer.

These sweeps use all labelled films and are descriptive only. They must not be
reported as an unbiased performance estimate; use cv_threshold.py LOO outputs
for that purpose.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.group_by_hist import boundary_scores, select_boundaries
from src.histogram_method.signature_cache import get_signatures
from src.scene_detect import detect_scenes
from src.matchs.matchs_bound import SceneEvaluator
from src.utils.config import load_config


def _find_video(raw_dir, video, allowed_extensions):
    matches = sorted(
        path for path in Path(raw_dir).glob(f"{video}.*")
        if path.is_file() and path.suffix.lower() in allowed_extensions
    )
    if len(matches) > 1:
        raise RuntimeError(f"Multiple raw video files found for {video}: {matches}")
    if not matches:
        raise FileNotFoundError(f"Raw video not found for {video} in {raw_dir}")
    return matches[0]


def _predicted_boundaries(shots, scores, threshold, min_distance):
    cut_indices = select_boundaries(scores, threshold, min_distance)
    return [float(shots[index - 1]["end_time"]) for index in cut_indices]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["ovsd", "rai"], default="ovsd")
    parser.add_argument("--cache", required=True, help="versioned signature-cache directory")
    parser.add_argument("--raw-dir", default=None, help="raw videos directory; defaults to dataset raw directory")
    parser.add_argument("--reach", type=float, default=1.0)
    parser.add_argument("--window", type=int, default=3)
    parser.add_argument("--exclude", nargs="*", default=[])
    parser.add_argument("--out", default="pr_out")
    args = parser.parse_args()

    if args.window < 1:
        raise ValueError("--window must be >= 1")
    if args.reach < 0:
        raise ValueError("--reach must be >= 0")

    dataset_dir = (PROJECT_ROOT / "data") if args.dataset == "ovsd" else (PROJECT_ROOT / "experiments" / "rai_scuola")
    gt_dir = dataset_dir / "ground_truth"
    shots_dir = dataset_dir / "shots"
    raw_dir = Path(args.raw_dir) if args.raw_dir else dataset_dir / "raw"
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    config = load_config(PROJECT_ROOT / "config.yaml")
    allowed_extensions = {extension.lower() for extension in config.video_exts}
    if not gt_dir.is_dir():
        raise FileNotFoundError(gt_dir)

    out_dir = Path(args.out)
    if not out_dir.is_absolute():
        out_dir = PROJECT_ROOT / out_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    grids = {
        "hsv": np.round(np.arange(0.0, 1.001, 0.01), 3),
        "clip": np.round(np.arange(-1.0, 1.001, 0.01), 3),
        "dino": np.round(np.arange(-1.0, 1.001, 0.01), 3),
    }
    evaluator = SceneEvaluator()
    excluded = set(args.exclude)
    videos = [
        path.stem for path in sorted(gt_dir.glob("*.csv"))
        if path.stem not in excluded
    ]
    if not videos:
        raise RuntimeError(f"No GT films found in {gt_dir}")

    report_rows = []
    for method, thresholds in grids.items():
        film_data = []
        print(f"\n===== {method.upper()} =====")
        for video in videos:
            video_path = _find_video(raw_dir, video, allowed_extensions)
            shot_records = detect_scenes(str(video_path), cache_dir=shots_dir)
            signatures = get_signatures(
                video_path, shot_records, method, config, args.cache
            )
            shot_times = evaluator._load_shots(
                shots_dir / f"{video}_shots.csv"
            )
            if len(shot_records) != len(shot_times):
                raise ValueError(f"{video}: detector/cache shot count mismatch")
            for index, (record, timestamp) in enumerate(zip(shot_records, shot_times)):
                if abs(float(record["start_time"]) - timestamp) > 0.01:
                    raise ValueError(f"{video}: detector/cache timestamp mismatch at shot {index}")
            if len(signatures) != len(shot_times):
                raise ValueError(
                    f"{video}/{method}: {len(signatures)} signatures but "
                    f"{len(shot_times)} shot timestamps"
                )
            scene_ends = evaluator._read_scene_ends(gt_dir / f"{video}.csv")
            if not scene_ends:
                raise ValueError(f"Empty GT for {video}")
            gt = scene_ends[:-1]
            scores = boundary_scores(
                signatures, method=method, window=args.window
            )
            film_data.append((video, signatures, scores, gt, shot_times, scene_ends[-1]))

        for tolerance_name, tol_shots, tol_sec in (
            ("exact_shot", 0, 0.0),
            ("plus_minus_3_seconds", None, 3.0),
        ):
            for threshold in thresholds:
                tp = fp = fn = n_pred = n_reachable = n_gt = 0
                for video, signatures, scores, gt, shot_times, scene_end in film_data:
                    pred = _predicted_boundaries(
                        signatures, scores, float(threshold), min_distance=1
                    )
                    metrics = evaluator.score(
                        pred, gt, shot_times,
                        tol_shots=tol_shots,
                        tol_sec=tol_sec,
                        reach_tol_sec=max(args.reach, tol_sec),
                        scene_end=scene_end,
                    )
                    tp += metrics["tp"]
                    fp += metrics["fp"]
                    fn += metrics["fn"]
                    n_pred += metrics["n_pred"]
                    n_reachable += metrics["n_gt_reachable"]
                    n_gt += metrics["n_gt"]

                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision + recall else 0.0
                )
                report_rows.append({
                    "method": method,
                    "tolerance": tolerance_name,
                    "threshold": float(threshold),
                    "tp": tp, "fp": fp, "fn": fn,
                    "n_pred": n_pred,
                    "n_gt_reachable": n_reachable,
                    "n_gt": n_gt,
                    "reachability_ceiling": n_reachable / n_gt if n_gt else 0.0,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "evaluation_scope": "in_sample_exploratory",
                })
        print(f"Films evaluated: {len(film_data)}")

    report_path = out_dir / f"pr_{args.dataset}.csv"
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    print(f"Saved exploratory PR sweep: {report_path}")


if __name__ == "__main__":
    main()
