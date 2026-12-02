"""Leave-one-film-out threshold selection for the shared boundary algorithm."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.group_by_hist import boundary_scores, select_boundaries, _make_scene
from src.histogram_method.signature_cache import get_signatures
from src.matchs.matchs_bound import SceneEvaluator
from src.scene_detect import detect_scenes
from src.utils.config import load_config
from src.utils.io_util import save_scenes, ensure_dir

CFG = load_config(PROJECT_ROOT / "config.yaml")
RAW_DIR = Path(CFG.paths.raw)
if not RAW_DIR.is_absolute():
    RAW_DIR = PROJECT_ROOT / RAW_DIR
DATA_DIR = PROJECT_ROOT / "data"
GT_DIR = DATA_DIR / "ground_truth"
SHOTS_DIR = DATA_DIR / "shots"
CACHE_DIR = DATA_DIR / "signatures_cache"
OUT_DIR = PROJECT_ROOT / "results"
REACH_TOL_SEC = 1.0


def _find_video(stem: str):
    if not RAW_DIR.is_dir():
        return None
    allowed_extensions = {extension.lower() for extension in CFG.video_exts}
    matches = sorted(
        path for path in RAW_DIR.glob(f"{stem}.*")
        if path.is_file() and path.suffix.lower() in allowed_extensions
    )
    if len(matches) > 1:
        raise RuntimeError(f"Multiple raw video files found for {stem}: {matches}")
    return matches[0] if matches else None


def _load_shots(video_name: str):
    path = SHOTS_DIR / f"{video_name}_shots.csv"
    if not path.is_file():
        video_path = _find_video(video_name)
        if video_path is None:
            raise FileNotFoundError(f"Missing shot cache and raw video for {video_name}")
        detect_scenes(str(video_path), force=True)
    if not path.is_file():
        raise FileNotFoundError(f"Shot detector did not create {path}")

    values = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            try:
                values.append(float(row[0]))
            except (ValueError, IndexError):
                continue
    values = sorted(set(values))
    if not values:
        raise ValueError(f"Empty shot-time cache: {path}")
    return values


def _load_gt(video_name: str, evaluator: SceneEvaluator):
    path = GT_DIR / f"{video_name}.csv"
    scene_ends = evaluator._read_scene_ends(path)
    if not scene_ends:
        raise ValueError(f"Empty or missing GT: {path}")
    return scene_ends[:-1], scene_ends[-1]


def _extract_signatures(video_name: str, method: str, shots):
    video_path = _find_video(video_name)
    if video_path is None:
        raise FileNotFoundError(
            f"Source video is required to validate/rebuild signature cache: {video_name}"
        )
    return get_signatures(video_path, shots, method, CFG, CACHE_DIR)

def _threshold_candidates(train_scores, n_quantiles=101):
    """Bounded quantile grid derived exclusively from training-film scores."""
    values = np.asarray([
        float(score)
        for scores in train_scores.values()
        for score in scores
        if np.isfinite(score)
    ], dtype=np.float64)
    if values.size == 0:
        raise RuntimeError("No finite boundary scores in training films")
    quantiles = np.linspace(0.0, 1.0, n_quantiles)
    candidates = np.unique(np.quantile(values, quantiles))
    epsilon = max(1e-8, float(values.max() - values.min()) * 1e-8)
    return sorted({
        float(values.min() - epsilon),
        float(values.max() + epsilon),
        *(float(value) for value in candidates),
    })

def average_precision(labels, scores):
    """Tie-aware non-interpolated average precision for boundary ranking."""
    labels = np.asarray(labels, dtype=np.int32)
    scores = np.asarray(scores, dtype=np.float64)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    if labels.size != scores.size or not np.isfinite(scores).all():
        raise ValueError("Invalid labels/scores for average precision")

    tp = fp = 0
    ap = 0.0
    for score in sorted(np.unique(scores), reverse=True):
        group = labels[scores == score]
        group_positive = int(group.sum())
        tp += group_positive
        fp += int(group.size - group_positive)
        if group_positive:
            ap += (group_positive / positives) * (tp / (tp + fp))
    return float(ap)


def _scenes_from_scores(shots, scores, threshold):
    cuts = select_boundaries(
        scores, threshold, min_distance=CFG.grouping.min_distance
    )
    scenes = []
    start = 0
    for cut in cuts:
        scenes.append(_make_scene(shots[start:cut]))
        start = cut
    scenes.append(_make_scene(shots[start:]))
    return scenes


def _evaluate(evaluator, video, scenes, shot_times):
    gt, scene_end = _load_gt(video, evaluator)
    predicted = [scene["end_time"] for scene in scenes[:-1]]
    return evaluator.score(
        predicted, gt, shot_times, tol_shots=0,
        reach_tol_sec=REACH_TOL_SEC, scene_end=scene_end,
    )


def main():
    if not GT_DIR.is_dir():
        raise FileNotFoundError(f"GT directory not found: {GT_DIR}")
    videos = [path.stem for path in sorted(GT_DIR.glob("*.csv"))]
    if len(videos) < 2:
        raise RuntimeError("LOO requires at least two annotated films")

    evaluator = SceneEvaluator()
    rows = []
    oof_score_rows = []
    threshold_recommendations = {}

    for method in ("hsv", "clip", "dino"):
        print(f"\n========== LOO: {method.upper()} ==========")
        signatures, shot_times, scores_by_video, scene_end_by_video = {}, {}, {}, {}

        for video in videos:
            video_path = _find_video(video)
            if video_path is None:
                raise FileNotFoundError(f"Raw video required for cache validation: {video}")
            shot_records = detect_scenes(str(video_path))
            shot_times[video] = _load_shots(video)
            if len(shot_records) != len(shot_times[video]):
                raise RuntimeError(
                    f"{video}: shot cache count {len(shot_times[video])} "
                    f"does not match detector output {len(shot_records)}"
                )
            for index, (record, timestamp) in enumerate(zip(shot_records, shot_times[video])):
                if abs(float(record["start_time"]) - timestamp) > 0.01:
                    raise RuntimeError(
                        f"{video}: shot cache timestamp mismatch at index {index}: "
                        f"{timestamp} vs {record['start_time']}"
                    )
            signatures[video] = _extract_signatures(video, method, shot_records)
            if len(signatures[video]) != len(shot_times[video]):
                raise RuntimeError(
                    f"{video}/{method}: {len(signatures[video])} signatures "
                    f"but {len(shot_times[video])} shot timestamps. "
                    "Regenerate mismatched caches; do not silently align them."
                )
            _, scene_end_by_video[video] = _load_gt(video, evaluator)
            scores_by_video[video] = boundary_scores(
                signatures[video], method=method, window=CFG.grouping.lookback
            )

        output_dir = OUT_DIR / "loo_predictions" / method
        ensure_dir(str(output_dir))
        fold_thresholds = []

        for test_video in videos:
            train_videos = [video for video in videos if video != test_video]
            train_scores = {
                video: [
                    scores_by_video[video][cut_index - 1]
                    for cut_index in range(1, len(shot_times[video]))
                    if shot_times[video][cut_index] <= scene_end_by_video[video]
                ]
                for video in train_videos
            }
            candidates = _threshold_candidates(train_scores)

            best = None
            for threshold in candidates:
                tp = fp = fn = predicted_count = 0
                for train_video in train_videos:
                    train_scenes = _scenes_from_scores(
                        signatures[train_video], scores_by_video[train_video],
                        threshold,
                    )
                    metrics = _evaluate(
                        evaluator, train_video, train_scenes, shot_times[train_video]
                    )
                    tp += metrics["tp"]
                    fp += metrics["fp"]
                    fn += metrics["fn"]
                    predicted_count += metrics["n_pred"]

                precision = tp / (tp + fp) if tp + fp else 0.0
                recall = tp / (tp + fn) if tp + fn else 0.0
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision + recall else 0.0
                )
                key = (f1, precision, -predicted_count)
                if best is None or key > best["key"]:
                    best = {"key": key, "threshold": float(threshold)}

            threshold = best["threshold"]
            test_scenes = _scenes_from_scores(
                signatures[test_video], scores_by_video[test_video], threshold
            )
            metrics = _evaluate(
                evaluator, test_video, test_scenes, shot_times[test_video]
            )

            gt, scene_end = _load_gt(test_video, evaluator)
            reachable_pairs = evaluator._reachable_pairs(
                gt, shot_times[test_video], REACH_TOL_SEC,
                scene_end=scene_end,
            )
            positive_cut_indices = {
                cut_index for _, cut_index in reachable_pairs
            }
            for cut_index in range(1, len(shot_times[test_video])):
                boundary_time = shot_times[test_video][cut_index]
                if boundary_time > scene_end:
                    continue
                similarity_score = float(
                    scores_by_video[test_video][cut_index - 1]
                )
                oof_score_rows.append({
                    "method": method,
                    "film": test_video,
                    "cut_index": cut_index,
                    "time": boundary_time,
                    "similarity": similarity_score,
                    "boundary_score": -similarity_score,
                    "label": int(cut_index in positive_cut_indices),
                })

            save_scenes(
                test_scenes, str(output_dir / f"{test_video}_data.csv")
            )
            fold_thresholds.append(threshold)

            rows.append({
                "method": method,
                "film": test_video,
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1"],
                "tp": metrics["tp"],
                "fp": metrics["fp"],
                "fn": metrics["fn"],
                "n_gt": metrics["n_gt"],
                "n_gt_reachable": metrics["n_gt_reachable"],
                "ceiling": metrics["ceiling"],
            })
            print(
                f"{test_video:<32} thr={threshold: .4f} "
                f"P={metrics['precision']:.3f} R={metrics['recall']:.3f} "
                f"F1={metrics['f1']:.3f} ceiling={metrics['ceiling']:.3f}"
            )

        method_rows = [row for row in rows if row["method"] == method]
        tp = sum(row["tp"] for row in method_rows)
        fp = sum(row["fp"] for row in method_rows)
        fn = sum(row["fn"] for row in method_rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        median_threshold = float(np.median(fold_thresholds))
        threshold_recommendations[method] = median_threshold
        print(
            f"OOF MICRO {method}: P={precision:.3f} R={recall:.3f} "
            f"F1={f1:.3f}; median fold threshold={median_threshold:.4f}"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    threshold_path = OUT_DIR / "loo_threshold_recommendations.json"
    with threshold_path.open("w", encoding="utf-8") as file:
        json.dump(threshold_recommendations, file, ensure_ascii=False, indent=2)

    report_path = OUT_DIR / "loo_metrics.csv"
    ensure_dir(str(OUT_DIR))
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    score_path = OUT_DIR / "loo_boundary_scores.csv"
    score_fields = [
        "method", "film", "cut_index", "time",
        "similarity", "boundary_score", "label",
    ]
    with score_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=score_fields)
        writer.writeheader()
        writer.writerows(oof_score_rows)

    ap_rows = []
    ap_by_film_rows = []
    for method in ("hsv", "clip", "dino"):
        method_scores = [
            row for row in oof_score_rows if row["method"] == method
        ]
        pooled_ap = average_precision(
            [row["label"] for row in method_scores],
            [row["boundary_score"] for row in method_scores],
        )
        film_aps = []
        for video in videos:
            film_scores = [
                row for row in method_scores if row["film"] == video
            ]
            film_ap = average_precision(
                [row["label"] for row in film_scores],
                [row["boundary_score"] for row in film_scores],
            )
            n_positive = sum(row["label"] for row in film_scores)
            if n_positive:
                film_aps.append(film_ap)
            ap_by_film_rows.append({
                "method": method,
                "film": video,
                "average_precision": film_ap,
                "n_positive": n_positive,
                "n_candidates": len(film_scores),
            })
        ap_rows.append({
            "method": method,
            "pooled_oof_ap": pooled_ap,
            "macro_film_oof_ap": float(np.mean(film_aps)) if film_aps else float("nan"),
            "films_with_positive": len(film_aps),
            "positive_boundaries": sum(row["label"] for row in method_scores),
            "candidate_boundaries": len(method_scores),
        })

    ap_path = OUT_DIR / "loo_ap.csv"
    with ap_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ap_rows[0]))
        writer.writeheader()
        writer.writerows(ap_rows)

    ap_film_path = OUT_DIR / "loo_ap_by_film.csv"
    with ap_film_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(ap_by_film_rows[0]))
        writer.writeheader()
        writer.writerows(ap_by_film_rows)

    print(f"\nLOO metrics saved: {report_path}")
    print(f"LOO boundary ranking scores saved: {score_path}")
    print(f"LOO AP summary saved: {ap_path}")
    print(f"LOO per-film AP saved: {ap_film_path}")
    print(f"Median LOO thresholds saved: {threshold_path}")
    print(f"LOO predictions saved under: {OUT_DIR / 'loo_predictions'}")


if __name__ == "__main__":
    main()
