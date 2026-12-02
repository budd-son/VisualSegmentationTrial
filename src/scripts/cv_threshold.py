"""Leave-one-film-out threshold selection for the shared boundary algorithm."""
from __future__ import annotations

import csv
import pickle
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.centering import center_embeddings
from src.histogram_method.group_by_hist import boundary_scores, select_boundaries, _make_scene
from src.histogram_method.shot_signature import shot_signature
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
    matches = sorted(path for path in RAW_DIR.glob(f"{stem}.*") if path.is_file())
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


def _extract_signatures(video_name: str, method: str):
    cache_path = CACHE_DIR / f"{video_name}_{method}.pkl"
    if cache_path.is_file():
        with cache_path.open("rb") as file:
            signatures = pickle.load(file)
        if not isinstance(signatures, list):
            raise ValueError(f"Unsupported signature cache format: {cache_path}")
    else:
        video_path = _find_video(video_name)
        if video_path is None:
            raise FileNotFoundError(
                f"No signature cache and no source video found for {video_name}"
            )
        shots = detect_scenes(str(video_path))
        if not shots:
            raise RuntimeError(f"Shot detector returned no shots for {video_name}")
        kwargs = {}
        if method == "hsv":
            h = CFG.signature.hsv
            kwargs = dict(
                scale=h.scale, h_bins=h.h_bins,
                s_bins=h.s_bins, v_bins=h.v_bins,
            )
        elif method not in ("clip", "dino"):
            raise ValueError(f"Unknown method: {method}")

        signatures = shot_signature(
            str(video_path), shots, method=method, **kwargs
        )
        if method in ("clip", "dino"):
            signatures = center_embeddings(signatures, method)
        ensure_dir(str(CACHE_DIR))
        with cache_path.open("wb") as file:
            pickle.dump(signatures, file)

    if not signatures:
        raise RuntimeError(f"Empty signature cache: {cache_path}")
    missing = [
        index for index, shot in enumerate(signatures)
        if not shot.get("signature")
    ]
    if missing:
        raise RuntimeError(
            f"{video_name}/{method}: empty signatures at shot indices {missing[:20]}"
        )
    return signatures


def _threshold_candidates(train_scores):
    values = sorted({
        float(score)
        for scores in train_scores.values()
        for score in scores
        if np.isfinite(score)
    })
    if not values:
        raise RuntimeError("No finite boundary scores in training films")
    if len(values) == 1:
        return [values[0] - 1e-6, values[0] + 1e-6]
    midpoints = [
        (left + right) / 2 for left, right in zip(values, values[1:])
    ]
    return [values[0] - 1e-6, *midpoints, values[-1] + 1e-6]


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

    for method in ("hsv", "clip", "dino"):
        print(f"\n========== LOO: {method.upper()} ==========")
        signatures, shot_times, scores_by_video = {}, {}, {}

        for video in videos:
            signatures[video] = _extract_signatures(video, method)
            shot_times[video] = _load_shots(video)
            if len(signatures[video]) != len(shot_times[video]):
                raise RuntimeError(
                    f"{video}/{method}: {len(signatures[video])} signatures "
                    f"but {len(shot_times[video])} shot timestamps. "
                    "Regenerate mismatched caches; do not silently align them."
                )
            scores_by_video[video] = boundary_scores(
                signatures[video], method=method, window=CFG.grouping.lookback
            )

        output_dir = OUT_DIR / "loo_predictions" / method
        ensure_dir(str(output_dir))
        fold_thresholds = []

        for test_video in videos:
            train_videos = [video for video in videos if video != test_video]
            candidates = _threshold_candidates({
                video: scores_by_video[video] for video in train_videos
            })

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
        print(
            f"OOF MICRO {method}: P={precision:.3f} R={recall:.3f} "
            f"F1={f1:.3f}; median fold threshold={float(np.median(fold_thresholds)):.4f}"
        )

    report_path = OUT_DIR / "loo_metrics.csv"
    ensure_dir(str(OUT_DIR))
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nLOO metrics saved: {report_path}")
    print(f"LOO predictions saved under: {OUT_DIR / 'loo_predictions'}")


if __name__ == "__main__":
    main()
