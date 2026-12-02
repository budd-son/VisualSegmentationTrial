"""Leave-one-film-out threshold selection for the scene-boundary algorithm.

For every held-out film, the threshold is selected using only the other films.
Predictions for each held-out film are written to results/loo_predictions/<method>.
"""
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
    matches = sorted(
        path for path in RAW_DIR.glob(f"{stem}.*")
        if path.is_file()
    ) if RAW_DIR.is_dir() else []
    return matches[0] if matches else None


def _load_shots(video_name: str):
    path = SHOTS_DIR / f"{video_name}_shots.csv"
    if not path.is_file():
        return []
    import csv
    values = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            try:
                values.append(float(row[0]))
            except (ValueError, IndexError):
                continue
    return sorted(set(values))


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
            raise ValueError(
                f"Unsupported signature cache format in {cache_path}; "
                "expected a list of shot dictionaries."
            )
    else:
        video_path = _find_video(video_name)
        if video_path is None:
            raise FileNotFoundError(
                f"No signature cache and no source video found for {video_name}"
            )
        shots = detect_scenes(str(video_path))
        if not shots:
            raise RuntimeError(f"Shot detector returned no shots for {video_name}")

        if method == "hsv":
            h = CFG.signature.hsv
            kwargs = dict(
                scale=h.scale, frame_step=h.frame_step,
                h_bins=h.h_bins, s_bins=h.s_bins, v_bins=h.v_bins,
            )
        elif method == "clip":
            kwargs = {"frame_step": CFG.signature.clip.frame_step}
        elif method == "dino":
            kwargs = {"frame_step": CFG.signature.dino.frame_step}
        else:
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
            f"{video_name}/{method}: empty shot signatures at indices {missing[:20]}"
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
    mids = [(left + right) / 2 for left, right in zip(values, values[1:])]
    return [values[0] - 1e-6, *mids, values[-1] + 1e-6]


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


def _evaluate_fold(evaluator, video, scenes, shots, reach_tol=REACH_TOL_SEC):
    gt, scene_end = _load_gt(video, evaluator)
    predicted = [scene["end_time"] for scene in scenes[:-1]]
    return evaluator.score(
        predicted, gt, shots,
        tol_shots=0,
        reach_tol_sec=reach_tol,
        scene_end=scene_end,
    )


def main():
    if not GT_DIR.is_dir():
        raise FileNotFoundError(f"GT directory not found: {GT_DIR}")
    videos = [path.stem for path in sorted(GT_DIR.glob("*.csv"))]
    if len(videos) < 2:
        raise RuntimeError("LOO requires at least two annotated films")

    evaluator = SceneEvaluator()
    results_rows = []

    for method in ("hsv", "clip", "dino"):
        print(f"\n========== LOO: {method.upper()} ==========")
        signatures = {}
        shot_times = {}
        scores_by_video = {}

        for video in videos:
            signatures[video] = _extract_signatures(video, method)
            shot_times[video] = _load_shots(video)
            if not shot_times[video]:
                raise RuntimeError(f"Missing shot-time cache for {video}")
            if len(signatures[video]) != len(shot_times[video]) and len(signatures[video]) != len(
                detect_scenes(str(_find_video(video)))
            ):
                raise RuntimeError(
                    f"{video}/{method}: signature/shot count mismatch "
                    f"({len(signatures[video])} signatures, {len(shot_times[video])} shot times)"
                )
            scores_by_video[video] = boundary_scores(
                signatures[video], method=method, window=CFG.grouping.lookback
            )

        method_out = OUT_DIR / "loo_predictions" / method
        ensure_dir(str(method_out))
        fold_thresholds = []

        for test_video in videos:
            train_videos = [video for video in videos if video != test_video]
            candidates = _threshold_candidates({
                video: scores_by_video[video] for video in train_videos
            })

            best = None
            for threshold in candidates:
                total_tp = total_fp = total_fn = 0
                total_pred = 0
                for train_video in train_videos:
                    scenes = _scenes_from_scores(
                        signatures[train_video],
                        scores_by_video[train_video],
                        threshold,
                    )
                    metrics = _evaluate_fold(
                        evaluator, train_video, scenes, shot_times[train_video]
                    )
                    total_tp += metrics["tp"]
                    total_fp += metrics["fp"]
                    total_fn += metrics["fn"]
                    total_pred += metrics["n_pred"]

                precision = (
                    total_tp / (total_tp + total_fp)
                    if total_tp + total_fp else 0.0
                )
                recall = (
                    total_tp / (total_tp + total_fn)
                    if total_tp + total_fn else 0.0
                )
                f1 = (
                    2 * precision * recall / (precision + recall)
                    if precision + recall else 0.0
                )
                candidate_key = (f1, precision, -total_pred)
                if best is None or candidate_key > best["key"]:
                    best = {
                        "key": candidate_key,
                        "threshold": float(threshold),
                        "train_f1": f1,
                    }

            threshold = best["threshold"]
            test_scenes = _scenes_from_scores(
                signatures[test_video],
                scores_by_video[test_video],
                threshold,
            )
            metrics = _evaluate_fold(
                evaluator, test_video, test_scenes, shot_times[test_video]
            )
            save_scenes(test_scenes, str(method_out / f"{test_video}_data.csv"))
            fold_thresholds.append(threshold)

            results_rows.append({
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
                f"P={metrics['precision']:.3f} "
                f"R={metrics['recall']:.3f} "
                f"F1={metrics['f1']:.3f} "
                f"ceiling={metrics['ceiling']:.3f}"
            )

        method_rows = [row for row in results_rows if row["method"] == method]
        tp = sum(row["tp"] for row in method_rows)
        fp = sum(row["fp"] for row in method_rows)
        fn = sum(row["fn"] for row in method_rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        print(
            f"OOF MICRO {method}: P={precision:.3f} R={recall:.3f} "
            f"F1={f1:.3f}; median threshold={float(np.median(fold_thresholds)):.4f}"
        )

    report_path = OUT_DIR / "loo_metrics.csv"
    ensure_dir(str(OUT_DIR))
    with report_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(results_rows[0]))
        writer.writeheader()
        writer.writerows(results_rows)
    print(f"\nLOO metrics saved: {report_path}")
    print(f"LOO predictions saved: {OUT_DIR / 'loo_predictions'}")


if __name__ == "__main__":
    main()
