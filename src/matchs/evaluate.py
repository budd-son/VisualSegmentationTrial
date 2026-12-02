"""Convenience API for micro-averaged evaluation and plotting."""
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.ev_all import discover_methods
from src.matchs.matchs_bound import SceneEvaluator


def get_all_metrics(tolerance=0, tol_sec=0.0, reach_tol_sec=1.0):
    """Return {method: {p, r, f1}} using the shared evaluator.

    The legacy positional argument 'tolerance' remains the shot-index
    tolerance. Set it to None to use the real-time tol_sec instead.
    """
    data_dir = PROJECT_ROOT / "data"
    gt_dir = data_dir / "ground_truth"
    shots_dir = data_dir / "shots"
    methods = discover_methods(data_dir)
    if not methods:
        raise RuntimeError(f"No prediction folders found under {data_dir}")

    evaluator = SceneEvaluator()
    results = {}
    expected_videos = [path.stem for path in gt_dir.glob("*.csv")]
    if not expected_videos:
        raise RuntimeError(f"No ground-truth CSV files found in {gt_dir}")
    for method, prediction_dir in methods.items():
        prediction_path = Path(prediction_dir)
        missing = [
            video for video in expected_videos
            if not (prediction_path / f"{video}_data.csv").is_file()
        ]
        if missing:
            raise FileNotFoundError(f"{method}: missing predictions for {missing}")
        per_video = evaluator.evaluate_all(
            gt_dir=gt_dir,
            pred_dir=prediction_dir,
            shots_dir=shots_dir,
            tol_shots=tolerance,
            tol_sec=tol_sec,
            reach_tol_sec=reach_tol_sec,
        )
        tp = sum(row["tp"] for row in per_video.values())
        fp = sum(row["fp"] for row in per_video.values())
        fn = sum(row["fn"] for row in per_video.values())

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        results[method] = {"p": precision, "r": recall, "f1": f1}
    return results
