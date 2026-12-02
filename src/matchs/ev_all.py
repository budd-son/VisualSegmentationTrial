from __future__ import annotations

import csv
import random
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.matchs_bound import SceneEvaluator


def load_scene_ends(path: Path | str) -> list[float]:
    path = Path(path)
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        return []
    end_key = next((key for key in rows[0] if key.startswith("end")), None)
    if end_key is None:
        raise ValueError(f"No end-time column in {path}")
    return [float(row[end_key]) for row in rows]


def load_bounds(path: Path | str) -> list[float]:
    """Read scene boundaries, excluding the final end-of-annotation row."""
    return load_scene_ends(path)[:-1]


def load_shots(path: Path | str) -> list[float]:
    path = Path(path)
    if not path.is_file():
        return []
    values = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.reader(file):
            try:
                values.append(float(row[0]))
            except (ValueError, IndexError):
                continue
    return sorted(set(values))


def nearest_idx(time: float, shot_times: list[float]) -> int:
    import bisect
    if not shot_times:
        raise ValueError("Cannot map a timestamp without shot times")
    idx = bisect.bisect_left(shot_times, time)
    if idx == 0:
        return 0
    if idx == len(shot_times):
        return len(shot_times) - 1
    return idx if shot_times[idx] - time < time - shot_times[idx - 1] else idx - 1


def match_count(pred_idx: list[int], gt_idx: list[int], tol: int) -> int:
    """Maximum-cardinality one-to-one matching for ordered 1D boundaries."""
    pred = sorted(pred_idx)
    gt = sorted(gt_idx)
    i = j = matched = 0
    while i < len(pred) and j < len(gt):
        delta = pred[i] - gt[j]
        if abs(delta) <= tol:
            matched += 1
            i += 1
            j += 1
        elif delta < -tol:
            i += 1
        else:
            j += 1
    return matched


def discover_methods(data_dir: Path):
    """Discover non-empty result folders and out-of-fold LOO predictions."""
    methods = {}
    for path in sorted(data_dir.glob("result_*")):
        if path.is_dir() and any(path.glob("*_data.csv")):
            methods[path.name.removeprefix("result_")] = str(path)

    loo_dir = PROJECT_ROOT / "results" / "loo_predictions"
    if loo_dir.is_dir():
        for path in sorted(loo_dir.iterdir()):
            if path.is_dir() and any(path.glob("*_data.csv")):
                methods[f"LOO_{path.name}"] = str(path)
    return methods


def _micro_metrics(tp: float, fp: float, fn: float):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return precision, recall, f1


def random_baseline_summary(
    gt_dir, pred_dir, shots_dir, tol,
    reach_tol_sec=1.0, n_iter=500, seed=0,
):
    """Random boundary baseline with the same per-film prediction budget.

    The reported values are micro-averaged over films. Films with predictions
    but no reachable GT remain in the precision denominator as false positives.
    """
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")

    gt_path, pred_path, shots_path = map(Path, (gt_dir, pred_dir, shots_dir))
    rng = random.Random(seed)
    films = []

    for gt_csv in sorted(gt_path.glob("*.csv")):
        name = gt_csv.stem
        shot_times = load_shots(shots_path / f"{name}_shots.csv")
        if len(shot_times) < 2:
            continue

        gt_all = load_bounds(gt_csv)
        gt_reachable = [
            boundary for boundary in gt_all
            if abs(shot_times[nearest_idx(boundary, shot_times)] - boundary)
            <= reach_tol_sec
        ]
        gt_indices = [nearest_idx(t, shot_times) for t in gt_reachable]

        pred_csv = pred_path / f"{name}_data.csv"
        pred_times = load_bounds(pred_csv) if pred_csv.is_file() else []
        scene_ends = load_scene_ends(gt_csv)
        if scene_ends:
            pred_times = [t for t in pred_times if t <= scene_ends[-1]]
        pred_indices = sorted({
            nearest_idx(t, shot_times) for t in pred_times
            if 0 < nearest_idx(t, shot_times) < len(shot_times)
        })

        budget = min(len(pred_indices), len(shot_times) - 1)
        films.append((len(shot_times), gt_indices, budget))

    if not films:
        return {"P": 0.0, "R": 0.0, "F1": 0.0, "NP": 0, "NG": 0}

    total_predictions = sum(budget for _, _, budget in films)
    total_gt = sum(len(gt) for _, gt, _ in films)
    precision_values, recall_values, f1_values = [], [], []

    for _ in range(n_iter):
        tp_total = 0
        for n_shots, gt_indices, budget in films:
            random_indices = sorted(rng.sample(range(1, n_shots), budget))
            tp_total += match_count(random_indices, gt_indices, tol)

        precision, recall, f1 = _micro_metrics(
            tp_total, total_predictions - tp_total, total_gt - tp_total
        )
        precision_values.append(precision)
        recall_values.append(recall)
        f1_values.append(f1)

    return {
        "P": sum(precision_values) / n_iter,
        "R": sum(recall_values) / n_iter,
        "F1": sum(f1_values) / n_iter,
        "NP": total_predictions,
        "NG": total_gt,
    }


def run_eval(
    tolerance, gt_dir, methods, shots_dir,
    exclude=frozenset(), reach_tol_sec=1.0,
):
    print(f"\n{'=' * 60}\n ОЦЕНКА (допуск ±{tolerance} шот)\n{'=' * 60}\n")
    evaluator = SceneEvaluator()
    all_results = {}

    for method, pred_dir in methods.items():
        result = evaluator.evaluate_all(
            gt_dir=gt_dir,
            pred_dir=pred_dir,
            shots_dir=shots_dir,
            tol_shots=tolerance,
            reach_tol_sec=reach_tol_sec,
        )
        all_results[method] = {
            video: metrics for video, metrics in result.items()
            if video not in exclude
        }

    methods_list = list(all_results)
    if not methods_list:
        print("Нет методов для оценки.")
        return

    videos = sorted(set().union(*(set(result) for result in all_results.values())))
    col_width = 32
    header = f"{'video':<28} | " + " | ".join(
        f"{method:^{col_width}}" for method in methods_list
    )
    print(header)
    print("-" * len(header))

    for video in videos:
        cells = []
        for method in methods_list:
            metrics = all_results[method].get(video)
            if metrics is None:
                cells.append(f"{'—':^{col_width}}")
            else:
                cells.append(
                    f"P={metrics['precision']:.2f} R={metrics['recall']:.2f} "
                    f"F1={metrics['f1']:.2f} ceil={metrics['ceiling']:.2f}"
                )
        print(f"{video:<28} | " + " | ".join(cells))

    first_method = methods_list[0]
    n_gt = sum(row["n_gt"] for row in all_results[first_method].values())
    n_reachable = sum(
        row["n_gt_reachable"] for row in all_results[first_method].values()
    )
    ceiling = n_reachable / n_gt if n_gt else 0.0
    print("-" * len(header))
    print(
        f"{'REACHABILITY CEILING':<28} | "
        + " | ".join(
            f"{ceiling:.3f} [{n_reachable}/{n_gt}]".center(col_width)
            for _ in methods_list
        )
    )

    micro_f1 = {}
    print("-" * len(header))
    cells = []
    for method in methods_list:
        rows = list(all_results[method].values())
        tp = sum(row["tp"] for row in rows)
        fp = sum(row["fp"] for row in rows)
        fn = sum(row["fn"] for row in rows)
        precision, recall, f1 = _micro_metrics(tp, fp, fn)
        micro_f1[method] = f1
        cells.append(
            f"P={precision:.3f} R={recall:.3f} F1={f1:.3f} [{tp}/{fp}/{fn}]"
        )
    print(f"{'MICRO TOTAL':<28} | " + " | ".join(cells))

    print("-" * len(header))
    cells = []
    for method in methods_list:
        baseline = random_baseline_summary(
            gt_dir, methods[method], shots_dir, tolerance,
            reach_tol_sec=reach_tol_sec, n_iter=500, seed=0,
        )
        lift = micro_f1[method] / baseline["F1"] if baseline["F1"] else float("inf")
        lift_text = f"x{lift:.2f}" if lift != float("inf") else "∞"
        cells.append(
            f"P={baseline['P']:.3f} R={baseline['R']:.3f} "
            f"F1={baseline['F1']:.3f} lift={lift_text}"
        )
    print(f"{'RANDOM MICRO BASELINE':<28} | " + " | ".join(cells))


def main():
    data_dir = PROJECT_ROOT / "data"
    gt_dir = data_dir / "ground_truth"
    shots_dir = data_dir / "shots"
    exclude = set()
    reach_tol_sec = 1.0

    methods = discover_methods(data_dir)
    if not methods:
        raise RuntimeError(f"No non-empty result directories found in {data_dir}")

    print(f"Найдены методы: {list(methods)}")
    print(f"Исключены фильмы: {sorted(exclude) or '—'}")
    print(f"Порог достижимости GT: ≤{reach_tol_sec} с от ближайшего шота")
    run_eval(0, gt_dir, methods, shots_dir, exclude, reach_tol_sec)
    run_eval(1, gt_dir, methods, shots_dir, exclude, reach_tol_sec)


if __name__ == "__main__":
    main()
