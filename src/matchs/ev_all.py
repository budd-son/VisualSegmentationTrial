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


def match_count(pred_values, gt_values, tolerance) -> int:
    """Maximum-cardinality one-to-one matching for sorted 1D values."""
    pred = sorted(pred_values)
    gt = sorted(gt_values)
    i = j = matched = 0
    while i < len(pred) and j < len(gt):
        delta = pred[i] - gt[j]
        if abs(delta) <= tolerance:
            matched += 1
            i += 1
            j += 1
        elif delta < -tolerance:
            i += 1
        else:
            j += 1
    return matched


def discover_methods(data_dir: Path):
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


def _micro_metrics(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )
    return precision, recall, f1


def random_baseline_summary(
    gt_dir, pred_dir, shots_dir,
    tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0,
    n_iter=500, seed=0, exclude=frozenset(),
):
    """Random cuts with the same per-film budget, micro-averaged per iteration."""
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")

    gt_path, pred_path, shots_path = map(Path, (gt_dir, pred_dir, shots_dir))
    rng = random.Random(seed)
    films = []

    for gt_csv in sorted(gt_path.glob("*.csv")):
        name = gt_csv.stem
        if name in exclude:
            continue
        shot_times = load_shots(shots_path / f"{name}_shots.csv")
        if len(shot_times) < 2:
            raise RuntimeError(f"Missing/invalid shot timestamps for {name}")

        gt_all = load_bounds(gt_csv)
        cut_times = shot_times[1:]
        gt_reachable = [
            boundary for boundary in gt_all
            if cut_times
            and abs(cut_times[nearest_idx(boundary, cut_times)] - boundary)
            <= reach_tol_sec
        ]
        gt_indices = [
            nearest_idx(time, cut_times) + 1 for time in gt_reachable
        ]

        pred_csv = pred_path / f"{name}_data.csv"
        pred_times = load_bounds(pred_csv) if pred_csv.is_file() else []
        scene_ends = load_scene_ends(gt_csv)
        if scene_ends:
            pred_times = [time for time in pred_times if time <= scene_ends[-1]]
        # Match the exact number of predictions after annotation-tail clipping.
        # Sampling with replacement is needed only if a method emits more
        # predictions than there are distinct detected cut positions.
        budget = len(pred_times)
        films.append((shot_times, gt_reachable, gt_indices, budget))

    if not films:
        return {"P": 0.0, "R": 0.0, "F1": 0.0, "NP": 0, "NG": 0}

    total_predictions = sum(budget for _, _, _, budget in films)
    total_gt = sum(len(gt_times) for _, gt_times, _, _ in films)
    p_values, r_values, f_values = [], [], []

    for _ in range(n_iter):
        tp_total = 0
        for shot_times, gt_times, gt_indices, budget in films:
            available_cuts = range(1, len(shot_times))
            if budget <= len(available_cuts):
                sampled_indices = sorted(rng.sample(available_cuts, budget))
            else:
                sampled_indices = sorted(rng.choices(available_cuts, k=budget))
            if tol_shots is None:
                sampled_values = [shot_times[index] for index in sampled_indices]
                tp_total += match_count(sampled_values, gt_times, tol_sec)
            else:
                tp_total += match_count(sampled_indices, gt_indices, tol_shots)

        precision, recall, f1 = _micro_metrics(
            tp_total, total_predictions - tp_total, total_gt - tp_total
        )
        p_values.append(precision)
        r_values.append(recall)
        f_values.append(f1)

    return {
        "P": sum(p_values) / n_iter,
        "R": sum(r_values) / n_iter,
        "F1": sum(f_values) / n_iter,
        "NP": total_predictions,
        "NG": total_gt,
    }


def run_eval(
    label, gt_dir, methods, shots_dir,
    tol_shots=0, tol_sec=0.0, exclude=frozenset(), reach_tol_sec=1.0,
):
    print(f"\n{'=' * 60}\n EVALUATION: {label}\n{'=' * 60}\n")
    evaluator = SceneEvaluator()
    all_results = {}

    expected_gt = [
        path for path in Path(gt_dir).glob("*.csv")
        if path.stem not in exclude
    ]
    for method, pred_dir in methods.items():
        prediction_dir = Path(pred_dir)
        missing = [
            path.stem for path in expected_gt
            if not (prediction_dir / f"{path.stem}_data.csv").is_file()
        ]
        if missing:
            raise FileNotFoundError(
                f"{method}: missing prediction CSVs for {missing}"
            )
        result = evaluator.evaluate_all(
            gt_dir=gt_dir,
            pred_dir=pred_dir,
            shots_dir=shots_dir,
            tol_shots=tol_shots,
            tol_sec=tol_sec,
            reach_tol_sec=reach_tol_sec,
        )
        all_results[method] = {
            video: metrics for video, metrics in result.items()
            if video not in exclude
        }

    method_names = list(all_results)
    if not method_names:
        raise RuntimeError("No methods to evaluate")

    videos = sorted(set().union(*(set(result) for result in all_results.values())))
    width = 32
    header = f"{'video':<28} | " + " | ".join(
        f"{method:^{width}}" for method in method_names
    )
    print(header)
    print("-" * len(header))

    for video in videos:
        cells = []
        for method in method_names:
            metrics = all_results[method].get(video)
            if metrics is None:
                cells.append(f"{'—':^{width}}")
            else:
                cells.append(
                    f"P={metrics['precision']:.2f} R={metrics['recall']:.2f} "
                    f"F1={metrics['f1']:.2f} ceil={metrics['ceiling']:.2f}"
                )
        print(f"{video:<28} | " + " | ".join(cells))

    first_method = method_names[0]
    n_gt = sum(row["n_gt"] for row in all_results[first_method].values())
    n_reachable = sum(
        row["n_gt_reachable"] for row in all_results[first_method].values()
    )
    ceiling = n_reachable / n_gt if n_gt else 0.0
    print("-" * len(header))
    print(
        f"{'REACHABILITY CEILING':<28} | "
        + " | ".join(
            f"{ceiling:.3f} [{n_reachable}/{n_gt}]".center(width)
            for _ in method_names
        )
    )

    micro_f1 = {}
    print("-" * len(header))
    cells = []
    for method in method_names:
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
    for method in method_names:
        baseline = random_baseline_summary(
            gt_dir, methods[method], shots_dir,
            tol_shots=tol_shots, tol_sec=tol_sec,
            reach_tol_sec=reach_tol_sec, n_iter=500, seed=0,
            exclude=exclude,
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
    methods = discover_methods(data_dir)
    if not methods:
        raise RuntimeError(f"No non-empty result directories found in {data_dir}")

    exclude = set()
    reach_tol_sec = 1.0
    print(f"Methods: {list(methods)}")
    print(f"Excluded films: {sorted(exclude) or '—'}")
    print(f"Reachability tolerance: {reach_tol_sec:.1f} sec")

    run_eval(
        "strict: 0 shot tolerance", gt_dir, methods, shots_dir,
        tol_shots=0, tol_sec=0.0, exclude=exclude,
        reach_tol_sec=reach_tol_sec,
    )
    run_eval(
        "secondary: ±3 seconds", gt_dir, methods, shots_dir,
        tol_shots=None, tol_sec=3.0, exclude=exclude,
        reach_tol_sec=3.0,
    )


if __name__ == "__main__":
    main()
