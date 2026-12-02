from __future__ import annotations

import csv
import random
from pathlib import Path
import sys

import numpy as np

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
                value = float(row[0])
            except (ValueError, IndexError):
                continue
            if np.isfinite(value):
                values.append(value)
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


def _collect_random_baseline_films(
    gt_dir, pred_dir, shots_dir, reach_tol_sec=1.0, exclude=frozenset(),
):
    gt_path, pred_path, shots_path = map(Path, (gt_dir, pred_dir, shots_dir))
    films = {}

    for gt_csv in sorted(gt_path.glob("*.csv")):
        name = gt_csv.stem
        if name in exclude:
            continue
        shot_times = load_shots(shots_path / f"{name}_shots.csv")
        if len(shot_times) < 2:
            raise RuntimeError(f"Missing/invalid shot timestamps for {name}")

        gt_all = load_bounds(gt_csv)
        scene_ends = load_scene_ends(gt_csv)
        annotated_end = scene_ends[-1] if scene_ends else None
        reachable_pairs = SceneEvaluator._reachable_pairs(
            gt_all, shot_times, reach_tol_sec, scene_end=annotated_end
        )
        gt_reachable = [gt_all[gt_index] for gt_index, _ in reachable_pairs]
        gt_indices = [cut_index for _, cut_index in reachable_pairs]

        pred_csv = pred_path / f"{name}_data.csv"
        if not pred_csv.is_file():
            raise FileNotFoundError(f"Missing prediction file: {pred_csv}")
        pred_times = load_bounds(pred_csv)
        if annotated_end is not None:
            pred_times = [
                time for time in pred_times if time <= annotated_end
            ]

        available_cut_indices = [
            index for index, time in enumerate(shot_times)
            if index > 0 and (annotated_end is None or time <= annotated_end)
        ]
        if pred_times and not available_cut_indices:
            raise RuntimeError(
                f"{name}: predictions remain inside GT range but no eligible shot cuts exist"
            )
        films[name] = {
            "shot_times": shot_times,
            "gt_times": gt_reachable,
            "gt_indices": gt_indices,
            "available_cut_indices": available_cut_indices,
            "budget": len(pred_times),
        }
    return films


def _random_tp(film, rng, tol_shots, tol_sec):
    shot_times = film["shot_times"]
    budget = film["budget"]
    available = film["available_cut_indices"]
    if budget == 0:
        sampled = []
    elif not available:
        raise RuntimeError("Cannot sample random cuts: no eligible annotated-range cuts")
    elif budget <= len(available):
        sampled = sorted(rng.sample(available, budget))
    else:
        sampled = sorted(rng.choices(available, k=budget))

    if tol_shots is None:
        predicted_values = [shot_times[index] for index in sampled]
        return match_count(predicted_values, film["gt_times"], tol_sec)
    return match_count(sampled, film["gt_indices"], tol_shots)


def random_baseline_summary(
    gt_dir, pred_dir, shots_dir,
    tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0,
    n_iter=500, seed=0, exclude=frozenset(),
):
    """Random cuts with the same per-film prediction budget, micro-averaged."""
    if n_iter < 1:
        raise ValueError("n_iter must be >= 1")

    films = _collect_random_baseline_films(
        gt_dir, pred_dir, shots_dir, reach_tol_sec, exclude
    )
    if not films:
        return {"P": 0.0, "R": 0.0, "F1": 0.0, "NP": 0, "NG": 0}

    total_predictions = sum(film["budget"] for film in films.values())
    total_gt = sum(len(film["gt_times"]) for film in films.values())
    rng = random.Random(seed)
    p_values, r_values, f_values = [], [], []

    for _ in range(n_iter):
        tp_total = sum(
            _random_tp(film, rng, tol_shots, tol_sec)
            for film in films.values()
        )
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


def bootstrap_micro_ci(results, n_boot=2000, seed=42):
    """Percentile 95% CI for micro-F1 by resampling whole films."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    videos = sorted(results)
    if not videos:
        return 0.0, 0.0
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        sample = rng.choice(videos, size=len(videos), replace=True)
        tp = sum(results[video]["tp"] for video in sample)
        fp = sum(results[video]["fp"] for video in sample)
        fn = sum(results[video]["fn"] for video in sample)
        values.append(_micro_metrics(tp, fp, fn)[2])
    return tuple(float(value) for value in np.quantile(values, [0.025, 0.975]))


def paired_bootstrap_difference(results_a, results_b, n_boot=2000, seed=42):
    """95% CI for paired micro-F1 difference A-B, resampling the same films."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    videos = sorted(set(results_a) & set(results_b))
    if not videos:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    differences = []
    for _ in range(n_boot):
        sample = rng.choice(videos, size=len(videos), replace=True)
        counts_a = [
            sum(results_a[video][key] for video in sample)
            for key in ("tp", "fp", "fn")
        ]
        counts_b = [
            sum(results_b[video][key] for video in sample)
            for key in ("tp", "fp", "fn")
        ]
        f1_a = _micro_metrics(*counts_a)[2]
        f1_b = _micro_metrics(*counts_b)[2]
        differences.append(f1_a - f1_b)
    return (
        float(np.mean(differences)),
        float(np.quantile(differences, 0.025)),
        float(np.quantile(differences, 0.975)),
    )


def bootstrap_random_difference(
    method_results, random_films, tol_shots, tol_sec,
    n_boot=2000, seed=42,
):
    """Paired film bootstrap of method F1 minus budget-matched random F1."""
    if n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    videos = sorted(set(method_results) & set(random_films))
    if not videos:
        return 0.0, 0.0, 0.0
    rng = np.random.default_rng(seed)
    random_rng = random.Random(seed)
    differences = []

    for _ in range(n_boot):
        sample = rng.choice(videos, size=len(videos), replace=True)
        method_counts = [
            sum(method_results[video][key] for video in sample)
            for key in ("tp", "fp", "fn")
        ]
        random_tp = sum(
            _random_tp(random_films[video], random_rng, tol_shots, tol_sec)
            for video in sample
        )
        random_predictions = sum(
            random_films[video]["budget"] for video in sample
        )
        random_gt = sum(
            len(random_films[video]["gt_times"]) for video in sample
        )
        random_counts = (
            random_tp,
            random_predictions - random_tp,
            random_gt - random_tp,
        )
        differences.append(
            _micro_metrics(*method_counts)[2]
            - _micro_metrics(*random_counts)[2]
        )

    return (
        float(np.mean(differences)),
        float(np.quantile(differences, 0.025)),
        float(np.quantile(differences, 0.975)),
    )


def _print_difference(label, difference):
    mean, low, high = difference
    status = "CI excludes 0" if low > 0 or high < 0 else "CI includes 0"
    print(f"  ΔF1 {label}: {mean:+.3f} [{low:+.3f}, {high:+.3f}] — {status}")


def run_eval(
    label, gt_dir, methods, shots_dir,
    tol_shots=0, tol_sec=0.0, exclude=frozenset(), reach_tol_sec=1.0,
):
    print(f"\n{'=' * 60}\n EVALUATION: {label}\n{'=' * 60}\n")
    print("Scope note: LOO_* are out-of-fold; result_* model folders are in-sample descriptive only.")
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
        if method.startswith("LOO_") or method in {"allcuts", "grid"}:
            ci_low, ci_high = bootstrap_micro_ci(
                all_results[method], n_boot=2000, seed=42
            )
            ci_text = f"CI=[{ci_low:.3f},{ci_high:.3f}]"
        else:
            ci_text = "in-sample; CI not inferential"
        cells.append(
            f"P={precision:.3f} R={recall:.3f} F1={f1:.3f} "
            f"{ci_text} [{tp}/{fp}/{fn}]"
        )
    print(f"{'MICRO TOTAL + FILM BOOTSTRAP CI':<28} | " + " | ".join(cells))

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

    loo_methods = [name for name in method_names if name.startswith("LOO_")]
    comparison_baselines = [
        name for name in ("allcuts", "grid") if name in all_results
    ]
    if loo_methods:
        print("\nPAIRED FILM BOOTSTRAP DIFFERENCES (OOF methods; A-B):")
        for index, method_a in enumerate(loo_methods):
            for method_b in loo_methods[index + 1:] + comparison_baselines:
                difference = paired_bootstrap_difference(
                    all_results[method_a], all_results[method_b],
                    n_boot=2000, seed=42,
                )
                _print_difference(f"{method_a} - {method_b}", difference)

            random_films = _collect_random_baseline_films(
                gt_dir, methods[method_a], shots_dir,
                reach_tol_sec=reach_tol_sec, exclude=exclude,
            )
            random_difference = bootstrap_random_difference(
                all_results[method_a], random_films,
                tol_shots, tol_sec, n_boot=2000, seed=42,
            )
            _print_difference(f"{method_a} - random", random_difference)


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
