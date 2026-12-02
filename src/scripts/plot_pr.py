"""Plot PR sweeps produced by src/scripts/pr_curves.py."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.matchs.matchs_bound import SceneEvaluator
from src.utils.config import load_config

ROOT = Path(__file__).resolve().parents[2]
DATASETS = {
    "ovsd": ROOT / "data",
    "rai": ROOT / "experiments" / "rai_scuola",
}
COLORS = {"hsv": "tab:green", "clip": "tab:blue", "dino": "tab:red"}


def _average_precision(precision, recall):
    if not recall:
        return 0.0
    order = np.argsort(recall)
    r = np.asarray(recall, dtype=float)[order]
    p = np.asarray(precision, dtype=float)[order]
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0.0, r]) * p))


def _allcuts_point(dataset, tol_shots, tol_sec, reach_sec):
    base = DATASETS[dataset]
    evaluator = SceneEvaluator()
    tp = fp = fn = 0
    for gt_path in sorted((base / "ground_truth").glob("*.csv")):
        shot_times = evaluator._load_shots(
            base / "shots" / f"{gt_path.stem}_shots.csv"
        )
        if len(shot_times) < 2:
            continue
        scene_ends = evaluator._read_scene_ends(gt_path)
        if not scene_ends:
            continue
        gt = scene_ends[:-1]
        annotated_end = scene_ends[-1]
        all_cuts = [time for time in shot_times[1:] if time <= annotated_end]
        mask = evaluator._reachable_mask(
            gt, shot_times, reach_sec, scene_end=annotated_end
        )
        gt_reachable = [
            boundary for boundary, reachable in zip(gt, mask or [])
            if reachable
        ]
        counts = evaluator._match(
            all_cuts, gt_reachable, shot_times,
            tol_shots=tol_shots, tol_sec=tol_sec,
        )
        tp += counts[0]
        fp += counts[1]
        fn += counts[2]
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return precision, recall


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("prdir", help="directory containing pr_<dataset>.csv")
    parser.add_argument("out", help="output image path")
    parser.add_argument("--dataset", choices=["ovsd", "rai"], default="ovsd")
    args = parser.parse_args()

    input_path = Path(args.prdir) / f"pr_{args.dataset}.csv"
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    with input_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"No PR rows in {input_path}")

    config = load_config(ROOT / "config.yaml")
    config_thresholds = {
        "hsv": config.grouping.threshold.hsv,
        "clip": config.grouping.threshold.clip,
        "dino": config.grouping.threshold.dino,
    }
    loo_threshold_path = ROOT / "results" / "loo_threshold_recommendations.json"
    if loo_threshold_path.is_file():
        with loo_threshold_path.open(encoding="utf-8") as file:
            config_thresholds = json.load(file)
    tolerance_modes = [
        ("exact_shot", 0, 0.0, 1.0, "0 shot tolerance"),
        ("plus_minus_3_seconds", None, 3.0, 3.0, "±3 seconds"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
    summary = []
    for axis, (mode, tol_shots, tol_sec, reach_sec, label) in zip(axes, tolerance_modes):
        mode_rows = [row for row in rows if row["tolerance"] == mode]
        for method in ("hsv", "clip", "dino"):
            method_rows = [
                row for row in mode_rows if row["method"] == method
            ]
            method_rows.sort(key=lambda row: float(row["threshold"]))
            if not method_rows:
                continue
            precision = [float(row["precision"]) for row in method_rows]
            recall = [float(row["recall"]) for row in method_rows]
            f1 = [float(row["f1"]) for row in method_rows]
            thresholds = [float(row["threshold"]) for row in method_rows]
            axis.plot(
                recall, precision, color=COLORS[method], linewidth=1.8,
                label=f"{method} (AUPRC={_average_precision(precision, recall):.3f})",
            )

            config_index = min(
                range(len(thresholds)),
                key=lambda index: abs(thresholds[index] - config_thresholds[method]),
            )
            best_index = max(range(len(f1)), key=lambda index: f1[index])
            axis.scatter(
                [recall[config_index]], [precision[config_index]],
                color=COLORS[method], marker="o", s=55, edgecolor="black",
                zorder=4,
            )
            axis.scatter(
                [recall[best_index]], [precision[best_index]],
                color=COLORS[method], marker="*", s=130, edgecolor="black",
                zorder=5,
            )
            summary.append({
                "dataset": args.dataset,
                "tolerance": mode,
                "method": method,
                "auprc": _average_precision(precision, recall),
                "best_f1_in_sample": f1[best_index],
                "best_threshold_in_sample": thresholds[best_index],
                "config_threshold_nearest": thresholds[config_index],
                "f1_at_nearest_config_threshold": f1[config_index],
            })

        allcuts_p, allcuts_r = _allcuts_point(
            args.dataset, tol_shots, tol_sec, reach_sec
        )
        axis.scatter(
            [allcuts_r], [allcuts_p], color="black", marker="s",
            s=55, label="All Cuts", zorder=5,
        )
        axis.set_title(label)
        axis.set_xlabel("Recall")
        axis.set_ylabel("Precision")
        axis.set_xlim(0, 1.02)
        axis.set_ylim(0, 1.02)
        axis.grid(alpha=0.3)
        axis.legend()

    fig.suptitle(
        f"{args.dataset.upper()} — exploratory in-sample PR sweeps "
        "(circles: config-nearest threshold; stars: best in-sample F1)"
    )
    fig.tight_layout()
    output_path = Path(args.out)
    if not output_path.is_absolute():
        output_path = ROOT / output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160)
    plt.close(fig)

    summary_path = output_path.with_suffix(".csv")
    with summary_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    print(f"Saved plot: {output_path}")
    print(f"Saved summary: {summary_path}")


if __name__ == "__main__":
    main()
