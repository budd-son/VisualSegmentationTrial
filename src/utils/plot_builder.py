"""Plot strict-metric PR points with OOF and in-sample results distinguished."""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.evaluate import get_all_metrics


def plot_pr_curve():
    metrics = get_all_metrics(tolerance=0, reach_tol_sec=1.0)
    if not metrics:
        raise RuntimeError("No evaluation metrics available")

    colors = {"hsv": "coral", "clip": "dodgerblue", "dino": "purple"}
    fig, ax = plt.subplots(figsize=(12, 8))

    recall_grid = np.linspace(0.01, 1.0, 300)
    for f1 in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8):
        denominator = 2 * recall_grid - f1
        precision_grid = np.divide(
            f1 * recall_grid, denominator,
            out=np.full_like(recall_grid, np.nan),
            where=denominator > 0,
        )
        mask = (precision_grid >= 0) & (precision_grid <= 1.05)
        ax.plot(
            recall_grid[mask], precision_grid[mask],
            color="lightgray", linestyle="--", alpha=0.7, zorder=1,
        )

    for method, point in sorted(metrics.items()):
        base_method = method.removeprefix("LOO_")
        color = colors.get(base_method, "gray")
        if method.startswith("LOO_"):
            marker, face, size = "*", color, 210
            category = "OOF LOO"
        elif method in {"allcuts", "grid"}:
            marker, face, size = "s", "black", 90
            category = "baseline"
        else:
            marker, face, size = "o", "none", 150
            category = "in-sample"

        if face == "none":
            ax.scatter(
                point["r"], point["p"], facecolors="none",
                edgecolors=color, s=size, marker=marker,
                linewidth=1.2, zorder=5,
            )
        else:
            ax.scatter(
                point["r"], point["p"], color=face,
                edgecolors="black", s=size, marker=marker,
                linewidth=0.8, zorder=5,
            )
        ax.annotate(
            method, (point["r"], point["p"]),
            xytext=(7, 7), textcoords="offset points", fontsize=9,
        )

    legend = [
        Line2D([0], [0], marker="*", color="w", label="OOF LOO predictions",
               markerfacecolor="gray", markeredgecolor="black", markersize=13),
        Line2D([0], [0], marker="o", color="w", label="Full-data in-sample",
               markerfacecolor="none", markeredgecolor="black", markersize=9),
        Line2D([0], [0], marker="s", color="w", label="Baselines",
               markerfacecolor="black", markeredgecolor="black", markersize=8),
    ]
    ax.legend(handles=legend, loc="lower left", fontsize=10)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("Recall — 0 shot tolerance")
    ax.set_ylabel("Precision")
    ax.set_title(
        "OVSD PR points — OOF LOO and in-sample results shown separately"
    )
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    output = PROJECT_ROOT / "results" / "pr_curve_comparison.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=200)
    plt.close(fig)
    print(f"Saved: {output}")


if __name__ == "__main__":
    plot_pr_curve()
