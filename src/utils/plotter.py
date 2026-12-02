import sys
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.matchs_bound import SceneEvaluator


class ScenePlotter:
    def __init__(self, data_dir: Path):
        self.data_dir = Path(data_dir)
        self.gt_dir = self.data_dir / "ground_truth"
        self.shots_dir = self.data_dir / "shots"

    def plot(
        self, tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0,
        label=None, save_path="plot.png",
    ):
        methods = {}
        for path in sorted(self.data_dir.glob("result_*")):
            if path.is_dir() and any(path.glob("*_data.csv")):
                methods[path.name.removeprefix("result_")] = str(path)
        if not methods:
            raise RuntimeError(f"No result directories found in {self.data_dir}")

        evaluator = SceneEvaluator()
        points = {}
        expected_videos = [path.stem for path in self.gt_dir.glob("*.csv")]
        if not expected_videos:
            raise RuntimeError(f"No ground-truth CSV files found in {self.gt_dir}")
        for name, pred_dir in methods.items():
            missing = [
                video for video in expected_videos
                if not (Path(pred_dir) / f"{video}_data.csv").is_file()
            ]
            if missing:
                raise FileNotFoundError(f"{name}: missing predictions for {missing}")
            results = evaluator.evaluate_all(
                str(self.gt_dir), pred_dir, str(self.shots_dir),
                tol_shots=tol_shots, tol_sec=tol_sec,
                reach_tol_sec=reach_tol_sec,
            )
            tp = sum(row["tp"] for row in results.values())
            fp = sum(row["fp"] for row in results.values())
            fn = sum(row["fn"] for row in results.values())
            precision = tp / (tp + fp) if tp + fp else 0.0
            recall = tp / (tp + fn) if tp + fn else 0.0
            if precision > 0 or recall > 0:
                points[name] = (precision, recall)

        if not points:
            raise RuntimeError("No non-zero PR points to plot")

        fig, ax = plt.subplots(figsize=(11, 7))
        recall_grid = np.linspace(0.01, 1.0, 300)
        for f1 in (0.2, 0.3, 0.4, 0.5, 0.6):
            denominator = 2 * recall_grid - f1
            precision_grid = np.divide(
                f1 * recall_grid, denominator,
                out=np.full_like(recall_grid, np.nan),
                where=denominator > 0,
            )
            mask = (precision_grid >= 0.0) & (precision_grid <= 1.05)
            ax.plot(
                recall_grid[mask], precision_grid[mask],
                color="lightgray", linestyle="--", alpha=0.7,
            )

        markers = ["o", "s", "^", "D", "P", "X", "v"]
        for index, (name, (precision, recall)) in enumerate(sorted(points.items())):
            ax.scatter(
                recall, precision, s=100, marker=markers[index % len(markers)],
                edgecolor="black", zorder=5, label=name,
            )
            ax.annotate(
                name, (recall, precision), xytext=(7, 7),
                textcoords="offset points", fontsize=9,
            )

        if label is None:
            label = (
                f"0 shot tolerance" if tol_shots is not None
                else f"±{tol_sec:g} seconds"
            )
        ax.set_xlim(0, 1.02)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel("Recall")
        ax.set_ylabel("Precision")
        ax.set_title(f"In-sample PR points — {label}")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=160)
        plt.close(fig)
