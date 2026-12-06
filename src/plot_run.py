"""Строит все графики по готовым таблицам ev_all.py.

    python src/plot_run.py                      # все корпуса: PR, столбики F1, временные шкалы всех видео
    python src/plot_run.py --datasets ovsd --no-timelines
    python src/plot_run.py --videos Pentagon 4  # временные шкалы только этих видео

Результат: results/<корпус>/plot_tol0.png, plot_tol1.png, f1_tol0.png, f1_tol1.png, timelines/<видео>.png
"""
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.utils.config import load_config
from src.utils.datasets import get_datasets
from src.utils.plotter import plot_f1_bars, plot_pr, plot_timeline


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--no-timelines", action="store_true")
    ap.add_argument("--videos", nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(ROOT_DIR / "config.yaml")

    for ds in get_datasets(args.datasets):
        for tol in cfg.evaluation.tolerances:
            ok = plot_pr(ds, tol, ds.results_dir / f"plot_tol{tol}.png")
            plot_f1_bars(ds, tol, ds.results_dir / f"f1_tol{tol}.png")
            if ok:
                print(f"[plot] {ds.name}: plot_tol{tol}.png, f1_tol{tol}.png")
        if not args.no_timelines:
            videos = args.videos or ds.videos(cfg.evaluation.exclude)
            n = sum(plot_timeline(ds, v, ds.results_dir / "timelines" / f"{v}.png", reach_tol=cfg.evaluation.reach_tol_sec)
                    for v in videos if v in ds.videos(cfg.evaluation.exclude))
            print(f"[plot] {ds.name}: временных шкал {n} -> {ds.results_dir / 'timelines'}")


if __name__ == "__main__":
    main()
