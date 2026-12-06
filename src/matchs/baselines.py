"""Baseline-предсказания, которые оцениваются теми же функциями, что и методы.

    allcuts   каждая склейка = граница
    grid      граница каждые grid_step секунд
    random    случайные склейки; число границ в каждом видео = числу границ разметки
              (один розыгрыш с фиксированным seed). Ожидаемую точность случайного выбора с
              тем же числом границ, что поставил КАЖДЫЙ метод, считает ev_all.py.

    python src/matchs/baselines.py [--datasets ovsd rai]
"""
import argparse
import csv
import random
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.eval_utils import load_scene_ends
from src.utils.config import load_config
from src.utils.datasets import get_datasets
from src.utils.io_util import boundaries_to_scenes, save_scenes


def load_shot_pairs(path: Path):
    """(start, end) всех шотов из *_shots.csv; заголовок пропускается."""
    with path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if rows:
        try:
            float(rows[0][0])
        except ValueError:
            rows = rows[1:]
    return [(float(r[0]), float(r[1])) for r in rows]


def all_cuts(shots, duration):
    return [a for a, _ in shots[1:]]


def grid(shots, duration, step=30.0):
    return [float(t) for t in np.arange(step, duration, step)]


def make_random(n_gt_by_video, seed):
    """random: k = число границ разметки, склейки выбираются случайно (воспроизводимо)."""
    def fn(shots, duration, video=None):
        rng = random.Random(f"{seed}:{video}")
        cuts = [a for a, _ in shots[1:] if a <= duration]
        k = min(n_gt_by_video.get(video, 0), len(cuts))
        return sorted(rng.sample(cuts, k))
    return fn


def build(datasets, step=30.0, seed=0):
    n = 0
    for ds in datasets:
        shot_files = sorted(ds.shots_dir.glob("*_shots.csv"))
        if not shot_files:
            print(f"[baselines] {ds.name}: нет *_shots.csv в {ds.shots_dir}")
            continue
        gt_count = {}
        for g in ds.gt_dir.glob("*.csv"):
            gt_count[g.stem] = max(len(load_scene_ends(g)) - 1, 0)
        for path in shot_files:
            video = path.stem.replace("_shots", "")
            if video not in gt_count:
                continue                                  # шоты есть, разметки нет (исключённые видео)
            shots = load_shot_pairs(path)
            if len(shots) < 2:
                print(f"[skip] {video}: шотов {len(shots)}")
                continue
            duration = shots[-1][1]
            makers = {
                "allcuts": lambda: all_cuts(shots, duration),
                "grid": lambda: grid(shots, duration, step),
                "random": lambda: make_random(gt_count, seed)(shots, duration, video),
            }
            for name, fn in makers.items():
                scenes = boundaries_to_scenes(fn(), shots[0][0], duration)
                save_scenes(scenes, str(ds.result_dir(name) / f"{video}_data.csv"))
                n += 1
        print(f"[baselines] {ds.name}: allcuts, grid, random записаны")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    build(get_datasets(args.datasets), cfg.baselines.grid_step, cfg.baselines.random_seed)


if __name__ == "__main__":
    main()
