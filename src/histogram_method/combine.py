"""OR / AND над границами двух методов (работает с папками result_*).

    python src/histogram_method/combine.py [--datasets ovsd rai]

Пишет result_hsv_dino_or, result_hsv_clip_or, result_hsv_dino_and (имя = <метод1>_<метод2>_<режим>).
OR: объединение границ, ближе tol шотов друг к другу схлопываются в одну.
AND: граница первого метода сохраняется, только если рядом (в пределах tol шотов) есть граница второго.
"""
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.eval_utils import load_bounds, load_shots, nearest_idx
from src.utils.datasets import get_datasets
from src.utils.io_util import boundaries_to_scenes, save_scenes

COMBOS = [("hsv", "dino", "or", 1), ("hsv", "clip", "or", 1), ("hsv", "dino", "and", 0)]


def combine_two_methods(b1, b2, shots, mode, tol=1):
    """Границы (секунды) двух методов -> индексы шотов -> OR/AND -> список индексов."""
    i1 = sorted({nearest_idx(t, shots) for t in b1})
    i2 = sorted({nearest_idx(t, shots) for t in b2})
    if mode == "and":
        return [i for i in i1 if i2 and min(abs(i - j) for j in i2) <= tol]
    if mode == "or":
        out = []
        for i in sorted(set(i1) | set(i2)):
            if not out or i - out[-1] > tol:
                out.append(i)
        return out
    raise ValueError(f"mode должен быть 'or' или 'and', получено {mode!r}")


def run(datasets):
    for ds in datasets:
        for m1, m2, mode, tol in COMBOS:
            d1, d2 = ds.result_dir(m1), ds.result_dir(m2)
            if not d1.is_dir() or not d2.is_dir():
                print(f"[combine] {ds.name}: нет result_{m1} или result_{m2}, пропуск")
                continue
            n = 0
            for f1 in sorted(d1.glob("*_data.csv")):
                video = f1.name.replace("_data.csv", "")
                f2 = d2 / f1.name
                shots = load_shots(ds.shots_dir / f"{video}_shots.csv")
                if not f2.exists() or not shots:
                    continue
                idx = combine_two_methods(load_bounds(f1), load_bounds(f2), shots, mode, tol)
                scenes = boundaries_to_scenes([shots[i] for i in idx], shots[0], shots[-1])
                save_scenes(scenes, str(ds.result_dir(f"{m1}_{m2}_{mode}") / f1.name))
                n += 1
            print(f"[combine] {ds.name}: {m1}_{m2}_{mode}: {n} видео")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    run(get_datasets(ap.parse_args().datasets))


if __name__ == "__main__":
    main()
