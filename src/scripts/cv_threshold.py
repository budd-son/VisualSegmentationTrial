"""Подбор порогов старого правила методом leave-one-out (LOO) по кэшу сигнатур.

    python src/scripts/cv_threshold.py [--datasets ovsd rai]

Что делает:
  1. для каждого метода и каждого видео считает группировку при КАЖДОМ пороге сетки (сетка из config.yaml, loo:)
     и печатает таблицу: сколько границ ставится при каком пороге и какие P/R/F1;
  2. для каждого видео выбирает порог по ОСТАЛЬНЫМ видео (само видео порог не определяет);
  3. сохраняет results/<корпус>/thresholds_old_rule.json: его читает main.py. Править config.yaml вручную больше не нужно.

Видео не нужны, достаточно кэша сигнатур (data/signatures_cache) и разметки.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.group_by_hist import group_shots_by_hist
from src.histogram_method.signature_cache import load_sigs
from src.histogram_method.similarity import neighbour_similarities
from src.matchs.eval_utils import load_scene_ends, load_shots
from src.matchs.matchs_bound import SceneEvaluator
from src.utils.config import load_config
from src.utils.datasets import METHODS, get_datasets


def make_grid(g):
    return np.round(np.arange(g.start, g.stop + g.step * 0.01, g.step), 4)


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def counts_table(ds, cfg, method, videos):
    """{видео: {порог: (tp, fp, fn, n_pred)}}: группировка при каждом пороге, один раз на видео."""
    ev, g = SceneEvaluator(), cfg.grouping
    table = {}
    for v in videos:
        sigs = load_sigs(v, method)
        if sigs is None:
            print(f"  [skip] {v}: нет кэша сигнатур {method}")
            continue
        sigs = [s for s in sigs if s.get("signature") is not None]
        sims = neighbour_similarities(sigs, method, g.lookback)         # считаем один раз на видео
        ends = load_scene_ends(ds.gt_dir / f"{v}.csv")
        shots = load_shots(ds.shots_dir / f"{v}_shots.csv") or [s["start_time"] for s in sigs]
        table[v] = {}
        for thr in make_grid(getattr(cfg.loo, method)):
            scenes = group_shots_by_hist(sigs, threshold=float(thr), lookback=g.lookback, min_duration=g.min_duration,
                                         min_shots=g.min_shots, method=method, sims=sims)
            pred = [s["end_time"] for s in scenes[:-1]]
            r = ev.score(pred, ends[:-1], shots, tol_shots=0, reach_tol_sec=cfg.evaluation.reach_tol_sec,
                         scene_end=ends[-1])
            table[v][float(thr)] = (r["tp"], r["fp"], r["fn"], r["n_pred"])
    return table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "config.yaml")

    for ds in get_datasets(args.datasets):
        videos = ds.videos(cfg.evaluation.exclude)
        out = {}
        for method in METHODS:
            print(f"\n========== LOO {ds.name.upper()} / {method.upper()} ==========")
            table = counts_table(ds, cfg, method, videos)
            vids = list(table)
            grid = list(next(iter(table.values())))

            # 1) сколько границ при каждом пороге (вместо отладочных print)
            print(f"{'порог':>7} {'границ':>8} {'P':>6} {'R':>6} {'F1':>6}")
            sweep = []
            for thr in grid:
                tp = sum(table[v][thr][0] for v in vids)
                fp = sum(table[v][thr][1] for v in vids)
                fn = sum(table[v][thr][2] for v in vids)
                p, r, f1 = prf(tp, fp, fn)
                sweep.append(dict(thr=thr, n_pred=tp + fp, P=p, R=r, F1=f1))
                print(f"{thr:>7.2f} {tp + fp:>8} {p:>6.2f} {r:>6.2f} {f1:>6.2f}")

            # 2) LOO: порог видео выбирается по остальным видео
            per_video, tp_all, fp_all, fn_all = {}, 0, 0, 0
            print(f"\n{'видео':<34} {'порог':>6}  TP  FP  FN")
            for test in vids:
                train = [v for v in vids if v != test]
                best_thr, best_f1 = grid[0], -1.0
                for thr in grid:                                   # по возрастанию, при равенстве меньший порог
                    tp = sum(table[v][thr][0] for v in train)
                    fp = sum(table[v][thr][1] for v in train)
                    fn = sum(table[v][thr][2] for v in train)
                    f1 = prf(tp, fp, fn)[2]
                    if f1 > best_f1:
                        best_f1, best_thr = f1, thr
                per_video[test] = best_thr
                tp, fp, fn, _ = table[test][best_thr]
                tp_all, fp_all, fn_all = tp_all + tp, fp_all + fp, fn_all + fn
                print(f"{test:<34} {best_thr:>6.2f} {tp:>3} {fp:>3} {fn:>3}")
            p, r, f1 = prf(tp_all, fp_all, fn_all)
            mean_thr = float(np.mean(list(per_video.values())))
            print(f"\nИТОГО (LOO): P={p:.2f} R={r:.2f} F1={f1:.2f} | средний порог {mean_thr:.2f}")
            out[method] = dict(per_video=per_video, mean=mean_thr, loo=dict(P=p, R=r, F1=f1), sweep=sweep)

        ds.results_dir.mkdir(parents=True, exist_ok=True)
        path = ds.results_dir / "thresholds_old_rule.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)
        print(f"\nПороги сохранены: {path}")


if __name__ == "__main__":
    main()
