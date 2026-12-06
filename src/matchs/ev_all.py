"""Оценка ВСЕХ методов (папок result_*) на корпусе: таблицы, случайный baseline, доверительные интервалы.

    python src/matchs/ev_all.py                       # все корпуса, допуски из config.yaml
    python src/matchs/ev_all.py --datasets ovsd --per-video

Пишет в results/<корпус>/:  metrics_tol0.csv, metrics_tol1.csv, metrics.json  (их читает plot_run.py).

Что считается (одинаково для каждого метода):
  * эталон = достижимые границы разметки (рядом, в пределах reach_tol_sec, есть склейка);
  * micro-метрики по всем видео: сумма TP, FP, FN;
  * случайный baseline: столько же границ в каждом видео, сколько поставил метод. ТОТ ЖЕ способ
    усреднения (micro), что у метода, иначе «выигрыш» несопоставим. Допуск 0: точное матожидание,
    допуск > 0: розыгрыш random_iter раз;
  * 95% доверительный интервал F1 и парная разность с методом ref (bootstrap по видео).
"""
import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.eval_utils import (GROUP_TITLES, classify, load_scene_ends, load_shots, match_count,
                                   nearest_idx)
from src.matchs.matchs_bound import SceneEvaluator
from src.utils.config import load_config
from src.utils.datasets import get_datasets

GROUP_ORDER = ["baseline", "old", "old_speech", "window", "combo", "fusion", "fusion_speech", "other"]


def discover_methods(ds):
    return {p.name.replace("result_", "", 1): p for p in sorted(ds.base.glob("result_*"))
            if p.is_dir() and any(p.glob("*_data.csv"))}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def f1_from_counts(tp, n_pred, n_gt):
    p = tp / n_pred if n_pred else 0.0
    r = tp / n_gt if n_gt else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


# ------------------------------------------------------------------ случайный baseline
def random_expected(ds, res, tol, reach_tol, n_iter, seed):
    """Ожидаемые (TP, число границ, число эталонных) случайного выбора с тем же числом границ."""
    rng = random.Random(seed)
    tp_sum = np_sum = ng_sum = 0.0
    for video, r in res.items():
        ends = load_scene_ends(ds.gt_dir / f"{video}.csv")
        shots = load_shots(ds.shots_dir / f"{video}_shots.csv")
        if not shots or len(ends) < 2:
            continue
        scene_end = ends[-1]
        G = [nearest_idx(g, shots) for g in ends[:-1] if abs(shots[nearest_idx(g, shots)] - g) <= reach_tol]
        cand = [i for i in range(1, len(shots)) if shots[i] <= scene_end]     # допустимые склейки
        k = min(r["n_pred"], len(cand))
        if not cand or k <= 0:
            ng_sum += len(G)
            continue
        if tol == 0:
            etp = k * len(set(G)) / len(cand)                                # точное матожидание
        else:
            etp = sum(match_count(sorted(rng.sample(cand, k)), sorted(G), tol) for _ in range(n_iter)) / n_iter
        tp_sum += etp
        np_sum += k
        ng_sum += len(G)
    return tp_sum, np_sum, ng_sum


# ------------------------------------------------------------------ bootstrap
def bootstrap_f1(counts, n, seed):
    """counts: {метод: массив (видео, 3) из (tp, n_pred, n_gt)} -> {метод: F1 по перевыборкам видео}."""
    rng = np.random.default_rng(seed)
    n_videos = len(next(iter(counts.values())))
    idx = rng.integers(0, n_videos, (n, n_videos))        # одни и те же перевыборки для всех методов
    out = {}
    for m, a in counts.items():
        sums = a[idx].sum(1)
        out[m] = np.array([f1_from_counts(*s) for s in sums])
    return out


# ------------------------------------------------------------------ оценка корпуса
def evaluate_dataset(ds, cfg, tol, per_video=False):
    ev = SceneEvaluator()
    ev_cfg = cfg.evaluation
    methods = discover_methods(ds)
    if not methods:
        print(f"[ev_all] {ds.name}: нет папок result_*")
        return None
    exclude = set(ev_cfg.exclude)
    results = {}
    for m, path in methods.items():
        res = ev.evaluate_all(str(ds.gt_dir), str(path), str(ds.shots_dir), tol_shots=tol,
                              reach_tol_sec=ev_cfg.reach_tol_sec)
        results[m] = {v: r for v, r in res.items() if v not in exclude}

    videos = sorted(set.intersection(*[set(r) for r in results.values()]))      # одинаковый набор видео
    results = {m: {v: r[v] for v in videos} for m, r in results.items()}
    first = next(iter(results.values()))
    n_gt_total = sum(first[v]["n_gt"] for v in videos)
    n_reach_total = sum(first[v]["n_gt_reachable"] for v in videos)
    ceiling = n_reach_total / n_gt_total if n_gt_total else 0.0

    counts = {m: np.array([[r[v]["tp"], r[v]["n_pred"], r[v]["n_gt_reachable"]] for v in videos], float)
              for m, r in results.items()}
    boot = bootstrap_f1(counts, ev_cfg.bootstrap.n, ev_cfg.bootstrap.seed)
    ref = ev_cfg.ref if ev_cfg.ref in boot else None

    rows = []
    for m, res in results.items():
        tp = sum(r["tp"] for r in res.values())
        fp = sum(r["fp"] for r in res.values())
        fn = sum(r["fn"] for r in res.values())
        p, r_, f1 = prf(tp, fp, fn)
        etp, enp, eng = random_expected(ds, res, tol, ev_cfg.reach_tol_sec, ev_cfg.random_iter, ev_cfg.random_seed)
        rp = etp / enp if enp else 0.0
        rr = etp / eng if eng else 0.0
        rf = 2 * rp * rr / (rp + rr) if rp + rr else 0.0
        lo, hi = np.percentile(boot[m], [2.5, 97.5])
        group, label = classify(m)
        row = dict(method=m, group=group, label=label, P=p, R=r_, F1=f1, F1_lo=lo, F1_hi=hi, tp=tp, fp=fp, fn=fn,
                   n_pred=tp + fp, ceiling=ceiling, rand_P=rp, rand_R=rr, rand_F1=rf,
                   lift=(f1 / rf if rf > 0 else float("nan")), dF1_ref="", dF1_lo="", dF1_hi="", verdict="")
        if ref and m != ref:
            d = boot[m] - boot[ref]
            dl, dh = np.percentile(d, [2.5, 97.5])
            row.update(dF1_ref=float(d.mean()), dF1_lo=float(dl), dF1_hi=float(dh),
                       verdict=("лучше" if dl > 0 else "хуже" if dh < 0 else "не отличается"))
        rows.append(row)
    rows.sort(key=lambda r: (GROUP_ORDER.index(r["group"]) if r["group"] in GROUP_ORDER else 99, -r["F1"]))

    if per_video:
        print(f"\n{'видео':<34}" + "".join(f"{r['method']:>16}" for r in rows))
        for v in videos:
            print(f"{v:<34}" + "".join(f"{results[r['method']][v]['f1']:>16.2f}" for r in rows))
    return dict(rows=rows, videos=videos, ceiling=ceiling, n_reach=n_reach_total, n_gt=n_gt_total, ref=ref)


def print_table(ds, tol, out):
    print(f"\n{'=' * 100}\n {ds.name.upper()}: допуск ±{tol} шот | видео: {len(out['videos'])} | "
          f"достижимо границ: {out['n_reach']}/{out['n_gt']} (потолок полноты {out['ceiling']:.2f})\n{'=' * 100}")
    ref = out["ref"]
    print(f"{'метод':<18}{'P':>6}{'R':>6}{'F1':>6}  {'95% ДИ F1':<14}{'границ':>7}  "
          f"{'случайный F1':>12}{'выигрыш':>9}   Δ F1 к {ref or '—'}")
    last = None
    for r in out["rows"]:
        if r["group"] != last:
            print(f"  -- {GROUP_TITLES.get(r['group'], r['group'])}")
            last = r["group"]
        d = (f"{r['dF1_ref']:+.3f} [{r['dF1_lo']:+.3f}; {r['dF1_hi']:+.3f}] {r['verdict']}" if r["dF1_ref"] != "" else "")
        print(f"{r['method']:<18}{r['P']:>6.2f}{r['R']:>6.2f}{r['F1']:>6.2f}  "
              f"{r['F1_lo']:.2f}–{r['F1_hi']:.2f}     {r['n_pred']:>7}  {r['rand_F1']:>12.2f}  x{r['lift']:>6.1f}   {d}")


def save(ds, tol, out):
    ds.results_dir.mkdir(parents=True, exist_ok=True)
    cols = ["method", "group", "label", "P", "R", "F1", "F1_lo", "F1_hi", "tp", "fp", "fn", "n_pred", "ceiling",
            "rand_P", "rand_R", "rand_F1", "lift", "dF1_ref", "dF1_lo", "dF1_hi", "verdict"]
    with open(ds.results_dir / f"metrics_tol{tol}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in out["rows"]:
            w.writerow({c: (f"{r[c]:.4f}" if isinstance(r[c], float) else r[c]) for c in cols})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--per-video", action="store_true", help="печатать F1 по каждому видео")
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "config.yaml")

    for ds in get_datasets(args.datasets):
        summary = {}
        for tol in cfg.evaluation.tolerances:
            out = evaluate_dataset(ds, cfg, tol, per_video=args.per_video)
            if out is None:
                break
            print_table(ds, tol, out)
            save(ds, tol, out)
            summary[f"tol{tol}"] = {"ceiling": out["ceiling"], "videos": out["videos"], "rows": out["rows"]}
        if summary:
            with open(ds.results_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(summary, f, ensure_ascii=False, indent=1, default=float)


if __name__ == "__main__":
    main()
