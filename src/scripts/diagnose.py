"""Диагностика данных и метода: воспроизводимые числа, на которые ссылаются отчёты.

    python src/scripts/diagnose.py [--datasets ovsd rai]

Пишет results/<корпус>/diagnostics.json и печатает главное:
  1. сходство соседних шотов по HSV в каждом фильме (почему один общий порог не годится: Pentagon);
  2. сверка формулы случайного baseline с розыгрышем (200 повторов);
  3. роль жёстких правил старой группировки (min_duration, min_shots): F1 и полнота с ними и без них;
  4. выровненность разметки по склейкам и фильмы с низкой достижимостью; расхождение длины видео и разметки
     (сдвиг и масштаб: если разметка просто длиннее/короче в конце, то сдвига нет).
"""
import argparse
import copy
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion_method.features import load_film
from src.histogram_method.group_by_hist import group_shots_by_hist
from src.histogram_method.signature_cache import load_sigs
from src.histogram_method.similarity import neighbour_similarities
from src.matchs.eval_utils import load_scene_ends, load_shots, match_count, nearest_idx
from src.scripts.cv_threshold import counts_table, make_grid, prf
from src.utils.config import load_config
from src.utils.datasets import METHODS, get_datasets


def hsv_similarity_and_probe(ds, cfg, videos):
    sims = {}
    for v in videos:
        sigs = [s for s in load_sigs(v, "hsv") if s.get("signature") is not None]
        d = neighbour_similarities(sigs, "hsv", 1)[1:, 0]
        sims[v] = dict(median=float(np.median(d)), p5=float(np.percentile(d, 5)), p95=float(np.percentile(d, 95)))
    top = max(sims, key=lambda k: sims[k]["median"])
    sigs = [s for s in load_sigs(top, "hsv") if s.get("signature") is not None]
    g, thrs = cfg.grouping, [0.3, 0.5, 0.8, 0.95]
    counts = [len(group_shots_by_hist(sigs, threshold=t, lookback=g.lookback, min_duration=g.min_duration,
                                      min_shots=g.min_shots, method="hsv")) - 1 for t in thrs]
    film = load_film(ds, top, cfg)
    return dict(per_film=sims, median_of_medians=float(np.median([x["median"] for x in sims.values()])),
                most_similar_film=top, probe=dict(film=top, thresholds=thrs, boundaries=counts,
                                                  reachable=len(film.reachable)))


def random_check(ds, cfg, videos, n_iter=200, seed=0):
    """Ожидаемое число верных у случайного выбора k склеек: формула k*g/N против розыгрыша."""
    rng, analytic, mc = random.Random(seed), 0.0, 0.0
    for v in videos:
        film = load_film(ds, v, cfg)
        cand, G = list(film.valid), sorted(film.reachable)
        k = max(1, round(0.08 * len(cand)))
        analytic += k * len(G) / len(cand)
        mc += sum(match_count(sorted(rng.sample(cand, k)), G, 0) for _ in range(n_iter)) / n_iter
    return dict(analytic=analytic, monte_carlo=mc, repeats=n_iter, rel_diff=abs(analytic - mc) / analytic)


def rule_ablation(ds, cfg, videos):
    free = copy.deepcopy(cfg)
    free.grouping.min_duration, free.grouping.min_shots = 0.0, 1
    out = {}
    for m in METHODS:
        row = {}
        for tag, c in (("with_rules", cfg), ("without_rules", free)):
            table = counts_table(ds, c, m, videos)
            best, max_r = (-1.0, None), 0.0
            for thr in list(next(iter(table.values()))):
                tp, fp, fn = (sum(table[v][thr][i] for v in table) for i in range(3))
                p, r, f1 = prf(tp, fp, fn)
                max_r = max(max_r, r)
                if f1 > best[0]:
                    best = (f1, thr)
            row[tag] = dict(best_F1_oracle_threshold=best[0], threshold=best[1], max_recall=max_r)
        out[m] = row
    return out


def alignment(ds, cfg, videos):
    tol, per, off_all, lowest = cfg.evaluation.reach_tol_sec, {}, [], []
    for v in videos:
        film = load_film(ds, v, cfg)
        starts = list(film.start)
        gt = np.array(film.gt)
        signed = np.array([g - film.start[nearest_idx(g, starts)] for g in gt])
        off_all += list(signed)
        reach = float(np.mean(np.abs(signed) <= tol))
        lowest.append(dict(film=v, reach=reach, shots=film.n, gt=len(gt)))
        tail = film.gt_end - float(film.end.max())               # < 0: видео длиннее разметки
        if abs(tail) > 30:
            scale = float(film.end.max()) / film.gt_end
            scaled = float(np.mean([abs(film.start[nearest_idx(g * scale, starts)] - g * scale) <= tol for g in gt]))
            near = signed[np.abs(signed) <= 3.0]
            per[v] = dict(tail_s=-tail, reach=reach, reach_scaled=scaled,
                          shift_s=float(np.median(near)) if len(near) else 0.0)
    off = np.array(off_all)
    near = off[np.abs(off) < 5.0]
    return dict(per_film_length_mismatch=per,
                summary=dict(n=int(len(off)), median_offset_s=float(np.median(near)) if len(near) else 0.0,
                             within_0_2s=float(np.mean(np.abs(off) <= 0.2)), within_1s=float(np.mean(np.abs(off) <= 1.0))),
                lowest_reach=sorted(lowest, key=lambda x: x["reach"])[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    primary = cfg.evaluation.primary

    for ds in get_datasets(args.datasets):
        videos = ds.videos(cfg.evaluation.exclude)
        out = {"dataset": ds.name, "alignment": alignment(ds, cfg, videos),
               "random_baseline_check": random_check(ds, cfg, videos)}
        if ds.name == primary:
            out["hsv_adjacent_similarity"] = hsv_similarity_and_probe(ds, cfg, videos)
            out["legacy_rule_ablation"] = rule_ablation(ds, cfg, videos)
        ds.results_dir.mkdir(parents=True, exist_ok=True)
        with open(ds.results_dir / "diagnostics.json", "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=1)

        a = out["alignment"]
        print(f"\n===== {ds.name.upper()} =====")
        print(f"выровненность: в пределах 0.2 с от склейки {a['summary']['within_0_2s']:.0%}, в пределах 1 с "
              f"{a['summary']['within_1s']:.0%}, медианное смещение {a['summary']['median_offset_s']:+.2f} с")
        print("низкая достижимость:", "; ".join(f"{x['film']} {x['reach']:.2f}" for x in a["lowest_reach"]))
        for v, x in a["per_film_length_mismatch"].items():
            print(f"длина видео и разметки различаются: {v}: хвост {x['tail_s']:+.0f} с, достижимость {x['reach']:.2f}, "
                  f"при масштабировании разметки {x['reach_scaled']:.2f}, медианный сдвиг {x['shift_s']:+.2f} с")
        r = out["random_baseline_check"]
        print(f"случайный baseline: формула {r['analytic']:.1f} против розыгрыша {r['monte_carlo']:.1f} "
              f"(расхождение {r['rel_diff']:.1%})")
        if "hsv_adjacent_similarity" in out:
            h = out["hsv_adjacent_similarity"]
            p = h["probe"]
            print(f"HSV: самый «похожий» фильм {h['most_similar_film']}: медиана сходства соседних шотов "
                  f"{h['per_film'][h['most_similar_film']]['median']:.2f} при {h['median_of_medians']:.2f} в среднем; "
                  f"границ при порогах {p['thresholds']}: {p['boundaries']} (достижимых {p['reachable']})")
            for m, v in out["legacy_rule_ablation"].items():
                w, wo = v["with_rules"], v["without_rules"]
                print(f"жёсткие правила {m}: F1 {w['best_F1_oracle_threshold']:.3f} -> {wo['best_F1_oracle_threshold']:.3f} без них, "
                      f"макс. полнота {w['max_recall']:.2f} -> {wo['max_recall']:.2f}")
        print(f"записано: {ds.results_dir / 'diagnostics.json'}")


if __name__ == "__main__":
    main()
