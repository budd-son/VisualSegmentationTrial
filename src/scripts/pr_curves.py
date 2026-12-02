"""PR-кривые по порогу для HSV / CLIP / DINOv2 на кэше сигнатур.

Группировка повторяет group_shots_by_hist (lookback, min_duration, min_shots,
принудительная склейка), но сходства считаются один раз на видео, а не на
каждый порог. Оценка — тот же SceneEvaluator (достижимые GT, reach_tol_sec).

Пример:
  python src/scripts/pr_curves.py --dataset ovsd --cache /path/to/delete
  python src/scripts/pr_curves.py --dataset rai  --cache /path/to/delete
"""
import argparse
import csv
import pickle
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.matchs_bound import SceneEvaluator  # noqa: E402

LOOKBACK = 5
MIN_DURATION = 5.0
MIN_SHOTS = 2


# ───────────────────────────── сигнатуры и сходства
def load_sigs(cache, video, method):
    p = Path(cache) / f"{video}_{method}.pkl"
    if not p.exists():
        return None
    with open(p, "rb") as f:
        shots = pickle.load(f)
    shots = [s for s in shots if s.get("signature")]
    if not shots:
        return None
    if method in ("clip", "dino"):          # как center_embeddings
        allv = np.array([v for s in shots for v in s["signature"]], np.float32)
        mean = allv.mean(0, keepdims=True)
        for s in shots:
            x = np.array(s["signature"], np.float32) - mean
            n = np.linalg.norm(x, axis=1, keepdims=True)
            n[n == 0] = 1.0
            s["_v"] = x / n
    else:
        for s in shots:
            s["_v"] = np.array(s["signature"], np.float32)
    return shots


def pair_sim(a, b, method):
    if method == "hsv":                      # max по парам гистограммных пересечений
        return float(np.minimum(a[:, None, :], b[None, :, :]).sum(-1).max())
    return float((a @ b.T).max())            # max по парам косинусов


def window_sims(shots, method):
    """W[i, d-1] = sim(shot i, shot i-d), d = 1..LOOKBACK (nan, если нет)."""
    n = len(shots)
    W = np.full((n, LOOKBACK), np.nan, np.float32)
    for i in range(n):
        for d in range(1, min(LOOKBACK, i) + 1):
            W[i, d - 1] = pair_sim(shots[i - d]["_v"], shots[i]["_v"], method)
    return W


def group(shots, W, thr):
    """Возвращает end_time границ (все сцены, кроме последней)."""
    bounds = []
    c0 = 0
    for i in range(1, len(shots)):
        k = min(LOOKBACK, i - c0)            # размер окна recent внутри текущей сцены
        best = np.nanmax(W[i, :k])
        if best >= thr:
            continue
        dur = shots[i - 1]["end_time"] - shots[c0]["start_time"]
        if dur < MIN_DURATION or (i - c0) < MIN_SHOTS:
            continue                          # принудительная склейка
        bounds.append(shots[i - 1]["end_time"])
        c0 = i
    return bounds


# ───────────────────────────── оценка
def eval_bounds(ev, pred, gt, shots_t, tol, reach):
    mask = ev._reachable_mask(gt, shots_t, reach)
    gt_r = [g for g, m in zip(gt, mask) if m] if mask is not None else list(gt)
    tp, fp, fn = ev._match(pred, gt_r, shots_t, tol, 0.0)
    return tp, fp, fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["ovsd", "rai"], default="ovsd")
    ap.add_argument("--cache", required=True, help="папка с *_{hsv,clip,dino}.pkl")
    ap.add_argument("--reach", type=float, default=1.0)
    ap.add_argument("--exclude", nargs="*", default=["Honey", "Lord_Meia"])
    ap.add_argument("--out", default="pr_out")
    args = ap.parse_args()

    base = PROJECT_ROOT / ("data" if args.dataset == "ovsd" else "experiments/rai_scuola")
    gt_dir, shots_dir = base / "ground_truth", base / "shots"
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    grids = {
        "hsv": np.round(np.arange(0.05, 0.981, 0.01), 3),
        "clip": np.round(np.arange(-0.40, 0.981, 0.01), 3),
        "dino": np.round(np.arange(-0.40, 0.981, 0.01), 3),
    }
    ev = SceneEvaluator()
    videos = [p.stem for p in sorted(gt_dir.glob("*.csv")) if p.stem not in set(args.exclude)]

    rows = []                                 # method, tol, thr, tp, fp, fn, n_pred, n_gt_reach
    for method, grid in grids.items():
        print(f"== {method}")
        per_video = []
        for v in videos:
            shots = load_sigs(args.cache, v, method)
            if shots is None:
                print(f"   нет кэша: {v}")
                continue
            gt = ev._read_boundaries(str(gt_dir / f"{v}.csv"))
            st = ev._load_shots(str(shots_dir / f"{v}_shots.csv"))
            if not st or not gt:
                continue
            per_video.append((v, shots, window_sims(shots, method), gt, st))
        for thr in grid:
            for tol in (0, 1):
                TP = FP = FN = NP = NG = 0
                for v, shots, W, gt, st in per_video:
                    pred = group(shots, W, float(thr))
                    tp, fp, fn = eval_bounds(ev, pred, gt, st, tol, args.reach)
                    TP += tp; FP += fp; FN += fn; NP += len(pred)
                rows.append((method, tol, float(thr), TP, FP, FN, NP, TP + FN))
        print(f"   видео в оценке: {len(per_video)}")

    with open(out / f"pr_{args.dataset}.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "tol_shots", "thr", "tp", "fp", "fn", "n_pred",
                    "n_gt_reachable", "precision", "recall", "f1"])
        for m, tol, thr, tp, fp, fn, npred, ng in rows:
            p = tp / (tp + fp) if tp + fp else 0.0
            r = tp / (tp + fn) if tp + fn else 0.0
            f1 = 2 * p * r / (p + r) if p + r else 0.0
            w.writerow([m, tol, thr, tp, fp, fn, npred, ng,
                        round(p, 4), round(r, 4), round(f1, 4)])
    print("сохранено:", out / f"pr_{args.dataset}.csv")


if __name__ == "__main__":
    main()
