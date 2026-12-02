"""Рисует PR-кривые из pr_{ovsd,rai}.csv и печатает сводку."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.matchs.matchs_bound import SceneEvaluator

CFG = {"hsv": 0.40, "clip": 0.60, "dino": 0.40}
COL = {"hsv": "tab:green", "clip": "tab:blue", "dino": "tab:red"}
BASE = {"ovsd": ROOT / "data", "rai": ROOT / "experiments/rai_scuola"}


def allcuts_point(ds, tol, exclude=("Honey", "Lord_Meia"), reach=1.0):
    ev = SceneEvaluator(); TP = FP = FN = 0
    for g in sorted((BASE[ds] / "ground_truth").glob("*.csv")):
        if g.stem in exclude: continue
        st = ev._load_shots(str(BASE[ds] / "shots" / f"{g.stem}_shots.csv"))
        gt = ev._read_boundaries(str(g))
        if not st or not gt: continue
        m = ev._reachable_mask(gt, st, reach)
        gr = [x for x, k in zip(gt, m) if k]
        tp, fp, fn = ev._match(st[1:], gr, st, tol, 0.0)
        TP += tp; FP += fp; FN += fn
    return TP / (TP + FP), TP / (TP + FN)


def ap(p, r):
    """Площадь под PR по огибающей (precision монотонно убывает по recall)."""
    o = np.argsort(r); r, p = np.array(r)[o], np.array(p)[o]
    p = np.maximum.accumulate(p[::-1])[::-1]
    return float(np.sum(np.diff(np.r_[0, r]) * p))


def main(prdir, out):
    fig, ax = plt.subplots(2, 2, figsize=(11, 9))
    lines = []
    for i, ds in enumerate(["ovsd", "rai"]):
        d = pd.read_csv(Path(prdir) / f"pr_{ds}.csv")
        ceil_n = int(d.n_gt_reachable.iloc[0])
        for j, tol in enumerate([0, 1]):
            a = ax[i][j]
            for m in ["hsv", "clip", "dino"]:
                s = d[(d.method == m) & (d.tol_shots == tol)].sort_values("thr")
                s = s[s.n_pred > 0]
                a.plot(s.recall, s.precision, color=COL[m], lw=1.6, label=m)
                c = s[(s.thr - CFG[m]).abs() < 1e-6].iloc[0]
                a.scatter(c.recall, c.precision, color=COL[m], marker="o", s=60, zorder=5, edgecolor="k")
                b = s.loc[s.f1.idxmax()]
                a.scatter(b.recall, b.precision, color=COL[m], marker="*", s=140, zorder=5, edgecolor="k")
                nm = s.n_pred / max(1, int(c.n_gt_reachable))
                lines.append((ds, tol, m, ap(s.precision, s.recall), c.f1, c.thr, b.f1, b.thr,
                              int(b.n_pred), int(c.n_pred), int(c.n_gt_reachable)))
            ap_, ar_ = allcuts_point(ds, tol)
            a.scatter(ar_, ap_, color="k", marker="s", s=50, label="allcuts")
            a.set_title(f"{ds.upper()}, допуск ±{tol} шот (достижимых GT: {ceil_n})")
            a.set_xlabel("recall"); a.set_ylabel("precision"); a.set_xlim(0, 1.02); a.set_ylim(0, 1.02)
            a.grid(alpha=.3)
            if i == 0 and j == 0: a.legend()
    fig.suptitle("PR по порогу (● — порог из config.yaml, ★ — лучший F1)")
    fig.tight_layout(); fig.savefig(out, dpi=140)
    df = pd.DataFrame(lines, columns=["ds", "tol", "method", "AP", "F1_cfg", "thr_cfg",
                                      "F1_best", "thr_best", "npred_best", "npred_cfg", "n_gt_reach"])
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    df.round(4).to_csv(Path(out).with_suffix(".csv"), index=False)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
