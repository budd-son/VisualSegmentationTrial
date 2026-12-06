"""PR-кривые по ВСЕМУ диапазону порогов (заменяет pr_sweep.py, pr_curves.py и plot_pr.py).

    python src/scripts/pr_curves.py [--datasets ovsd rai]

Для каждого корпуса: старое правило (hsv/clip/dino), слияние и слияние с речью (если речь есть).
Слияние считается честно: оценки для каждого фильма даёт модель, обученная без него
(OVSD) или на OVSD (остальные корпуса). Пишет results/<корпус>/pr_curves.png и pr_curves.csv
(для каждого метода и порога: число границ, P, R, F1).
"""
import argparse
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.fusion_method.features import SPEECH_FEATURES, build_features, load_film, visual_feature_names
from src.fusion_method.fusion import fit_lr
from src.scripts.cv_threshold import counts_table, prf
from src.utils.config import load_config
from src.utils.datasets import DATASETS, METHODS, get_datasets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "config.yaml")
    primary = DATASETS[cfg.evaluation.primary]
    exclude = cfg.evaluation.exclude
    targets = get_datasets(args.datasets)

    films, feats = {}, {}
    for ds in {d.name: d for d in targets + [primary]}.values():
        films[ds.name] = [load_film(ds, v, cfg, with_speech=True) for v in ds.videos(exclude)]
        for f in films[ds.name]:
            feats[f.key] = build_features(f, cfg)
    vis = visual_feature_names(cfg)

    for ds in targets:
        tgt = films[ds.name]
        g_total = sum(len(f.reachable) for f in tgt)
        curves = {}

        # старое правило: сетка порогов из config.yaml (loo:)
        for m in METHODS:
            table = counts_table(ds, cfg, m, [f.name for f in tgt])
            grid = list(next(iter(table.values())))
            curves[f"old_{m}"] = [(thr, *(lambda tp, fp, fn: (tp + fp, *prf(tp, fp, fn)))(
                sum(table[v][thr][0] for v in table), sum(table[v][thr][1] for v in table),
                sum(table[v][thr][2] for v in table))) for thr in grid]

        # слияние: оценки held-out моделей, порог пробегает всю логит-сетку
        sp_ok = all(f.speech is not None for f in tgt + (films[primary.name] if ds.name != primary.name else []))
        variants = {"fusion": vis}
        if sp_ok:
            variants["fusion_speech"] = vis + list(SPEECH_FEATURES)
        for name, names in variants.items():
            scorers = {}
            if ds.name == primary.name:
                for held in tgt:
                    scorers[held.key] = fit_lr([f for f in tgt if f is not held], feats, names, cfg)
            else:
                one = fit_lr(films[primary.name], feats, names, cfg)
                scorers = {f.key: one for f in tgt}
            grid = next(iter(scorers.values())).grid
            pts = []
            for thr in grid:
                tp = n = 0
                for f in tgt:
                    a, b = scorers[f.key].counts(f, float(thr))
                    tp, n = tp + a, n + b
                p = tp / n if n else 0.0
                r = tp / g_total if g_total else 0.0
                pts.append((float(thr), n, p, r, 2 * p * r / (p + r) if p + r else 0.0))
            curves[name] = pts

        ds.results_dir.mkdir(parents=True, exist_ok=True)
        with open(ds.results_dir / "pr_curves.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["method", "threshold", "n_cuts", "P", "R", "F1"])
            for name, pts in curves.items():
                for thr, n, p, r, f1 in pts:
                    w.writerow([name, thr, n, f"{p:.4f}", f"{r:.4f}", f"{f1:.4f}"])

        fig, ax = plt.subplots(figsize=(10, 7))
        style = {"old_hsv": ("#7f7f7f", "--"), "old_clip": ("#e377c2", "--"), "old_dino": ("#1f77b4", "--"),
                 "fusion": ("#d62728", "-"), "fusion_speech": ("#8c1c63", "-")}
        names = {"old_hsv": "старое правило, HSV", "old_clip": "старое правило, CLIP", "old_dino": "старое правило, DINOv2",
                 "fusion": "слияние", "fusion_speech": "слияние + речь"}
        for name, pts in curves.items():
            pts = sorted((p for p in pts if p[1] > 0), key=lambda x: x[3])
            ax.plot([p[3] for p in pts], [p[2] for p in pts], style[name][1], color=style[name][0], lw=2.2, label=names[name])
        n_cuts = sum(len(f.valid) for f in tgt)
        ax.axhline(g_total / n_cuts, color="k", lw=1, ls=":", label=f"случайный выбор (P = {g_total / n_cuts:.3f})")
        ax.set(xlim=(0, 1), ylim=(0, 0.75), xlabel="Recall (достижимые границы)", ylabel="Precision",
               title=f"{ds.name.upper()}: PR-кривые по всему диапазону порогов")
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(ds.results_dir / "pr_curves.png", dpi=160)
        plt.close(fig)
        print(f"[pr_curves] {ds.name}: {', '.join(curves)} -> {ds.results_dir / 'pr_curves.png'}")


if __name__ == "__main__":
    main()
