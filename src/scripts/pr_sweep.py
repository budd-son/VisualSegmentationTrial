"""PR-кривые по кэшу сигнатур.

Шот присоединяется к сцене, если сходство не ниже порога, поэтому высокий
порог даёт больше границ. Сетка проходит весь рабочий диапазон, а не одну
точку из config.yaml.
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.group_by_hist import group_shots_by_hist
from src.histogram_method.signature_cache import get_signatures
from src.scene_detect import detect_scenes
from src.matchs.matchs_bound import SceneEvaluator
from src.utils.config import load_config

CFG = load_config(str(PROJECT_ROOT / "config.yaml"))
CACHE_DIR = PROJECT_ROOT / "data" / "signatures_cache"
GT_DIR = PROJECT_ROOT / "data" / "ground_truth"
SHOTS_DIR = PROJECT_ROOT / "data" / "shots"
OUT_DIR = PROJECT_ROOT / "results"

# Полный диапазон. HSV — пересечение гистограмм в [0, 1].
# CLIP/DINOv2 после центрирования — косинус около нуля, бывают отрицательные.
GRIDS = {
    "hsv": np.round(np.arange(0.0, 1.001, 0.01), 3),
    "clip": np.round(np.arange(-1.0, 1.001, 0.01), 3),
    "dino": np.round(np.arange(-1.0, 1.001, 0.01), 3),
}
CONFIG_THR = {"hsv": CFG.grouping.threshold.hsv,
              "clip": CFG.grouping.threshold.clip,
              "dino": CFG.grouping.threshold.dino}


def find_video(video: str):
    raw_dir = Path(CFG.paths.raw)
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    allowed_extensions = {extension.lower() for extension in CFG.video_exts}
    matches = sorted(
        path for path in raw_dir.glob(f"{video}.*")
        if path.is_file() and path.suffix.lower() in allowed_extensions
    )
    if len(matches) > 1:
        raise RuntimeError(f"Multiple raw video files found for {video}: {matches}")
    if not matches:
        raise FileNotFoundError(f"Raw video not found: {video}")
    return matches[0]


def load_sigs(video: str, method: str):
    video_path = find_video(video)
    shot_records = detect_scenes(str(video_path))
    cached_times = load_shot_times(video)
    if len(shot_records) != len(cached_times):
        raise ValueError(f"{video}: detector/cache shot count mismatch")
    for index, (record, timestamp) in enumerate(zip(shot_records, cached_times)):
        if abs(float(record["start_time"]) - timestamp) > 0.01:
            raise ValueError(f"{video}: detector/cache timestamp mismatch at shot {index}")
    return get_signatures(video_path, shot_records, method, CFG, CACHE_DIR)


def load_shot_times(video: str):
    path = SHOTS_DIR / f"{video}_shots.csv"
    if not path.exists():
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for row in csv.reader(f):
            try:
                out.append(float(row[0]))
            except (ValueError, IndexError):
                pass
    return sorted(set(out))


def pred_bounds(sigs, thr, method):
    scenes = group_shots_by_hist(
        sigs,
        threshold=float(thr),
        lookback=CFG.grouping.lookback,
        min_distance=CFG.grouping.min_distance,
        method=method,
    )
    return [s["end_time"] for s in scenes[:-1]]


def main():
    ev = SceneEvaluator()
    videos = []
    for gt_path in sorted(GT_DIR.glob("*.csv")):
        ends = ev._read_scene_ends(str(gt_path))
        videos.append({
            "name": gt_path.stem,
            "gt": ends[:-1],
            "scene_end": ends[-1] if ends else None,
            "shots": load_shot_times(gt_path.stem),
        })

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    curves = {}

    for method, grid in GRIDS.items():
        sigs = {}
        for v in videos:
            loaded = load_sigs(v["name"], method)
            if len(loaded) != len(v["shots"]):
                raise ValueError(
                    f"{v['name']}/{method}: signature count {len(loaded)} "
                    f"does not match shot timestamp count {len(v['shots'])}"
                )
            sigs[v["name"]] = loaded
        print(f"\n===== {method}  (сигнатуры {len(sigs)}/{len(videos)}) =====")
        print(f"{'thr':>6} {'P':>6} {'R':>6} {'F1':>6} {'pred':>6} {'tp':>5} {'fp':>5} {'fn':>5}  zero")
        best = None
        curve = []
        for thr in grid:
            tp = fp = fn = n_pred = 0
            zeros = []
            per_video_pred = {}
            for v in videos:
                if v["name"] not in sigs:
                    continue
                pred = pred_bounds(sigs[v["name"]], thr, method)
                per_video_pred[v["name"]] = len(pred)
                if not pred:
                    zeros.append(v["name"])
                row = ev.score(
                    pred, v["gt"], v["shots"], tol_shots=0, scene_end=v["scene_end"],
                )
                tp += row["tp"]
                fp += row["fp"]
                fn += row["fn"]
                n_pred += row["n_pred"]
            p = tp / (tp + fp) if (tp + fp) else 0.0
            r = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) else 0.0
            mark = " *" if abs(thr - CONFIG_THR[method]) < 1e-6 else ""
            print(f"{thr:6.2f} {p:6.3f} {r:6.3f} {f1:6.3f} {n_pred:6d} "
                  f"{tp:5d} {fp:5d} {fn:5d}  {','.join(zeros) or '—'}{mark}")
            rec = {
                "method": method, "thr": float(thr), "P": p, "R": r, "F1": f1,
                "n_pred": n_pred, "tp": tp, "fp": fp, "fn": fn,
                "zero_pred": ",".join(zeros),
                "pentagon_pred": per_video_pred.get("Pentagon", ""),
            }
            rows.append(rec)
            curve.append(rec)
            if best is None or f1 > best["F1"]:
                best = rec
        curves[method] = curve
        edge = best["thr"] in (float(grid[0]), float(grid[-1]))
        print(f"лучший F1={best['F1']:.3f} при thr={best['thr']:.2f}"
              f"{'  (край сетки)' if edge else ''}; "
              f"config thr={CONFIG_THR[method]:.2f}")

    csv_path = OUT_DIR / "pr_sweep.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    fig, ax = plt.subplots(figsize=(10, 7))
    r_vals = np.linspace(0.01, 1.0, 200)
    for f1 in (0.2, 0.3, 0.4, 0.5):
        p_vals = (f1 * r_vals) / (2 * r_vals - f1)
        p_vals[(p_vals < 0) | (p_vals > 1.05)] = np.nan
        ax.plot(r_vals, p_vals, color="lightgray", linestyle="--", linewidth=1)
    colors = {"hsv": "coral", "clip": "dodgerblue", "dino": "purple"}
    for method, curve in curves.items():
        ax.plot([c["R"] for c in curve], [c["P"] for c in curve],
                color=colors[method], linewidth=2, label=method)
        op = min(curve, key=lambda c: abs(c["thr"] - CONFIG_THR[method]))
        ax.scatter([op["R"]], [op["P"]], color=colors[method], s=80,
                   edgecolor="black", zorder=5)
        ax.annotate(f"{method} {CONFIG_THR[method]:.2f}", (op["R"], op["P"]),
                    xytext=(6, 6), textcoords="offset points", fontsize=9)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel("Recall по достижимым GT")
    ax.set_ylabel("Precision")
    ax.set_title("In-sample exploratory PR sweeps (OVSD, 0 shot tolerance)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig_path = OUT_DIR / "pr_curves.png"
    fig.savefig(fig_path, dpi=150)
    plt.close()
    print(f"\n{csv_path}\n{fig_path}")


if __name__ == "__main__":
    main()
