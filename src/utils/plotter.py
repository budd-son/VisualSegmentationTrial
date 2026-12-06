"""Графики результатов. Читают таблицы, которые пишет ev_all.py (results/<корпус>/metrics_tol*.csv).

  plot_pr        PR-диаграмма: все методы, baseline и случайный выбор (полые крестики) на одном графике;
                 методы с учётом речи и без показаны разными цветами.
  plot_f1_bars   F1 по методам с 95% доверительными интервалами и уровнем случайного выбора.
  plot_timeline  предсказания по одному фильму: разметка и границы каждого метода на временной шкале
                 (зелёные = совпали с достижимой границей, красные = ложные).
"""
import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")                       # без окон: график сохраняется в файл и не блокирует пайплайн
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.eval_utils import (GROUP_TITLES, classify, has_speech, load_bounds, load_scene_ends, load_shots,
                                   nearest_idx)

# цвет и маркер группы
STYLE = {
    "baseline":      dict(color="#7f7f7f", marker="s"),
    "old":           dict(color="#1f77b4", marker="o"),
    "old_speech":    dict(color="#17becf", marker="o"),
    "window":        dict(color="#ff9f1c", marker="D"),
    "combo":         dict(color="#9467bd", marker="^"),
    "fusion":        dict(color="#d62728", marker="*"),
    "fusion_speech": dict(color="#8c1c63", marker="*"),
    "other":         dict(color="#333333", marker="v"),
}
BASELINE_MARKERS = {"allcuts": "s", "grid": "P", "random": "X"}


def read_metrics(ds, tol):
    path = ds.results_dir / f"metrics_tol{tol}.csv"
    if not path.exists():
        return None
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            for k in ("P", "R", "F1", "F1_lo", "F1_hi", "rand_P", "rand_R", "rand_F1", "lift", "ceiling"):
                r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
            rows.append(r)
    return rows


def _f1_isolines(ax):
    r = np.linspace(0.01, 1.0, 300)
    for f1 in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        with np.errstate(divide="ignore", invalid="ignore"):
            p = f1 * r / (2 * r - f1)
        ok = (p >= 0) & (p <= 1.0) & (r > f1 / 2)
        ax.plot(r[ok], p[ok], color="lightgray", linestyle="--", lw=0.9, zorder=1)
        if ok.any():
            j = np.where(ok)[0][-1]
            ax.text(min(r[j], 0.97), p[j] + 0.005, f"F1={f1}", color="gray", fontsize=8)


def _place_labels(fig, ax, pts):
    """Подписи точек без наложений: для каждой пробуем несколько смещений, берём то, что меньше всего пересекается
    с уже поставленными подписями и с маркерами."""
    from matplotlib.transforms import Bbox
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    marks = []
    for x, y, *_ in pts:
        px, py = ax.transData.transform((x, y))
        marks.append(Bbox.from_extents(px - 11, py - 11, px + 11, py + 11))
    cands = [(9, 8, "left"), (9, -16, "left"), (-9, 8, "right"), (-9, -16, "right"), (9, 28, "left"), (-9, 28, "right"),
             (9, -36, "left"), (-9, -36, "right"), (46, 0, "left"), (-46, 0, "right"), (60, 20, "left"), (-60, 20, "right")]
    placed = []
    for n, (x, y, label, bold) in enumerate(sorted(pts, key=lambda p: -p[1])):
        best = None
        for dx, dy, ha in cands:
            t = ax.annotate(label, (x, y), xytext=(dx, dy), textcoords="offset points", ha=ha, fontsize=9,
                            fontweight="bold" if bold else "normal", zorder=6,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color="gray") if abs(dx) > 20 or abs(dy) > 20 else None)
            bb = t.get_window_extent(rend)
            score = sum(bb.overlaps(b) for b in placed) * 3 + sum(bb.overlaps(m) for m in marks)
            if best is None or score < best[0]:
                if best is not None:
                    best[1].remove()
                best = (score, t, bb)
            else:
                t.remove()
            if best[0] == 0:
                break
        placed.append(best[2])


def plot_pr(ds, tol, out_path):
    rows = read_metrics(ds, tol)
    if not rows:
        print(f"[plot] {ds.name}: нет metrics_tol{tol}.csv (сначала ev_all.py)")
        return False
    fig, ax = plt.subplots(figsize=(15.5, 8.5))
    _f1_isolines(ax)
    used_groups, label_pts = [], []
    for r in rows:
        st = STYLE.get(r["group"], STYLE["other"])
        marker = BASELINE_MARKERS.get(r["method"], st["marker"]) if r["group"] == "baseline" else st["marker"]
        big = r["group"] in ("fusion", "fusion_speech")
        ax.scatter(r["R"], r["P"], s=420 if big else 130, marker=marker, color=st["color"], edgecolor="black",
                   linewidth=0.9, zorder=5)
        # случайный выбор с тем же числом границ: полый крестик и тонкая линия к методу
        if r["group"] != "baseline" and not np.isnan(r["rand_R"]):
            ax.plot([r["R"], r["rand_R"]], [r["P"], r["rand_P"]], color=st["color"], lw=0.6, ls=":", alpha=0.6, zorder=2)
            ax.scatter(r["rand_R"], r["rand_P"], s=55, marker="x", color=st["color"], alpha=0.8, zorder=3)
        label_pts.append((r["R"], r["P"], r["label"], big))
        if r["group"] not in used_groups:
            used_groups.append(r["group"])
    handles = [plt.Line2D([0], [0], marker=STYLE[g]["marker"] if g != "baseline" else "s", color="w",
                          markerfacecolor=STYLE[g]["color"], markeredgecolor="black", markersize=12 if "fusion" in g else 9,
                          label=GROUP_TITLES.get(g, g)) for g in used_groups if g in STYLE]
    handles.append(plt.Line2D([0], [0], marker="x", color="gray", lw=0, markersize=9,
                              label="случайный выбор с тем же числом границ"))
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=10, framealpha=0.95)
    ceil = rows[0]["ceiling"]
    ax.axvline(ceil, color="k", lw=0.8, ls="-.", alpha=0.5)
    ax.text(ceil - 0.005, 0.01, f"потолок полноты {ceil:.2f}", rotation=90, ha="right", va="bottom", fontsize=8, color="gray")
    ax.set(xlim=(0, 1.12), ylim=(0, max(0.6, max(r["P"] for r in rows) + 0.08)))
    ax.set_xlabel("Recall (полнота), достижимые границы", fontsize=12)
    ax.set_ylabel("Precision (точность)", fontsize=12)
    ax.set_title(f"{ds.name.upper()}: сравнение методов, допуск ±{tol} шот", fontsize=14, fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _place_labels(fig, ax, label_pts)
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return True


def plot_f1_bars(ds, tol, out_path):
    rows = read_metrics(ds, tol)
    if not rows:
        return False
    rows = sorted(rows, key=lambda r: r["F1"])
    fig, ax = plt.subplots(figsize=(11, 0.42 * len(rows) + 2.2))
    y = np.arange(len(rows))
    for i, r in enumerate(rows):
        st = STYLE.get(r["group"], STYLE["other"])
        ax.barh(i, r["F1"], color=st["color"], edgecolor="black", linewidth=0.6,
                hatch="//" if has_speech(r["method"]) else None, alpha=0.9)
        ax.errorbar(r["F1"], i, xerr=[[r["F1"] - r["F1_lo"]], [r["F1_hi"] - r["F1"]]], color="black", capsize=3, lw=1)
        ax.text(r["F1_hi"] + 0.008, i, f"{r['F1']:.2f}", va="center", fontsize=9)
        if r["group"] != "baseline" and not np.isnan(r["rand_F1"]):
            ax.plot([r["rand_F1"]] * 2, [i - 0.4, i + 0.4], color="gray", lw=2)       # уровень случайного выбора
    ax.set_yticks(y)
    ax.set_yticklabels([r["label"] for r in rows], fontsize=10)
    seen = []
    for r in rows[::-1]:
        if r["group"] not in seen:
            seen.append(r["group"])
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=STYLE.get(g, STYLE["other"])["color"], ec="black",
                                     hatch="//" if g in ("old_speech", "fusion_speech") else None,
                                     label=GROUP_TITLES.get(g, g)) for g in seen], loc="lower right", fontsize=9)
    ax.set_xlabel("F1 (95% доверительный интервал по видео); серая черта = случайный выбор с тем же числом границ")
    ax.set_title(f"{ds.name.upper()}: F1 по методам, допуск ±{tol} шот (штриховка = с учётом речи)", fontweight="bold")
    ax.grid(axis="x", alpha=0.3)
    ax.set_xlim(0, max(r["F1_hi"] for r in rows) + 0.1)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return True


def _reachable_idx(gt, shots, reach_tol):
    out = {}
    for g in gt:
        j = nearest_idx(g, shots)
        out[g] = j if abs(shots[j] - g) <= reach_tol else None
    return out


def plot_timeline(ds, video, out_path, methods=None, reach_tol=1.0):
    """Один фильм: разметка и предсказания каждого метода на временной шкале."""
    ends = load_scene_ends(ds.gt_dir / f"{video}.csv")
    shots = load_shots(ds.shots_dir / f"{video}_shots.csv")
    if len(ends) < 2 or not shots:
        return False
    gt, scene_end = ends[:-1], ends[-1]
    reach = _reachable_idx(gt, shots, reach_tol)
    reach_set = {j for j in reach.values() if j is not None}

    if methods is None:
        methods = [p.name.replace("result_", "", 1) for p in sorted(ds.base.glob("result_*"))
                   if (p / f"{video}_data.csv").exists()]
        methods = [m for m in methods if m not in ("allcuts", "grid")]          # слишком плотные для шкалы
    order = ["old", "old_speech", "window", "combo", "fusion", "fusion_speech", "other", "baseline"]
    methods.sort(key=lambda m: (order.index(classify(m)[0]), m))

    fig, ax = plt.subplots(figsize=(17, 0.55 * (len(methods) + 1) + 1.6))
    lanes = ["разметка"] + methods
    for g in gt:                                                                  # тонкие направляющие по разметке
        ax.axvline(g / 60, color="black", lw=0.5, alpha=0.12, zorder=0)
    for g, j in reach.items():                                                    # дорожка разметки
        ax.plot([g / 60] * 2, [-0.35, 0.35], color="black" if j is not None else "#bbbbbb", lw=2.2)
        if j is None:
            ax.plot(g / 60, 0, marker="x", color="#999999", ms=7)
    for row, m in enumerate(methods, 1):
        pred = [t for t in load_bounds(ds.result_dir(m) / f"{video}_data.csv") if t <= scene_end]
        idx = [nearest_idx(t, shots) for t in pred]
        tp = sum(1 for j in set(idx) if j in reach_set)
        p = tp / len(idx) if idx else 0.0
        r = tp / len(reach_set) if reach_set else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        for t, j in zip(pred, idx):
            ax.plot([t / 60] * 2, [row - 0.35, row + 0.35], color="#2ca02c" if j in reach_set else "#d62728", lw=1.6)
        lanes[row] = f"{classify(m)[1]}  (F1 {f1:.2f}, P {p:.2f}, R {r:.2f}, границ {len(pred)})"
    ax.set_yticks(range(len(lanes)))
    ax.set_yticklabels(lanes, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, scene_end / 60)
    ax.set_xlabel("время, мин   (чёрные = достижимая граница разметки, серый × = недостижимая; "
                  "зелёные = верно найдено, красные = ложные)")
    ax.set_title(f"{ds.name.upper()} / {video}: предсказания методов (допуск 0 шотов)", fontweight="bold")
    ax.grid(axis="x", alpha=0.2)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return True
