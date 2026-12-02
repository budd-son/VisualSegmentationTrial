import sys
import random
from pathlib import Path

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.matchs.matchs_bound import SceneEvaluator


# ─────────────────────────────────────────────────────────── утилиты
def load_bounds(path: Path | str) -> list[float]:
    ends = load_scene_ends(path)
    return ends[:-1]


def load_scene_ends(path: Path | str) -> list[float]:
    import csv
    p = Path(path)
    if not p.exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows:
        return []
    ek = next(k for k in rows[0] if k.startswith("end"))
    return [float(r[ek]) for r in rows]


def load_shots(path: Path | str) -> list[float]:
    import csv
    p = Path(path)
    if not p.exists():
        return []
    out = []
    for r in csv.reader(open(p, encoding="utf-8")):
        try:
            out.append(float(r[0]))
        except (ValueError, IndexError):
            pass
    return sorted(set(out))


def nearest_idx(t: float, s: list[float]) -> int:
    import bisect
    i = bisect.bisect_left(s, t)
    if i == 0:
        return 0
    if i == len(s):
        return len(s) - 1
    return i if s[i] - t < t - s[i - 1] else i - 1


def match_count(pred_idx: list[int], gt_idx: list[int], tol: int) -> int:
    used: set[int] = set()
    tp = 0
    for p in pred_idx:
        best, bd = None, 10 ** 9
        for j, g in enumerate(gt_idx):
            if j in used:
                continue
            d = abs(p - g)
            if d < bd:
                bd, best = d, j
        if bd <= tol:
            used.add(best)
            tp += 1
    return tp


# ───────────────────────────────────────────── поиск методов
def discover_methods(data_dir: Path):
    methods = {}
    for p in sorted(data_dir.glob("result_*")):
        if p.is_dir():
            methods[p.name.replace("result_", "")] = str(p)
    return methods


# ───────────────────────────────────────────── random baseline
def random_baseline_summary(gt_dir, pred_dir, shots_dir, tol,
                            reach_tol_sec=1.0, n_iter=200, seed=0):
    """Случайный baseline с бюджетом = число предсказаний метода.

    GT фильтруются по достижимым (≤ reach_tol_sec от ближайшего шота),
    чтобы lift был сравним с честным recall.
    """
    rng = random.Random(seed)
    gt_path, pred_path, shots_path = Path(gt_dir), Path(pred_dir), Path(shots_dir)

    NP = NG = 0
    ps, rs, f1s = [], [], []

    for gcsv in sorted(gt_path.glob("*.csv")):
        name = gcsv.stem
        g_bounds = load_bounds(gcsv)
        s = load_shots(shots_path / f"{name}_shots.csv")
        if not s or not g_bounds:
            continue

        # оставляем только достижимые GT
        g_reach = [g for g in g_bounds
                   if abs(s[nearest_idx(g, s)] - g) <= reach_tol_sec]
        if not g_reach:
            continue
        G = [nearest_idx(t, s) for t in sorted(g_reach)]

        pcsv = pred_path / f"{name}_data.csv"
        scene_ends = load_scene_ends(gcsv)
        t_max = scene_ends[-1] if scene_ends else None
        pred_times = load_bounds(pcsv) if pcsv.exists() else []
        if t_max is not None:
            pred_times = [t for t in pred_times if t <= t_max]
        P = [nearest_idx(t, s) for t in sorted(pred_times)]

        NP += len(P)
        NG += len(G)

        k = min(len(P), len(s) - 1)
        if k <= 0:
            ps.append(0.0); rs.append(0.0); f1s.append(0.0)
            continue

        tp_iters = []
        for _ in range(n_iter):
            pr = sorted(rng.sample(range(1, len(s)), k))
            tp_iters.append(match_count(pr, G, tol))
        tp = sum(tp_iters) / len(tp_iters)

        p = tp / len(P) if P else 0.0
        r = tp / len(G) if G else 0.0
        f = 2 * p * r / (p + r) if (p + r) else 0.0
        ps.append(p); rs.append(r); f1s.append(f)

    return {
        "P":  sum(ps) / len(ps)   if ps   else 0.0,
        "R":  sum(rs) / len(rs)   if rs   else 0.0,
        "F1": sum(f1s) / len(f1s) if f1s  else 0.0,
        "NP": NP, "NG": NG,
    }


# ───────────────────────────────────────────── оценка
def run_eval(tolerance, gt_dir, methods, shots_dir,
             exclude=frozenset(), reach_tol_sec=1.0):
    print(f"\n{'=' * 60}\n ОЦЕНКА (допуск ±{tolerance} шот)\n{'=' * 60}\n")
    ev = SceneEvaluator()
    all_results = {}

    for method, pred_dir in methods.items():
        res = ev.evaluate_all(
            gt_dir=gt_dir, pred_dir=pred_dir, shots_dir=shots_dir,
            tol_shots=tolerance, reach_tol_sec=reach_tol_sec,
        )
        if exclude:
            res = {k: v for k, v in res.items() if k not in exclude}
        all_results[method] = res

    methods_list = list(all_results.keys())
    videos = sorted(set(v for r in all_results.values() for v in r.keys()))
    col_w = 32

    # ── заголовок ──
    header = f"{'video':<24} | " + " | ".join(f"{m:^{col_w}}" for m in methods_list)
    print(header)
    print("-" * len(header))

    # ── по фильмам ──
    for v in videos:
        if v in exclude:
            continue
        cells = []
        for m in methods_list:
            r = all_results[m].get(v)
            if not r:
                cells.append(f"{'—':^{col_w}}")
            else:
                ceil_txt = f" ceil={r['ceiling']:.2f}" if r["ceiling"] < 0.999 else ""
                cells.append(
                    f"P={r['precision']:.2f} R={r['recall']:.2f} "
                    f"F1={r['f1']:.2f}{ceil_txt}"
                )
        print(f"{v:<24} | " + " | ".join(cells))

    # ── потолок (по всем достижимым) ──
    first_m = methods_list[0]
    n_gt_total    = sum(r["n_gt"]           for r in all_results[first_m].values())
    n_reach_total = sum(r["n_gt_reachable"] for r in all_results[first_m].values())
    ceiling_total = (n_reach_total / n_gt_total) if n_gt_total else 0.0

    print("-" * len(header))
    ceil_cell = f"{ceiling_total:.2f} [{n_reach_total}/{n_gt_total}]"
    print(f"{'ДОСТИЖИМО (≤%gs)' % reach_tol_sec:<24} | "
          + " | ".join(f"{ceil_cell:^{col_w}}" for _ in methods_list))

    # ── СУММА (micro) ──
    print("-" * len(header))
    micro_cells = []
    micro_f1_by_method = {}
    for m in methods_list:
        tp = sum(r["tp"] for r in all_results[m].values())
        fp = sum(r["fp"] for r in all_results[m].values())
        fn = sum(r["fn"] for r in all_results[m].values())
        p  = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rr = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * rr / (p + rr) if (p + rr) > 0 else 0.0
        micro_f1_by_method[m] = f1
        micro_cells.append(
            f"P={p:.2f} R={rr:.2f} F1={f1:.2f} "
            f"ceil={ceiling_total:.2f} [{tp}/{fp}/{fn}]"
        )
    print(f"{'СУММА (micro)':<24} | " + " | ".join(micro_cells))

    # ── СЛУЧАЙНЫЙ BASELINE ──
    print("-" * len(header))
    rb_cells = []
    for m in methods_list:
        rb = random_baseline_summary(
            gt_dir=gt_dir, pred_dir=methods[m], shots_dir=shots_dir,
            tol=tolerance, reach_tol_sec=reach_tol_sec, n_iter=200, seed=0,
        )
        lift = (micro_f1_by_method[m] / rb["F1"]) if rb["F1"] > 0 else 0.0
        rb_cells.append(
            f"P={rb['P']:.2f} R={rb['R']:.2f} F1={rb['F1']:.2f} "
            f"(lift x{lift:.1f}) [{rb['NP']}/{rb['NG']}]"
        )
    print(f"{'СЛУЧАЙНЫЙ baseline':<24} | " + " | ".join(rb_cells))


# ───────────────────────────────────────────── main
def main():
    data_dir  = PROJECT_ROOT / "data"
    gt_dir    = data_dir / "ground_truth"   # ← если у вас data/output, поменяйте
    shots_dir = data_dir / "shots"

    EXCLUDE = {"Honey", "Lord_Meia"}
    REACH_TOL_SEC = 1.0

    methods = discover_methods(data_dir)
    if not methods:
        print("Нет папок result_*")
        return

    print(f"Найдены методы: {list(methods.keys())}")
    print(f"Исключены: {sorted(EXCLUDE) or '—'}")
    print(f"Порог достижимости GT: ≤{REACH_TOL_SEC} с от ближайшего шота")

    run_eval(0, str(gt_dir), methods, str(shots_dir),
             exclude=EXCLUDE, reach_tol_sec=REACH_TOL_SEC)
    run_eval(1, str(gt_dir), methods, str(shots_dir),
             exclude=EXCLUDE, reach_tol_sec=REACH_TOL_SEC)


if __name__ == "__main__":
    main()