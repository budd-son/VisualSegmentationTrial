import csv
import bisect
from pathlib import Path


class SceneEvaluator:
    def __init__(self):
        pass

    @staticmethod
    def _read_boundaries(csv_path, start_col="start", end_col="end"):
        boundaries = []
        if not Path(csv_path).exists():
            return boundaries
        with open(csv_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            if not rows:
                return boundaries
            ek = next((k for k in rows[0] if k.startswith(end_col)), None)
            if not ek:
                raise KeyError(f"Нет колонки {end_col} в {csv_path}")
            for row in rows[:-1]:
                boundaries.append(float(row[ek]))
        return boundaries

    @staticmethod
    def _load_shots(shots_path):
        shots = []
        if not Path(shots_path).exists():
            return shots
        with open(shots_path, encoding="utf-8") as f:
            for r in csv.reader(f):
                try:
                    shots.append(float(r[0]))
                except (ValueError, IndexError):
                    pass
        return sorted(set(shots))

    @staticmethod
    def _get_shot_idx(time, shots):
        if not shots:
            return -1
        idx = bisect.bisect_left(shots, time)
        if idx == 0:
            return 0
        if idx == len(shots):
            return len(shots) - 1
        return idx if shots[idx] - time < time - shots[idx - 1] else idx - 1

    @staticmethod
    def _reachable_mask(gt, shots, reach_tol_sec=1.0):
        """True для GT-границ, у которых ближайший шот в пределах reach_tol_sec."""
        if not shots:
            # Без shots определить достижимость нельзя — считаем всё «неизвестным»,
            # т.е. НЕ отбрасываем (None означает «не фильтровать»).
            return None
        mask = []
        for g in gt:
            idx = SceneEvaluator._get_shot_idx(g, shots)
            mask.append(abs(shots[idx] - g) <= reach_tol_sec)
        return mask


    def _match(self, pred, gt, shots, tol_shots=0, tol_sec=0.0):
        tp = 0
        matched_gt = set()

        if shots:
            pred_idx = [self._get_shot_idx(p, shots) for p in sorted(pred)]
            gt_idx = [self._get_shot_idx(g, shots) for g in sorted(gt)]

            for p_i in pred_idx:
                best_j, best_d = None, 10 ** 9
                for j, g_i in enumerate(gt_idx):
                    if j in matched_gt:
                        continue
                    d = abs(p_i - g_i)
                    if d < best_d:
                        best_d, best_j = d, j
                if best_d <= tol_shots:
                    matched_gt.add(best_j)
                    tp += 1
        else:
            for p in sorted(pred):
                best_j, best_d = None, 10 ** 9
                for j, g in enumerate(sorted(gt)):
                    if j in matched_gt:
                        continue
                    d = abs(p - g)
                    if d < best_d:
                        best_d, best_j = d, j
                if best_d <= tol_sec:
                    matched_gt.add(best_j)
                    tp += 1

        fp = len(pred) - tp
        fn = len(gt) - tp
        return tp, fp, fn

    def evaluate_all(self, gt_dir, pred_dir, shots_dir,
                     tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0):
        """
        reach_tol_sec:
            порог «достижимости» GT-границы (сек). GT достижима, если рядом
            есть шот в пределах этого порога.
            None — не фильтровать (старое поведение, recall по всем GT).
        """
        gt_dir, pred_dir, shots_dir = Path(gt_dir), Path(pred_dir), Path(shots_dir)
        results = {}

        for gt_path in sorted(gt_dir.glob("*.csv")):
            video = gt_path.stem
            pred_path = pred_dir / f"{video}_data.csv"
            shots_path = shots_dir / f"{video}_shots.csv"

            gt_bounds = self._read_boundaries(str(gt_path), "start", "end")
            shots = self._load_shots(str(shots_path))

            pred_bounds = (
                self._read_boundaries(str(pred_path), "start", "end")
                if pred_path.exists() else []
            )

            # --- достижимые GT (или все, если фильтр отключён / shots нет) ---
            mask = self._reachable_mask(gt_bounds, shots, reach_tol_sec) \
                if reach_tol_sec is not None else None
            if mask is None:
                gt_reach = list(gt_bounds)
                n_reach = len(gt_bounds)
                ceiling = 1.0 if gt_bounds else 0.0
            else:
                gt_reach = [g for g, m in zip(gt_bounds, mask) if m]
                n_reach = len(gt_reach)
                ceiling = (n_reach / len(gt_bounds)) if gt_bounds else 0.0

            # --- честный матчинг (только по достижимым GT) ---
            tp, fp, fn = self._match(pred_bounds, gt_reach, shots, tol_shots, tol_sec)

            # --- старый матчинг по всем GT (для сравнения) ---
            tp_all, fp_all, fn_all = self._match(
                pred_bounds, gt_bounds, shots, tol_shots, tol_sec
            )

            p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

            p_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
            r_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
            f1_all = 2 * p_all * r_all / (p_all + r_all) if (p_all + r_all) > 0 else 0.0

            results[video] = {
                # честные (только по достижимым)
                "precision": p, "recall": r, "f1": f1,
                "tp": tp, "fp": fp, "fn": fn,
                "n_gt_reachable": n_reach,
                "ceiling": ceiling,
                # старые (по всем GT, ближайший шот) — для сравнения
                "precision_all": p_all, "recall_all": r_all, "f1_all": f1_all,
                "tp_all": tp_all, "fp_all": fp_all, "fn_all": fn_all,
                # общие
                "n_gt": len(gt_bounds),
                "n_pred": len(pred_bounds),
                "has_shots": bool(shots),
            }

        return results