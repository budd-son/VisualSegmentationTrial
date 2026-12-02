import csv
import bisect
from pathlib import Path


class SceneEvaluator:
    def __init__(self):
        pass

    @staticmethod
    def _read_scene_ends(csv_path, end_col="end"):
        """Все end-времена сцен, включая последнюю (конец размеченного фильма)."""
        if not Path(csv_path).exists():
            return []
        with open(csv_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return []
        ek = next((k for k in rows[0] if k.startswith(end_col)), None)
        if not ek:
            raise KeyError(f"Нет колонки {end_col} в {csv_path}")
        return [float(row[ek]) for row in rows]

    @staticmethod
    def _read_boundaries(csv_path, start_col="start", end_col="end"):
        ends = SceneEvaluator._read_scene_ends(csv_path, end_col=end_col)
        return ends[:-1]

    @staticmethod
    def filter_preds_to_gt_range(pred_bounds, gt_bounds):
        """Оставить предсказания не позже конца последней GT-сцены.

        gt_bounds — end-времена сцен (достаточно передать одно число:
        конец последней сцены). Границы в титрах после разметки не считаются.
        """
        if not gt_bounds:
            return list(pred_bounds)
        t_max = max(gt_bounds)
        return [t for t in pred_bounds if t <= t_max]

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
        """True для GT-границ, у которых ближайший шот в пределах reach_tol_sec.

        None — шотов нет, достижимость неизвестна (вызывающий считает recall
        по всем GT и ставит ceiling = 0).
        """
        if not shots:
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

    def score(self, pred_bounds, gt_bounds, shots,
              tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0, scene_end=None):
        """Одна пара предсказание/разметка.

        scene_end: конец последней GT-сцены. Предсказания позже него
        (титры) не входят в precision. None — не обрезать.
        reach_tol_sec is None — recall по всем GT (старое поведение).
        Если шотов нет, reachability неизвестна: recall по всем GT, ceiling = 0.
        """
        pred_bounds = list(pred_bounds)
        gt_bounds = list(gt_bounds)
        if scene_end is not None:
            pred_bounds = self.filter_preds_to_gt_range(pred_bounds, [scene_end])

        mask = self._reachable_mask(gt_bounds, shots, reach_tol_sec) \
            if reach_tol_sec is not None else None
        if reach_tol_sec is None:
            gt_reach = list(gt_bounds)
            n_reach = len(gt_bounds)
            ceiling = 1.0 if gt_bounds else 0.0
        elif mask is None:
            gt_reach = list(gt_bounds)
            n_reach = 0
            ceiling = 0.0
        else:
            gt_reach = [g for g, m in zip(gt_bounds, mask) if m]
            n_reach = len(gt_reach)
            ceiling = (n_reach / len(gt_bounds)) if gt_bounds else 0.0

        tp, fp, fn = self._match(pred_bounds, gt_reach, shots, tol_shots, tol_sec)
        tp_all, fp_all, fn_all = self._match(
            pred_bounds, gt_bounds, shots, tol_shots, tol_sec
        )

        p = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        r = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0

        p_all = tp_all / (tp_all + fp_all) if (tp_all + fp_all) > 0 else 0.0
        r_all = tp_all / (tp_all + fn_all) if (tp_all + fn_all) > 0 else 0.0
        f1_all = 2 * p_all * r_all / (p_all + r_all) if (p_all + r_all) > 0 else 0.0

        return {
            "precision": p, "recall": r, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
            "n_gt_reachable": n_reach,
            "ceiling": ceiling,
            "precision_all": p_all, "recall_all": r_all, "f1_all": f1_all,
            "tp_all": tp_all, "fp_all": fp_all, "fn_all": fn_all,
            "n_gt": len(gt_bounds),
            "n_pred": len(pred_bounds),
            "has_shots": bool(shots),
        }

    def evaluate_all(self, gt_dir, pred_dir, shots_dir,
                     tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0,
                     clip_preds=True):
        """
        reach_tol_sec:
            порог «достижимости» GT-границы (сек). GT достижима, если рядом
            есть шот в пределах этого порога.
            None — не фильтровать (старое поведение, recall по всем GT).
        clip_preds:
            отбросить предсказания позже конца последней GT-сцены
            (титры после разметки не входят в FP).
        """
        gt_dir, pred_dir, shots_dir = Path(gt_dir), Path(pred_dir), Path(shots_dir)
        results = {}

        for gt_path in sorted(gt_dir.glob("*.csv")):
            video = gt_path.stem
            pred_path = pred_dir / f"{video}_data.csv"
            shots_path = shots_dir / f"{video}_shots.csv"

            scene_ends = self._read_scene_ends(str(gt_path))
            gt_bounds = scene_ends[:-1]
            shots = self._load_shots(str(shots_path))
            pred_bounds = (
                self._read_boundaries(str(pred_path), "start", "end")
                if pred_path.exists() else []
            )
            scene_end = scene_ends[-1] if (clip_preds and scene_ends) else None
            results[video] = self.score(
                pred_bounds, gt_bounds, shots,
                tol_shots=tol_shots, tol_sec=tol_sec,
                reach_tol_sec=reach_tol_sec, scene_end=scene_end,
            )

        return results