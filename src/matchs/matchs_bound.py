from __future__ import annotations

import bisect
import csv
import math
from pathlib import Path


class SceneEvaluator:
    """Evaluate scene-boundary predictions against annotated scene ends."""

    @staticmethod
    def _read_scene_ends(csv_path, end_col="end"):
        path = Path(csv_path)
        if not path.is_file():
            return []
        with path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        if not rows:
            return []
        end_key = next((key for key in rows[0] if key.startswith(end_col)), None)
        if end_key is None:
            raise ValueError(f"No {end_col!r} column in {path}")
        values = [float(row[end_key]) for row in rows]
        if any(not math.isfinite(value) for value in values):
            raise ValueError(f"Non-finite scene end timestamp in {path}")
        if values[0] <= 0 or any(
            right <= left for left, right in zip(values, values[1:])
        ):
            raise ValueError(f"Scene end timestamps must be positive and strictly increasing in {path}")
        return values

    @staticmethod
    def _read_boundaries(csv_path, start_col="start", end_col="end"):
        return SceneEvaluator._read_scene_ends(csv_path, end_col=end_col)[:-1]

    @staticmethod
    def filter_preds_to_gt_range(pred_bounds, gt_bounds):
        """Remove predictions after the final annotated timestamp."""
        if not gt_bounds:
            return list(pred_bounds)
        end = max(gt_bounds)
        return [time for time in pred_bounds if time <= end]

    @staticmethod
    def _load_shots(shots_path):
        path = Path(shots_path)
        if not path.is_file():
            return []
        values = []
        with path.open(newline="", encoding="utf-8") as file:
            for row in csv.reader(file):
                try:
                    value = float(row[0])
                except (ValueError, IndexError):
                    continue
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"Invalid shot timestamp in {path}: {value}")
                values.append(value)
        if any(right <= left for left, right in zip(values, values[1:])):
            raise ValueError(f"Shot timestamps must be strictly increasing in {path}")
        return values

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
    def _reachable_pairs(gt, shots, reach_tol_sec=1.0, scene_end=None):
        """Return maximum one-to-one GT/cut matches within the annotated range."""
        if not math.isfinite(float(reach_tol_sec)) or reach_tol_sec < 0:
            raise ValueError("reach_tol_sec must be finite and >= 0")
        cut_pairs = [
            (index, float(time))
            for index, time in enumerate(shots or [])
            if index > 0 and (scene_end is None or float(time) <= scene_end)
        ]
        if not cut_pairs:
            return []

        ordered_gt = sorted(enumerate(gt), key=lambda item: item[1])
        i = j = 0
        pairs = []
        while i < len(ordered_gt) and j < len(cut_pairs):
            original_index, gt_time = ordered_gt[i]
            cut_index, cut_time = cut_pairs[j]
            delta = gt_time - cut_time
            if abs(delta) <= reach_tol_sec:
                pairs.append((original_index, cut_index))
                i += 1
                j += 1
            elif delta < -reach_tol_sec:
                i += 1
            else:
                j += 1
        return pairs

    @staticmethod
    def _reachable_mask(gt, shots, reach_tol_sec=1.0, scene_end=None):
        """Boolean mask from one-to-one matching to cuts inside the GT range."""
        matched_indices = {
            gt_index for gt_index, _ in SceneEvaluator._reachable_pairs(
                gt, shots, reach_tol_sec, scene_end
            )
        }
        return [index in matched_indices for index in range(len(gt))]

    def _match(self, pred, gt, shots, tol_shots=0, tol_sec=0.0):
        """Maximum-cardinality one-to-one matching on sorted 1D boundaries."""
        if shots and tol_shots is not None:
            pred_values = [
                self._get_shot_idx(value, shots) for value in sorted(pred)
            ]
            gt_values = [
                self._get_shot_idx(value, shots) for value in sorted(gt)
            ]
            tolerance = tol_shots
        else:
            pred_values = sorted(pred)
            gt_values = sorted(gt)
            tolerance = tol_sec

        i = j = tp = 0
        while i < len(pred_values) and j < len(gt_values):
            delta = pred_values[i] - gt_values[j]
            if abs(delta) <= tolerance:
                tp += 1
                i += 1
                j += 1
            elif delta < -tolerance:
                i += 1
            else:
                j += 1

        fp = len(pred) - tp
        fn = len(gt) - tp
        return tp, fp, fn

    def score(
        self, pred_bounds, gt_bounds, shots,
        tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0, scene_end=None,
    ):
        if tol_shots is not None:
            if int(tol_shots) != tol_shots or tol_shots < 0:
                raise ValueError("tol_shots must be a non-negative integer or None")
        if not math.isfinite(float(tol_sec)) or tol_sec < 0:
            raise ValueError("tol_sec must be finite and >= 0")
        if reach_tol_sec is not None and (
            not math.isfinite(float(reach_tol_sec)) or reach_tol_sec < 0
        ):
            raise ValueError("reach_tol_sec must be finite, >= 0, or None")

        pred_bounds = [float(value) for value in pred_bounds]
        gt_bounds = [float(value) for value in gt_bounds]
        shots = [float(value) for value in shots]
        if any(
            not math.isfinite(value) or value < 0
            for value in pred_bounds + gt_bounds + shots
        ):
            raise ValueError("All timestamps must be finite and non-negative")
        if any(right <= left for left, right in zip(shots, shots[1:])):
            raise ValueError("Shot timestamps must be strictly increasing")

        if scene_end is not None:
            scene_end = float(scene_end)
            if not math.isfinite(scene_end) or scene_end <= 0:
                raise ValueError("scene_end must be finite and positive")
            pred_bounds = self.filter_preds_to_gt_range(pred_bounds, [scene_end])

        if reach_tol_sec is None:
            gt_reachable = list(gt_bounds)
            n_reachable = len(gt_bounds)
            ceiling = 1.0 if gt_bounds else 0.0
        else:
            mask = self._reachable_mask(
                gt_bounds, shots, reach_tol_sec, scene_end=scene_end
            )
            gt_reachable = [
                boundary for boundary, reachable in zip(gt_bounds, mask)
                if reachable
            ]
            n_reachable = len(gt_reachable)
            ceiling = n_reachable / len(gt_bounds) if gt_bounds else 0.0

        tp, fp, fn = self._match(
            pred_bounds, gt_reachable, shots, tol_shots, tol_sec
        )
        tp_all, fp_all, fn_all = self._match(
            pred_bounds, gt_bounds, shots, tol_shots, tol_sec
        )

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )
        precision_all = tp_all / (tp_all + fp_all) if tp_all + fp_all else 0.0
        recall_all = tp_all / (tp_all + fn_all) if tp_all + fn_all else 0.0
        f1_all = (
            2 * precision_all * recall_all / (precision_all + recall_all)
            if precision_all + recall_all else 0.0
        )

        return {
            "precision": precision, "recall": recall, "f1": f1,
            "tp": tp, "fp": fp, "fn": fn,
            "n_gt_reachable": n_reachable, "ceiling": ceiling,
            "precision_all": precision_all, "recall_all": recall_all,
            "f1_all": f1_all, "tp_all": tp_all, "fp_all": fp_all,
            "fn_all": fn_all, "n_gt": len(gt_bounds),
            "n_pred": len(pred_bounds), "has_shots": bool(shots),
        }

    def evaluate_all(
        self, gt_dir, pred_dir, shots_dir,
        tol_shots=0, tol_sec=0.0, reach_tol_sec=1.0, clip_preds=True,
    ):
        gt_dir, pred_dir, shots_dir = map(Path, (gt_dir, pred_dir, shots_dir))
        if not gt_dir.is_dir():
            raise FileNotFoundError(f"Ground-truth directory not found: {gt_dir}")

        results = {}
        for gt_path in sorted(gt_dir.glob("*.csv")):
            video = gt_path.stem
            pred_path = pred_dir / f"{video}_data.csv"
            shots_path = shots_dir / f"{video}_shots.csv"

            if not pred_path.is_file():
                raise FileNotFoundError(
                    f"Missing predictions for {video}: {pred_path}. "
                    "Refusing to interpret a missing result as zero detected boundaries."
                )
            if not shots_path.is_file():
                raise FileNotFoundError(
                    f"Missing shot timestamps for {video}: {shots_path}. "
                    "Shot-index evaluation requires the detector output."
                )

            scene_ends = self._read_scene_ends(gt_path)
            if not scene_ends:
                raise ValueError(f"Ground-truth file has no scene rows: {gt_path}")
            gt_bounds = scene_ends[:-1]
            shots = self._load_shots(shots_path)
            if len(shots) < 2:
                raise ValueError(
                    f"Invalid or empty shot timestamps for {video}: {shots_path}"
                )
            pred_bounds = self._read_boundaries(pred_path)
            scene_end = scene_ends[-1] if clip_preds and scene_ends else None
            results[video] = self.score(
                pred_bounds, gt_bounds, shots,
                tol_shots=tol_shots, tol_sec=tol_sec,
                reach_tol_sec=reach_tol_sec, scene_end=scene_end,
            )
        return results
