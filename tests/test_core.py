import unittest

import numpy as np

from src.histogram_method.similarity import similarity
from src.histogram_method.group_by_hist import (
    boundary_scores,
    group_shots_by_hist,
    select_boundaries,
)
from src.matchs.matchs_bound import SceneEvaluator


def _shot(start, end, signature):
    return {
        "start_time": float(start),
        "end_time": float(end),
        "signature": signature,
    }


class SimilarityTests(unittest.TestCase):
    def test_hsv_similarity_uses_mean_not_max(self):
        first = [
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([0.0, 1.0], dtype=np.float32),
        ]
        second = [
            np.array([1.0, 0.0], dtype=np.float32),
            np.array([1.0, 0.0], dtype=np.float32),
        ]
        self.assertAlmostEqual(similarity(first, second, "hsv"), 0.5)

    def test_embedding_similarity_uses_mean_cosine(self):
        first = np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32)
        second = np.array([[1.0, 0.0], [1.0, 0.0]], dtype=np.float32)
        self.assertAlmostEqual(similarity(first, second, "clip"), 0.0, places=6)

    def test_mismatched_dimensions_raise(self):
        with self.assertRaises(ValueError):
            similarity([[1.0, 0.0]], [[1.0, 0.0, 0.0]], "hsv")


class GroupingTests(unittest.TestCase):
    def test_context_boundary_score_and_grouping(self):
        a = [np.array([1.0, 0.0], dtype=np.float32)]
        b = [np.array([0.0, 1.0], dtype=np.float32)]
        shots = [
            _shot(0, 1, a),
            _shot(1, 2, a),
            _shot(2, 3, b),
            _shot(3, 4, b),
        ]
        scores = boundary_scores(shots, method="hsv", window=1)
        self.assertEqual(len(scores), 3)
        self.assertAlmostEqual(scores[0], 1.0)
        self.assertAlmostEqual(scores[1], 0.0)
        self.assertAlmostEqual(scores[2], 1.0)

        self.assertEqual(select_boundaries(scores, threshold=0.5), [2])
        scenes = group_shots_by_hist(
            shots, threshold=0.5, lookback=1, method="hsv"
        )
        self.assertEqual(len(scenes), 2)
        self.assertEqual(scenes[0]["start_time"], 0.0)
        self.assertEqual(scenes[0]["end_time"], 2.0)
        self.assertEqual(scenes[1]["start_time"], 2.0)
        self.assertEqual(scenes[1]["end_time"], 4.0)

    def test_missing_signature_fails_explicitly(self):
        a = [np.array([1.0, 0.0], dtype=np.float32)]
        shots = [_shot(0, 1, a), _shot(1, 2, None)]
        with self.assertRaises(ValueError):
            boundary_scores(shots, method="hsv", window=1)


class EvaluatorTests(unittest.TestCase):
    def setUp(self):
        self.evaluator = SceneEvaluator()
        self.shots = [0.0, 10.0, 20.0, 30.0, 40.0]

    def test_time_matching_maximizes_one_to_one_matches(self):
        tp, fp, fn = self.evaluator._match(
            [1.0, 2.0], [0.0, 1.5], [],
            tol_shots=None, tol_sec=1.0,
        )
        self.assertEqual((tp, fp, fn), (2, 0, 0))

    def test_strict_shot_tolerance(self):
        result = self.evaluator.score(
            [10.0], [10.2], self.shots,
            tol_shots=0, reach_tol_sec=1.0,
        )
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)
        self.assertEqual(result["fn"], 0)

    def test_time_tolerance_is_real_seconds(self):
        too_strict = self.evaluator.score(
            [10.0], [10.2], self.shots,
            tol_shots=None, tol_sec=0.1, reach_tol_sec=3.0,
        )
        wide_enough = self.evaluator.score(
            [10.0], [10.2], self.shots,
            tol_shots=None, tol_sec=0.3, reach_tol_sec=3.0,
        )
        self.assertEqual(too_strict["tp"], 0)
        self.assertEqual(wide_enough["tp"], 1)

    def test_initial_frame_is_not_a_candidate_cut(self):
        mask = self.evaluator._reachable_mask([0.5, 10.2], [0.0, 10.0, 20.0], 1.0)
        self.assertEqual(mask, [False, True])

    def test_each_detected_cut_makes_at_most_one_gt_reachable(self):
        mask = self.evaluator._reachable_mask(
            [9.5, 10.5], [0.0, 10.0, 20.0], 1.0
        )
        self.assertEqual(mask, [True, False])

    def test_unreachable_gt_is_reported_in_ceiling(self):
        result = self.evaluator.score(
            [10.0], [12.0], self.shots,
            tol_shots=0, reach_tol_sec=1.0,
        )
        self.assertEqual(result["ceiling"], 0.0)
        self.assertEqual(result["n_gt_reachable"], 0)
        self.assertEqual(result["tp"], 0)
        self.assertEqual(result["fp"], 1)

    def test_cut_after_annotation_end_does_not_raise_recall_ceiling(self):
        result = self.evaluator.score(
            [20.0], [18.5], self.shots,
            tol_shots=0, reach_tol_sec=1.0, scene_end=19.0,
        )
        self.assertEqual(result["ceiling"], 0.0)
        self.assertEqual(result["n_pred"], 0)
        self.assertEqual(result["tp"], 0)

    def test_predictions_after_annotation_end_are_clipped(self):
        result = self.evaluator.score(
            [10.0, 40.0], [10.2], self.shots,
            tol_shots=0, reach_tol_sec=1.0, scene_end=30.0,
        )
        self.assertEqual(result["n_pred"], 1)
        self.assertEqual(result["tp"], 1)
        self.assertEqual(result["fp"], 0)


if __name__ == "__main__":
    unittest.main()
