"""Scene grouping from shot-level visual signatures.

A candidate scene boundary is evaluated by comparing a window of shots on
its left with a window on its right. Low mean similarity indicates a boundary.
No minimum-scene-duration or minimum-shot-count rule is applied.
"""
from __future__ import annotations

import math
from src.histogram_method.similarity import similarity


def _make_scene(shots):
    if not shots:
        raise ValueError("Cannot create a scene from an empty shot list")
    start = float(shots[0]["start_time"])
    end = float(shots[-1]["end_time"])
    return {
        "start_time": start,
        "end_time": end,
        "duration": max(0.0, end - start),
        "cuts": len(shots),
    }


def boundary_scores(shots_with_sigs, method="hsv", window=3):
    """Return one mean-similarity score for every cut between adjacent shots.

    Result index i-1 corresponds to the boundary between shots i-1 and i.
    The left and right contexts contain up to window shots each.
    """
    if int(window) != window or window < 1:
        raise ValueError("window must be a positive integer")

    previous_end = None
    for index, shot in enumerate(shots_with_sigs):
        try:
            start = float(shot["start_time"])
            end = float(shot["end_time"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid shot interval at index {index}") from exc
        if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
            raise ValueError(f"Invalid shot interval at index {index}: {start}..{end}")
        if previous_end is not None and start < previous_end - 1e-3:
            raise ValueError(f"Overlapping or unordered shot at index {index}")
        previous_end = end

    n = len(shots_with_sigs)
    scores = []
    for cut in range(1, n):
        left = shots_with_sigs[max(0, cut - window):cut]
        right = shots_with_sigs[cut:min(n, cut + window)]
        pair_scores = []
        for left_shot in left:
            for right_shot in right:
                score = similarity(
                    left_shot.get("signature"),
                    right_shot.get("signature"),
                    method=method,
                )
                if not math.isfinite(score):
                    raise ValueError(
                        f"Invalid pairwise similarity at candidate boundary after shot {cut - 1}"
                    )
                pair_scores.append(float(score))

        if not pair_scores:
            raise ValueError(
                f"No valid descriptors available around candidate boundary after shot {cut - 1}"
            )
        scores.append(sum(pair_scores) / len(pair_scores))
    return scores


def select_boundaries(scores, threshold, min_distance=1):
    """Select low-similarity cuts. Higher thresholds produce more cuts."""
    if int(min_distance) != min_distance or min_distance < 1:
        raise ValueError("min_distance must be a positive integer")
    if not math.isfinite(float(threshold)):
        raise ValueError("threshold must be finite")
    if any(not math.isfinite(float(score)) for score in scores):
        raise ValueError("Boundary scores must all be finite")

    candidates = [
        (idx + 1, float(score))
        for idx, score in enumerate(scores)
        if float(score) < threshold
    ]
    if min_distance == 1:
        return [idx for idx, _ in candidates]

    # Retain the lowest-similarity candidate in each min-distance neighbourhood.
    selected = []
    for idx, score in sorted(candidates, key=lambda item: (item[1], item[0])):
        if all(abs(idx - kept) >= min_distance for kept in selected):
            selected.append(idx)
    return sorted(selected)


def group_shots_by_hist(
    shots_with_sigs,
    threshold,
    lookback=3,
    method="hsv",
    min_distance=1,
    window=None,
):
    """Convert ordered shots into scenes using a fixed similarity threshold.

    lookback is retained as a compatibility alias for window.
    A cut is made when mean similarity across the left/right context windows
    is below threshold.
    """
    if window is not None:
        lookback = window
    if threshold is None:
        raise ValueError("A fixed threshold is required; tune it on training films")
    if int(lookback) != lookback or lookback < 1:
        raise ValueError("lookback/window must be a positive integer")
    if not shots_with_sigs:
        return []

    scores = boundary_scores(shots_with_sigs, method=method, window=lookback)
    boundaries = set(select_boundaries(scores, threshold, min_distance))

    scenes = []
    scene_start = 0
    for cut in range(1, len(shots_with_sigs)):
        if cut in boundaries:
            scenes.append(_make_scene(shots_with_sigs[scene_start:cut]))
            scene_start = cut
    scenes.append(_make_scene(shots_with_sigs[scene_start:]))
    return scenes
