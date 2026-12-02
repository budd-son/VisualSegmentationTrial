"""Per-film centering for semantic frame embeddings."""
from __future__ import annotations

import numpy as np


def center_embeddings(shots_with_sigs, method):
    """Subtract the film-wide mean embedding and L2-normalize each frame.

    This operation is unsupervised and must never read GT labels.
    """
    if method == "hsv":
        return shots_with_sigs
    if method not in ("clip", "dino"):
        raise ValueError(f"Unknown embedding method: {method}")
    if not shots_with_sigs:
        raise ValueError("Cannot center an empty shot list")

    normalized_shots = []
    all_vectors = []
    dimension = None

    for shot_index, shot in enumerate(shots_with_sigs):
        signature = shot.get("signature")
        if signature is None:
            raise ValueError(f"Missing {method} signature for shot {shot_index}")
        array = np.asarray(signature, dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        if array.ndim != 2 or array.shape[0] == 0:
            raise ValueError(
                f"Invalid {method} signature shape for shot {shot_index}: {array.shape}"
            )
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite {method} embedding in shot {shot_index}")
        if dimension is None:
            dimension = array.shape[1]
        elif array.shape[1] != dimension:
            raise ValueError(
                f"Inconsistent {method} embedding dimensions: "
                f"{dimension} and {array.shape[1]}"
            )
        normalized_shots.append((dict(shot), array))
        all_vectors.append(array)

    all_vectors = np.vstack(all_vectors)
    mean_embedding = all_vectors.mean(axis=0, keepdims=True)

    result = []
    for shot_index, (shot, array) in enumerate(normalized_shots):
        centered = array - mean_embedding
        norms = np.linalg.norm(centered, axis=1, keepdims=True)
        if np.any(norms <= 1e-12):
            raise ValueError(
                f"{method} produced a zero centered embedding in shot {shot_index}; "
                "the film has no usable semantic contrast for this frame"
            )
        normalized = centered / norms
        shot["signature"] = [vector.astype(np.float32) for vector in normalized]
        result.append(shot)
    return result
