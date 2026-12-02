"""Similarity between two shot signatures.

Each shot signature is a sequence of frame-level descriptors. Similarity is
computed as the MEAN over all frame-pair similarities (never the maximum),
so a single accidentally similar frame cannot dominate a shot comparison.
"""
from __future__ import annotations

import numpy as np


def _as_matrix(signature) -> np.ndarray:
    if signature is None:
        return np.empty((0, 0), dtype=np.float32)
    arr = np.asarray(signature, dtype=np.float32)
    if arr.size == 0:
        return np.empty((0, 0), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.ndim != 2:
        raise ValueError(f"Signature must be 1D or 2D, got shape {arr.shape}")
    return arr


def pairwise_similarity(signatures_a, signatures_b, method: str = "hsv") -> float:
    """Mean pairwise frame similarity for two shots.

    HSV uses histogram intersection. CLIP/DINO use cosine similarity.
    Returns NaN if either shot has no usable descriptors.
    """
    a = _as_matrix(signatures_a)
    b = _as_matrix(signatures_b)
    if a.size == 0 or b.size == 0:
        return float("nan")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Signature dimensions differ: {a.shape[1]} != {b.shape[1]}"
        )

    if method == "hsv":
        sims = np.minimum(a[:, None, :], b[None, :, :]).sum(axis=2)
    elif method in ("clip", "dino"):
        a_norm = np.linalg.norm(a, axis=1, keepdims=True)
        b_norm = np.linalg.norm(b, axis=1, keepdims=True)
        a = a / np.maximum(a_norm, 1e-12)
        b = b / np.maximum(b_norm, 1e-12)
        sims = a @ b.T
        valid = (a_norm[:, 0] > 1e-12)[:, None] & (b_norm[:, 0] > 1e-12)[None, :]
        if not np.any(valid):
            return float("nan")
        return float(sims[valid].mean())
    else:
        raise ValueError(f"Unknown similarity method: {method}")

    return float(sims.mean())


def similarity(sig1, sig2, method: str = "hsv") -> float:
    """Backward-compatible public name for pairwise_similarity."""
    return pairwise_similarity(sig1, sig2, method)
