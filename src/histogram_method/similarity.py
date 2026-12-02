"""Mean pairwise similarity between two shot signatures."""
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
    if not np.isfinite(arr).all():
        raise ValueError("Signature contains non-finite values")
    return arr


def pairwise_similarity(signatures_a, signatures_b, method: str = "hsv") -> float:
    """Mean over all frame-pair similarities for two shots.

    HSV uses normalized histogram intersection. CLIP/DINO use cosine similarity.
    Returns NaN only when either input has no descriptors or all embedding
    vectors are zero vectors.
    """
    if method not in ("hsv", "clip", "dino"):
        raise ValueError(f"Unknown similarity method: {method}")

    a = _as_matrix(signatures_a)
    b = _as_matrix(signatures_b)
    if a.size == 0 or b.size == 0:
        return float("nan")
    if a.shape[1] != b.shape[1]:
        raise ValueError(
            f"Signature dimensions differ: {a.shape[1]} != {b.shape[1]}"
        )

    if method == "hsv":
        if np.any(a < 0) or np.any(b < 0):
            raise ValueError("HSV histograms must be non-negative")
        a_sums = a.sum(axis=1, keepdims=True)
        b_sums = b.sum(axis=1, keepdims=True)
        if np.any(a_sums <= 0) or np.any(b_sums <= 0):
            raise ValueError("HSV histograms must have positive mass")
        a = a / a_sums
        b = b / b_sums
        sims = np.minimum(a[:, None, :], b[None, :, :]).sum(axis=2)
        return float(np.clip(sims, 0.0, 1.0).mean())

    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    valid = (a_norm[:, 0] > 1e-12)[:, None] & (b_norm[:, 0] > 1e-12)[None, :]
    if not np.any(valid):
        return float("nan")
    a = a / np.maximum(a_norm, 1e-12)
    b = b / np.maximum(b_norm, 1e-12)
    sims = np.clip(a @ b.T, -1.0, 1.0)
    return float(sims[valid].mean())


def similarity(sig1, sig2, method: str = "hsv") -> float:
    """Backward-compatible public name for pairwise_similarity."""
    return pairwise_similarity(sig1, sig2, method)
