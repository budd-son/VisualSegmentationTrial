"""Versioned cache for raw per-shot frame descriptors."""
from __future__ import annotations

import os
import pickle
from pathlib import Path

import numpy as np

from src.histogram_method.centering import center_embeddings
from src.histogram_method.shot_signature import shot_signature

CACHE_SCHEMA_VERSION = 2
EXTRACTION_VERSION = "uniform-three-frames-v2"


def _params(method, config):
    common = {
        "extraction_version": EXTRACTION_VERSION,
        "sample_fractions": [0.25, 0.50, 0.75],
    }
    if method == "hsv":
        hsv = config.signature.hsv
        return {
            **common, "method": "hsv", "scale": hsv.scale,
            "h_bins": hsv.h_bins, "s_bins": hsv.s_bins, "v_bins": hsv.v_bins,
        }
    if method == "clip":
        return {
            **common, "method": "clip",
            "model": "ViT-B-32", "pretrained": "openai",
        }
    if method == "dino":
        return {
            **common, "method": "dino",
            "model": "facebook/dinov2-base", "pooling": "cls",
        }
    raise ValueError(f"Unknown signature method: {method}")


def _fingerprint(video_path):
    path = Path(video_path).resolve()
    stat = path.stat()
    return {
        "path": str(path),
        "size_bytes": stat.st_size,
        "mtime_ns": stat.st_mtime_ns,
    }


def _validate_signatures(signatures, expected_count, cache_path):
    if not isinstance(signatures, list):
        raise ValueError(f"Invalid signature payload in {cache_path}: expected list")
    if len(signatures) != expected_count:
        raise ValueError(
            f"Stale signature cache {cache_path}: {len(signatures)} shots, "
            f"expected {expected_count}"
        )
    dimensions = set()
    for index, shot in enumerate(signatures):
        if not isinstance(shot, dict) or shot.get("signature") is None:
            raise ValueError(f"Invalid/empty signature at shot {index} in {cache_path}")
        array = np.asarray(shot["signature"], dtype=np.float32)
        if array.size == 0 or array.ndim not in (1, 2):
            raise ValueError(f"Malformed signature at shot {index} in {cache_path}")
        if not np.isfinite(array).all():
            raise ValueError(f"Non-finite signature at shot {index} in {cache_path}")
        dimensions.add(int(array.shape[-1]))
    if len(dimensions) > 1:
        raise ValueError(f"Inconsistent descriptor dimensions in {cache_path}: {dimensions}")


def _shot_intervals(shots):
    return [
        [round(float(shot["start_time"]), 6), round(float(shot["end_time"]), 6)]
        for shot in shots
    ]


def _load_raw_cache(cache_path, video_path, method, config, shots):
    if not cache_path.is_file():
        return None
    try:
        with cache_path.open("rb") as file:
            payload = pickle.load(file)
    except Exception as exc:
        print(f"[cache] Cannot read {cache_path}: {exc}; rebuilding")
        return None

    expected = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "params": _params(method, config),
        "video": _fingerprint(video_path),
        "shot_count": len(shots),
        "shot_intervals": _shot_intervals(shots),
    }
    if not isinstance(payload, dict) or any(
        payload.get(key) != value for key, value in expected.items()
    ):
        print(f"[cache] Legacy/stale cache: {cache_path}; rebuilding")
        return None

    signatures = payload.get("signatures")
    _validate_signatures(signatures, len(shots), cache_path)
    return signatures


def get_signatures(video_path, shots, method, config, cache_dir):
    """Load a compatible raw cache or extract and atomically cache descriptors.

    Embedding centering is applied after loading, never persisted in the cache.
    """
    video_path = Path(video_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{video_path.stem}_{method}.pkl"

    signatures = _load_raw_cache(
        cache_path, video_path, method, config, shots=shots
    )
    if signatures is None:
        kwargs = {}
        if method == "hsv":
            hsv = config.signature.hsv
            kwargs = {
                "scale": hsv.scale,
                "h_bins": hsv.h_bins,
                "s_bins": hsv.s_bins,
                "v_bins": hsv.v_bins,
            }
        signatures = shot_signature(
            str(video_path), shots, method=method, **kwargs
        )
        _validate_signatures(signatures, len(shots), cache_path)

        payload = {
            "schema_version": CACHE_SCHEMA_VERSION,
            "params": _params(method, config),
            "video": _fingerprint(video_path),
            "shot_count": len(shots),
            "shot_intervals": _shot_intervals(shots),
            "signatures": signatures,
        }
        temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
        try:
            with temporary.open("wb") as file:
                pickle.dump(payload, file, protocol=pickle.HIGHEST_PROTOCOL)
            os.replace(temporary, cache_path)
        finally:
            temporary.unlink(missing_ok=True)

    if method in ("clip", "dino"):
        return center_embeddings(signatures, method)
    return signatures
