"""Versioned, non-pickle cache for raw per-shot frame descriptors."""
from __future__ import annotations

import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

import numpy as np

from src.histogram_method.centering import center_embeddings

CACHE_SCHEMA_VERSION = 3
EXTRACTION_VERSION = "uniform-three-frames-v3"


def _package_version(distribution):
    try:
        return version(distribution)
    except PackageNotFoundError:
        return "not-installed"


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
            "opencv_version": _package_version("opencv-python"),
        }
    if method == "clip":
        return {
            **common, "method": "clip",
            "model": "ViT-B-32", "pretrained": "openai",
            "torch_version": _package_version("torch"),
            "open_clip_version": _package_version("open_clip_torch"),
            "pillow_version": _package_version("Pillow"),
        }
    if method == "dino":
        return {
            **common, "method": "dino",
            "model": "facebook/dinov2-base", "pooling": "cls",
            "torch_version": _package_version("torch"),
            "transformers_version": _package_version("transformers"),
            "pillow_version": _package_version("Pillow"),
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
        with np.load(cache_path, allow_pickle=False) as archive:
            metadata = json.loads(str(archive["metadata"].item()))
            vectors = np.asarray(archive["vectors"], dtype=np.float32)
            offsets = np.asarray(archive["offsets"], dtype=np.int64)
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
    if not isinstance(metadata, dict) or any(
        metadata.get(key) != value for key, value in expected.items()
    ):
        print(f"[cache] Legacy/stale cache: {cache_path}; rebuilding")
        return None

    if (
        vectors.ndim != 2
        or offsets.ndim != 1
        or len(offsets) != len(shots) + 1
        or offsets[0] != 0
        or offsets[-1] != len(vectors)
        or np.any(np.diff(offsets) <= 0)
        or not np.isfinite(vectors).all()
    ):
        print(f"[cache] Malformed descriptor arrays: {cache_path}; rebuilding")
        return None

    signatures = []
    for index, shot in enumerate(shots):
        start, end = int(offsets[index]), int(offsets[index + 1])
        signatures.append({
            **shot,
            "signature": [row.copy() for row in vectors[start:end]],
        })
    try:
        _validate_signatures(signatures, len(shots), cache_path)
    except ValueError as exc:
        print(f"[cache] Invalid descriptors in {cache_path}: {exc}; rebuilding")
        return None
    return signatures


def _save_raw_cache(cache_path, video_path, method, config, shots, signatures):
    vector_blocks = []
    offsets = [0]
    for shot in signatures:
        array = np.asarray(shot["signature"], dtype=np.float32)
        if array.ndim == 1:
            array = array.reshape(1, -1)
        vector_blocks.append(array)
        offsets.append(offsets[-1] + len(array))

    vectors = np.vstack(vector_blocks)
    metadata = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "params": _params(method, config),
        "video": _fingerprint(video_path),
        "shot_count": len(shots),
        "shot_intervals": _shot_intervals(shots),
    }

    temporary = cache_path.with_suffix(cache_path.suffix + ".tmp")
    try:
        with temporary.open("wb") as file:
            np.savez_compressed(
                file,
                metadata=np.asarray(json.dumps(metadata, ensure_ascii=False)),
                vectors=vectors,
                offsets=np.asarray(offsets, dtype=np.int64),
            )
        os.replace(temporary, cache_path)
    finally:
        temporary.unlink(missing_ok=True)


def get_signatures(video_path, shots, method, config, cache_dir):
    """Load a compatible cache or extract and atomically cache descriptors.

    The cache uses NPZ with allow_pickle=False. Embedding centering is applied
    after loading and is never persisted.
    """
    video_path = Path(video_path)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / f"{video_path.stem}_{method}.npz"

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
        # Import heavy vision dependencies only when a cache miss requires extraction.
        from src.histogram_method.shot_signature import shot_signature
        signatures = shot_signature(
            str(video_path), shots, method=method, **kwargs
        )
        _validate_signatures(signatures, len(shots), cache_path)
        _save_raw_cache(
            cache_path, video_path, method, config, shots, signatures
        )

    if method in ("clip", "dino"):
        return center_embeddings(signatures, method)
    return signatures
