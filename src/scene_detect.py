"""Shot-boundary detection with a metadata-validated PySceneDetect cache."""
from __future__ import annotations

import csv
import hashlib
import json
import logging
import math
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from scenedetect import AdaptiveDetector, ContentDetector, ThresholdDetector, detect

logger = logging.getLogger(__name__)


def _scenedetect_version():
    try:
        return version("scenedetect")
    except PackageNotFoundError:
        return "not-installed"


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "shots"


def make_detector(name: str = "content", threshold: float = 30.0):
    key = name.lower()
    if key == "content":
        return ContentDetector(threshold=threshold)
    if key == "adaptive":
        return AdaptiveDetector()
    if key in ("fade", "threshold"):
        return ThresholdDetector()
    raise ValueError(f"Unknown detector: {name}")


def _cache_path(video_path: str, detector: str = "content", cache_dir=None) -> Path:
    target_dir = Path(cache_dir) if cache_dir is not None else CACHE_DIR
    target_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    suffix = "_shots.csv" if detector == "content" else f"_shots_{detector}.csv"
    return target_dir / f"{stem}{suffix}"


def _metadata_path(cache_path: Path) -> Path:
    return cache_path.with_suffix(cache_path.suffix + ".meta.json")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_metadata(video_path: Path, detector: str, threshold: float):
    path = video_path.resolve()
    stat = path.stat()
    return {
        "video_path": str(path),
        "video_size_bytes": stat.st_size,
        "video_mtime_ns": stat.st_mtime_ns,
        "detector": detector.lower(),
        "threshold": float(threshold) if detector.lower() == "content" else None,
        "scenedetect_version": _scenedetect_version(),
    }


def _load_cache(path: Path):
    with path.open("r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        required = {"start_time", "end_time"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Invalid shot cache columns in {path}")
        scenes = []
        for row in reader:
            start = float(row["start_time"])
            end = float(row["end_time"])
            if not (math.isfinite(start) and math.isfinite(end) and 0 <= start < end):
                raise ValueError(f"Invalid shot interval in {path}: {start}, {end}")
            scenes.append({"start_time": start, "end_time": end})

    for left, right in zip(scenes, scenes[1:]):
        if right["start_time"] < left["start_time"]:
            raise ValueError(f"Shot intervals are not ordered in {path}")
        if right["start_time"] < left["end_time"] - 1e-3:
            raise ValueError(f"Overlapping shot intervals in {path}")
    return scenes


def _save_cache(path: Path, scene_data, metadata):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_csv = path.with_suffix(path.suffix + ".tmp")
    temporary_meta = _metadata_path(path).with_suffix(
        _metadata_path(path).suffix + ".tmp"
    )
    try:
        with temporary_csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["start_time", "end_time"])
            writer.writeheader()
            writer.writerows(scene_data)
        saved_metadata = {
            **metadata,
            "cache_sha256": _sha256(temporary_csv),
        }
        with temporary_meta.open("w", encoding="utf-8") as file:
            json.dump(saved_metadata, file, ensure_ascii=False, indent=2)
        temporary_csv.replace(path)
        temporary_meta.replace(_metadata_path(path))
    finally:
        temporary_csv.unlink(missing_ok=True)
        temporary_meta.unlink(missing_ok=True)


def _seconds(timecode):
    if hasattr(timecode, "get_seconds"):
        return float(timecode.get_seconds())
    if hasattr(timecode, "seconds"):
        return float(timecode.seconds)
    return float(timecode)


def detect_scenes(
    video_path: str,
    threshold: float = 30.0,
    force: bool = False,
    detector: str = "content",
    cache_dir=None,
):
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)
    detector = detector.lower()
    if detector == "content" and (
        not math.isfinite(float(threshold)) or threshold <= 0
    ):
        raise ValueError("ContentDetector threshold must be finite and positive")
    cache = _cache_path(str(video_path), detector, cache_dir=cache_dir)
    expected_metadata = _expected_metadata(video_path, detector, threshold)
    metadata_path = _metadata_path(cache)

    if cache.is_file() and metadata_path.is_file() and not force:
        try:
            with metadata_path.open(encoding="utf-8") as file:
                cached_metadata = json.load(file)
            if not isinstance(cached_metadata, dict):
                raise ValueError(f"Invalid shot-cache metadata in {metadata_path}")
            metadata_without_hash = {
                key: value for key, value in cached_metadata.items()
                if key != "cache_sha256"
            }
            checksum_matches = (
                cached_metadata.get("cache_sha256") == _sha256(cache)
            )
            if metadata_without_hash == expected_metadata and checksum_matches:
                logger.info("Loading validated shot cache: %s", cache)
                return _load_cache(cache)
            logger.info("Shot cache metadata is stale; recomputing: %s", cache)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            logger.warning("Cannot validate shot cache %s: %s; recomputing", cache, exc)
    elif cache.exists() and not force:
        logger.info("Legacy shot cache without metadata; recomputing: %s", cache)

    logger.info("Detecting shots in %s with %s", video_path, detector)
    scenes = detect(
        str(video_path),
        make_detector(detector, threshold),
        show_progress=True,
    )
    scene_data = [
        {"start_time": _seconds(start), "end_time": _seconds(end)}
        for start, end in scenes
    ]
    if not scene_data:
        raise RuntimeError(f"No shots detected in {video_path}")

    _save_cache(cache, scene_data, expected_metadata)
    logger.info("Detected %d shots -> %s", len(scene_data), cache)
    return scene_data
