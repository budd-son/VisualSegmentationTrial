import csv
import logging
from pathlib import Path
from typing import List, Dict

from scenedetect import AdaptiveDetector, ContentDetector, ThresholdDetector, detect

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "shots"


def make_detector(name: str = "content", threshold: float = 30.0):
    """content — жёсткие склейки, adaptive — плавная камера, fade — затемнения."""
    key = name.lower()
    if key == "content":
        return ContentDetector(threshold=threshold)
    if key == "adaptive":
        return AdaptiveDetector()
    if key in ("fade", "threshold"):
        return ThresholdDetector()
    raise ValueError(f"Unknown detector: {name}")


def _cache_path(video_path: str, detector: str = "content") -> Path:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    if detector == "content":
        return CACHE_DIR / f"{stem}_shots.csv"
    return CACHE_DIR / f"{stem}_shots_{detector}.csv"


def _load_cache(path: Path) -> List[Dict[str, float]]:
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        return [
            {"start_time": float(r["start_time"]), "end_time": float(r["end_time"])}
            for r in reader
        ]


def _save_cache(path: Path, scene_data: List[Dict[str, float]]) -> None:
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["start_time", "end_time"])
        writer.writeheader()
        writer.writerows(scene_data)


def detect_scenes(
    video_path: str,
    threshold: float = 30.0,
    force: bool = False,
    detector: str = "content",
) -> List[Dict[str, float]]:
    cache = _cache_path(video_path, detector)

    if cache.exists() and not force:
        logger.info("load scenes from cache %s", cache)
        return _load_cache(cache)

    logger.info("detect scenes for %s (%s)", video_path, detector)
    scenes = detect(video_path, make_detector(detector, threshold), show_progress=True)
    scene_data = []
    for i in scenes:
        try:
            start = float(i[0].seconds) if hasattr(i[0], "seconds") else float(i[0])
            end = float(i[1].seconds) if hasattr(i[1], "seconds") else float(i[1])
        except Exception:
            start, end = float(i[0]), float(i[1])
        scene_data.append({"start_time": start, "end_time": end})

    _save_cache(cache, scene_data)
    logger.info("detected %s scenes → %s", len(scene_data), cache)
    return scene_data