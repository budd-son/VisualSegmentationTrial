import csv
import logging
from pathlib import Path
from typing import List, Dict

from scenedetect import AdaptiveDetector, ContentDetector, ThresholdDetector, detect

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "shots"


def make_detector(name: str = "content", threshold: float = 30.0, min_scene_len: int = 15):
    """content: жёсткие склейки, adaptive: плавная камера, fade: затемнения.

    min_scene_len (кадров) задаёт минимальную длину шота: при 25 кадрах/с значение 15 даёт ~0.5 с.
    """
    key = name.lower()
    if key == "content":
        return ContentDetector(threshold=threshold, min_scene_len=min_scene_len)
    if key == "adaptive":
        return AdaptiveDetector(min_scene_len=min_scene_len)
    if key in ("fade", "threshold"):
        return ThresholdDetector(min_scene_len=min_scene_len)
    raise ValueError(f"Unknown detector: {name}")


def _cache_path(video_path: str, detector: str = "content", cache_dir: Path = None) -> Path:
    cache_dir = Path(cache_dir) if cache_dir else CACHE_DIR
    cache_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(video_path).stem
    if detector == "content":
        return cache_dir / f"{stem}_shots.csv"
    return cache_dir / f"{stem}_shots_{detector}.csv"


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


def _seconds(x) -> float:
    try:
        return float(x.seconds) if hasattr(x, "seconds") else float(x)
    except Exception:
        return float(x)


def _run(video_path: str, name: str, threshold: float, min_scene_len: int) -> List[Dict[str, float]]:
    scenes = detect(video_path, make_detector(name, threshold, min_scene_len), show_progress=True)
    return [{"start_time": _seconds(i[0]), "end_time": _seconds(i[1])} for i in scenes]


def merge_detectors(a: List[Dict[str, float]], b: List[Dict[str, float]], tol: float = 0.5):
    """Объединение склеек двух детекторов; склейки ближе tol секунд считаются одной."""
    duration = max(s["end_time"] for s in a + b)
    cuts = sorted([s["start_time"] for s in a[1:]] + [s["start_time"] for s in b[1:]])
    merged = []
    for t in cuts:
        if not merged or t - merged[-1] > tol:
            merged.append(t)
    pts = [0.0] + [c for c in merged if 0 < c < duration] + [duration]
    return [{"start_time": x, "end_time": y} for x, y in zip(pts, pts[1:]) if y > x]


def detect_scenes(
    video_path: str,
    threshold: float = 30.0,
    force: bool = False,
    detector: str = "content",
    min_scene_len: int = 15,
    cache_dir: Path = None,
) -> List[Dict[str, float]]:
    """Шоты видео (кэшируются в cache_dir, по умолчанию data/shots).

    detector: content | adaptive | fade | content+fade (объединение склеек двух детекторов:
    нужно для затемнений и наплывов).
    """
    cache = _cache_path(video_path, detector, cache_dir)

    if cache.exists() and not force:
        logger.info("load scenes from cache %s", cache)
        return _load_cache(cache)

    logger.info("detect scenes for %s (%s)", video_path, detector)
    if "+" in detector:
        first, second = detector.split("+")
        scene_data = merge_detectors(_run(video_path, first, threshold, min_scene_len),
                                     _run(video_path, second, threshold, min_scene_len))
    else:
        scene_data = _run(video_path, detector, threshold, min_scene_len)

    _save_cache(cache, scene_data)
    logger.info("detected %s scenes -> %s", len(scene_data), cache)
    return scene_data
