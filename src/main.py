import argparse
import logging
import json
import math
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.group_by_hist import group_shots_by_hist
from src.histogram_method.signature_cache import get_signatures
from src.scene_detect import detect_scenes
from src.utils.config import load_config
from src.utils.io_util import save_scenes, ensure_dir

DATA = PROJECT_ROOT / "data"


def setup_logging(level="INFO", file_path=None):
    handlers = [logging.StreamHandler()]
    if file_path:
        log_path = Path(file_path)
        if not log_path.is_absolute():
            log_path = PROJECT_ROOT / log_path
        ensure_dir(str(log_path.parent))
        handlers.append(logging.FileHandler(log_path, encoding="utf-8"))
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=handlers,
    )


def process_one(video_path, out_dir, cfg, method="hsv"):
    video_path = Path(video_path)
    stem = video_path.stem
    out_dir = Path(out_dir)
    csv_path = out_dir / f"{stem}_data.csv"

    shots = detect_scenes(str(video_path))
    if not shots:
        raise RuntimeError(f"{stem}: shot detector returned no shots")

    if method not in ("hsv", "clip", "dino"):
        raise ValueError(f"Unknown method: {method}")
    shots_with_sigs = get_signatures(
        video_path, shots, method, cfg, DATA / "signatures_cache"
    )

    threshold = getattr(cfg.grouping.threshold, method)
    scenes = group_shots_by_hist(
        shots_with_sigs,
        threshold=threshold,
        lookback=cfg.grouping.lookback,
        min_distance=cfg.grouping.min_distance,
        method=method,
    )
    if not scenes:
        raise RuntimeError(f"{stem}/{method}: grouping produced no scenes")

    ensure_dir(str(out_dir))
    save_scenes(scenes, str(csv_path))
    logging.info("%s/%s: %d shots -> %d scenes", stem, method, len(shots), len(scenes))
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate scene-boundary predictions.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--methods", nargs="+", choices=["hsv", "clip", "dino"],
                        default=["hsv", "clip", "dino"])
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument(
        "--thresholds-json",
        default=None,
        help="optional JSON file with per-method thresholds (e.g. LOO medians)",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    cfg = load_config(config_path)

    if args.thresholds_json:
        threshold_path = Path(args.thresholds_json)
        if not threshold_path.is_absolute():
            threshold_path = PROJECT_ROOT / threshold_path
        if not threshold_path.is_file():
            raise FileNotFoundError(f"Threshold recommendations not found: {threshold_path}")
        with threshold_path.open(encoding="utf-8") as file:
            recommendations = json.load(file)
        expected_methods = {"hsv", "clip", "dino"}
        if set(recommendations) != expected_methods:
            raise ValueError(
                f"Threshold JSON must contain exactly {sorted(expected_methods)}"
            )
        for method, value in recommendations.items():
            value = float(value)
            lower, upper = (0.0, 1.0) if method == "hsv" else (-1.0, 1.0)
            if not math.isfinite(value) or not lower <= value <= upper:
                raise ValueError(f"Invalid {method} threshold: {value}")
            setattr(cfg.grouping.threshold, method, value)
        print(f"Using LOO median thresholds: {recommendations}")

    raw_dir = Path(cfg.paths.raw)
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw video directory not found: {raw_dir}")

    setup_logging(cfg.logging.level, cfg.logging.file)
    extensions = {ext.lower() for ext in cfg.video_exts}
    videos = sorted(
        path for path in raw_dir.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    )
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >= 1")
        videos = videos[:args.limit]
    if not videos:
        raise RuntimeError(f"No supported videos found in {raw_dir}")
    stems = [video.stem for video in videos]
    duplicates = sorted({stem for stem in stems if stems.count(stem) > 1})
    if duplicates:
        raise RuntimeError(
            f"Multiple raw video files share the same stem: {duplicates}. "
            "Keep exactly one source file per annotated film."
        )

    failures = []
    for method in args.methods:
        out_dir = DATA / f"result_{method}"
        ensure_dir(str(out_dir))
        print(f"\n===== {method.upper()} =====")
        for index, video in enumerate(videos, 1):
            print(f"[{index}/{len(videos)}] {video.name}")
            try:
                process_one(video, out_dir, cfg, method)
            except Exception as exc:
                logging.exception("Failed to process %s with %s", video.name, method)
                failures.append((video.name, method, str(exc)))

    if failures:
        details = "; ".join(
            f"{video}/{method}: {error}" for video, method, error in failures
        )
        raise RuntimeError(f"{len(failures)} video-method jobs failed: {details}")


if __name__ == "__main__":
    main()
