import argparse
import logging
import sys
import traceback
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.shot_signature import shot_signature
from src.histogram_method.group_by_hist import group_shots_by_hist
from src.histogram_method.centering import center_embeddings
from src.scene_detect import detect_scenes
from src.speech.speech_cache import get_speech, merge_scenes_through_speech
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


def process_one(video_path, out_dir, cfg, method="hsv", use_speech=False):
    video_path = Path(video_path)
    stem = video_path.stem
    out_dir = Path(out_dir)
    csv_path = out_dir / f"{stem}_data.csv"

    shots = detect_scenes(str(video_path))
    if not shots:
        logging.warning("%s: shot detector returned no shots", stem)
        return False

    if method == "hsv":
        h = cfg.signature.hsv
        sig_kwargs = dict(
            scale=h.scale, frame_step=h.frame_step,
            h_bins=h.h_bins, s_bins=h.s_bins, v_bins=h.v_bins,
        )
    elif method == "clip":
        sig_kwargs = {"frame_step": cfg.signature.clip.frame_step}
    elif method == "dino":
        sig_kwargs = {"frame_step": cfg.signature.dino.frame_step}
    else:
        raise ValueError(f"Unknown method: {method}")

    shots_with_sigs = shot_signature(
        str(video_path), shots, method=method, **sig_kwargs
    )
    if len(shots_with_sigs) != len(shots):
        raise RuntimeError(
            f"{stem}/{method}: signatures count {len(shots_with_sigs)} "
            f"does not match shots count {len(shots)}"
        )

    missing = [
        i for i, shot in enumerate(shots_with_sigs)
        if shot.get("signature") is None or len(shot["signature"]) == 0
    ]
    if missing:
        raise RuntimeError(
            f"{stem}/{method}: empty signatures for shot indices {missing[:20]}. "
            "The video must be checked; invalid shots are not silently dropped."
        )

    if method in ("clip", "dino"):
        shots_with_sigs = center_embeddings(shots_with_sigs, method)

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

    if use_speech:
        intervals = get_speech(str(video_path))
        scenes_sp = merge_scenes_through_speech(scenes, intervals)
        speech_dir = out_dir.parent / f"result_{method}_speech"
        ensure_dir(str(speech_dir))
        save_scenes(scenes_sp, str(speech_dir / f"{stem}_data.csv"))

    logging.info("%s/%s: %d shots -> %d scenes", stem, method, len(shots), len(scenes))
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate scene-boundary predictions.")
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--methods", nargs="+", choices=["hsv", "clip", "dino"],
                        default=["hsv", "clip", "dino"])
    parser.add_argument("--speech", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = PROJECT_ROOT / config_path
    cfg = load_config(config_path)

    raw_dir = Path(cfg.paths.raw)
    if not raw_dir.is_absolute():
        raw_dir = PROJECT_ROOT / raw_dir
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Raw video directory not found: {raw_dir}")

    setup_logging(cfg.logging.level, cfg.logging.file)
    extensions = {ext.lower() for ext in cfg.video_exts}
    videos = sorted(
        p for p in raw_dir.iterdir()
        if p.is_file() and p.suffix.lower() in extensions
    )
    if args.limit is not None:
        if args.limit < 1:
            raise ValueError("--limit must be >= 1")
        videos = videos[:args.limit]
    if not videos:
        raise RuntimeError(f"No supported videos found in {raw_dir}")

    for method in args.methods:
        out_dir = DATA / f"result_{method}"
        ensure_dir(str(out_dir))
        print(f"\n===== {method.upper()} =====")
        for index, video in enumerate(videos, 1):
            print(f"[{index}/{len(videos)}] {video.name}")
            try:
                process_one(video, out_dir, cfg, method, args.speech)
            except Exception:
                logging.exception("Failed to process %s with %s", video.name, method)


if __name__ == "__main__":
    main()
