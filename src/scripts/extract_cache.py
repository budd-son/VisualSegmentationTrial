"""Создаёт кэш сигнатур (и речи) ИЗ ВИДЕО. Нужен только если кэша ещё нет или добавили видео.

    python src/scripts/extract_cache.py                       # сигнатуры hsv/clip/dino для всех корпусов
    python src/scripts/extract_cache.py --speech              # и интервалы речи (VAD)
    python src/scripts/extract_cache.py --datasets rai --methods hsv --speech-only

Нужны: видео (data/raw/<видео>.mp4 или <корпус>/raw/), torch, open_clip, transformers, scenedetect;
для речи ещё ffmpeg. Имя видео = имя файла разметки (Pentagon.mp4 <-> Pentagon.csv, 4.mp4 <-> 4.csv).
Уже готовое пропускается; пересоздать: --force.
"""
import argparse
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.signature_cache import build_sigs, load_sigs
from src.matchs.eval_utils import load_scene_ends
from src.utils.config import load_config
from src.utils.datasets import METHODS, get_datasets


def find_video(stem, ds, cfg):
    exts = {e.lower() for e in cfg.video_exts}
    for d in (PROJECT_ROOT / cfg.paths.raw, ds.base / "raw"):
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file() and p.stem == stem and p.suffix.lower() in exts:
                    return p
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=None)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--speech", action="store_true", help="дополнительно интервалы речи (VAD)")
    ap.add_argument("--speech-only", action="store_true")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = load_config(PROJECT_ROOT / "config.yaml")

    missing = []
    for ds in get_datasets(args.datasets):
        for video in ds.videos(cfg.evaluation.exclude):
            path = find_video(video, ds, cfg)
            if path is None:
                missing.append(f"{ds.name}/{video}")
                continue
            print(f"\n=== {ds.name}/{video} ({path.name}) ===")
            if not args.speech_only:
                for m in args.methods:
                    if load_sigs(video, m) is not None and not args.force:
                        print(f"  {m}: кэш есть")
                        continue
                    sigs = build_sigs(path, m, cfg, shots_dir=ds.shots_dir)
                    n = len(sigs or [])
                    print(f"  {m}: {n} шотов")
                    ends = load_scene_ends(ds.gt_dir / f"{video}.csv")
                    if sigs and ends and abs(ends[-1] - sigs[-1]["end_time"]) > 30:
                        print(f"  [!] длина видео {sigs[-1]['end_time']:.0f} с, а разметки {ends[-1]:.0f} с: "
                              "возможно, другая версия видео")
            if args.speech or args.speech_only:
                from src.speech.speech_cache import get_speech
                get_speech(path, speech_dir=ds.speech_dir, vad_cfg=cfg.speech.vad, force=args.force)
    if missing:
        print(f"\nНет видео для {len(missing)} фильмов (положите в data/raw): {', '.join(missing[:10])}"
              + (" ..." if len(missing) > 10 else ""))


if __name__ == "__main__":
    main()
