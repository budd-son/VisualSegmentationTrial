"""Предсказания старого правила группировки (hsv, clip, dino) -> <корпус>/result_<метод>/<видео>_data.csv.

    python src/main.py                         # все корпуса, пороги из LOO (results/<корпус>/thresholds_old_rule.json)
    python src/main.py --datasets rai --methods hsv dino
    python src/main.py --speech                # дополнительно result_<метод>_speech: жёсткий VAD-фильтр
    python src/main.py --fixed                 # пороги из config.yaml вместо LOO

Видео не нужны: сигнатуры берутся из кэша data/signatures_cache (его создаёт scripts/extract_cache.py).
"""
import argparse
import json
import logging
import sys
import traceback
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")
sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.histogram_method.group_by_hist import group_shots_by_hist
from src.histogram_method.signature_cache import load_sigs
from src.speech.speech_cache import load_speech, merge_scenes_through_speech
from src.utils.config import load_config
from src.utils.datasets import METHODS, get_datasets
from src.utils.io_util import save_scenes


def setup_logging(level="INFO", file_path=None):
    handlers = [logging.StreamHandler()]
    if file_path:
        handlers.append(logging.FileHandler(file_path, encoding="utf-8"))
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), handlers=handlers)


def load_thresholds(ds, fixed):
    """{метод: {видео: порог}} из LOO; None, если файла нет или запрошен --fixed."""
    path = ds.results_dir / "thresholds_old_rule.json"
    if fixed or not path.exists():
        if not fixed:
            print(f"[main] нет {path.name}: беру пороги из config.yaml (сначала запустите scripts/cv_threshold.py)")
        return None
    with open(path, encoding="utf-8") as f:
        return {m: v["per_video"] for m, v in json.load(f).items()}


def process_one(video, ds, method, cfg, thr, use_speech):
    sigs = load_sigs(video, method)
    if sigs is None:
        print(f"  [skip] {video}: нет кэша сигнатур {method} (scripts/extract_cache.py)")
        return False
    sigs = [s for s in sigs if s.get("signature") is not None]
    g = cfg.grouping
    scenes = group_shots_by_hist(sigs, threshold=thr, lookback=g.lookback, min_duration=g.min_duration,
                                 min_shots=g.min_shots, method=method)
    save_scenes(scenes, str(ds.result_dir(method) / f"{video}_data.csv"))

    if use_speech:
        intervals = load_speech(video, ds.speech_dir)
        if intervals is None:
            print(f"  [skip speech] {video}: нет {video}_speech.csv в {ds.speech_dir}")
        else:
            scenes_sp = merge_scenes_through_speech(scenes, intervals, margin=cfg.speech.hard_margin_sec)
            save_scenes(scenes_sp, str(ds.result_dir(f"{method}_speech") / f"{video}_data.csv"))
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=str(PROJECT_ROOT / "config.yaml"))
    parser.add_argument("--datasets", nargs="+", default=None, help="ovsd rai (по умолчанию все)")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    parser.add_argument("--speech", action="store_true", help="жёсткий VAD-фильтр -> result_<метод>_speech")
    parser.add_argument("--fixed", action="store_true", help="пороги из config.yaml, а не из LOO")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    cfg = load_config(args.config)
    setup_logging(cfg.logging.level, cfg.logging.file)

    for ds in get_datasets(args.datasets):
        videos = ds.videos(cfg.evaluation.exclude)[: args.limit]
        loo = load_thresholds(ds, args.fixed)
        for method in args.methods:
            print(f"\n===== {ds.name.upper()} / {method.upper()} =====")
            fallback = getattr(cfg.grouping.threshold, method)
            done = 0
            for i, video in enumerate(videos, 1):
                thr = (loo or {}).get(method, {}).get(video, fallback)
                try:
                    done += process_one(video, ds, method, cfg, thr, args.speech)
                except Exception:
                    traceback.print_exc()
            print(f"[{ds.name}/{method}] записано {done} из {len(videos)}")


if __name__ == "__main__":
    main()
