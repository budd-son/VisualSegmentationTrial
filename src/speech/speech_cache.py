"""Речь в видео: Silero VAD -> интервалы -> кэш data/speech/<видео>_speech.csv.

Что исправлено по сравнению со старой версией:
  * VAD вызывается штатно (get_speech_timestamps), а не кусками по 30 мс: модель Silero принимает
    куски ровно по 512 отсчётов, и прежний вызов падал;
  * аудио читается из ffmpeg потоком, без временных wav-файлов;
  * короткие паузы склеиваются, слишком короткие всплески отбрасываются;
  * путь к кэшу больше не зависит от того, из какой папки запущен скрипт.
Имена get_speech и merge_scenes_through_speech сохранены.
"""
import bisect
import csv
import shutil
import subprocess
from pathlib import Path

import numpy as np

from src.utils.datasets import ROOT
from src.utils.io_util import ensure_dir

DEFAULT_SPEECH_DIR = ROOT / "data" / "speech"
SAMPLE_RATE = 16000

_VAD = None   # (модель, get_speech_timestamps): грузится один раз


def speech_csv_path(stem, speech_dir=None):
    return Path(speech_dir or DEFAULT_SPEECH_DIR) / f"{stem}_speech.csv"


def load_speech(stem, speech_dir=None):
    """Интервалы речи из кэша или None, если кэша нет (тогда речь не выдумывается)."""
    p = speech_csv_path(stem, speech_dir)
    if not p.exists():
        return None
    with open(p, encoding="utf-8") as f:
        return [(float(r["start_time"]), float(r["end_time"])) for r in csv.DictReader(f)]


def merge_intervals(intervals, merge_gap=0.3, min_len=0.3):
    """Склеить интервалы с паузой не длиннее merge_gap; выбросить короче min_len."""
    out = []
    for s, e in sorted((float(s), float(e)) for s, e in intervals if e > s):
        if out and s - out[-1][1] <= merge_gap:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    return [(s, e) for s, e in out if e - s >= min_len]


def _get_vad():
    global _VAD
    if _VAD is None:
        import torch
        print("[VAD] Загрузка Silero VAD...")
        model, utils = torch.hub.load(repo_or_dir="snakers4/silero-vad", model="silero_vad",
                                      force_reload=False, onnx=False)
        _VAD = (model, utils[0])                 # utils[0] = get_speech_timestamps
    return _VAD


def _read_audio(video_path):
    """Моно float32 [-1, 1], 16 кГц, через ffmpeg (поток в stdout)."""
    if shutil.which("ffmpeg") is None:
        raise FileNotFoundError("ffmpeg не найден в PATH (нужен для извлечения аудио)")
    cmd = ["ffmpeg", "-v", "error", "-i", str(video_path), "-vn", "-ac", "1",
           "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0


def get_speech(video_path, speech_dir=None, vad_cfg=None, force=False):
    """Интервалы речи видео: из кэша, иначе считает VAD и сохраняет."""
    stem = Path(video_path).stem
    if not force:
        cached = load_speech(stem, speech_dir)
        if cached is not None:
            return cached

    import torch
    print(f"[VAD] Анализ речи: {stem}")
    model, get_ts = _get_vad()
    audio = _read_audio(video_path)
    v = vad_cfg
    ts = get_ts(torch.from_numpy(audio), model, sampling_rate=SAMPLE_RATE, return_seconds=True,
                threshold=getattr(v, "threshold", 0.5),
                min_speech_duration_ms=getattr(v, "min_speech_ms", 250),
                min_silence_duration_ms=getattr(v, "min_silence_ms", 100),
                speech_pad_ms=getattr(v, "speech_pad_ms", 30))
    intervals = merge_intervals([(t["start"], t["end"]) for t in ts],
                                getattr(v, "merge_gap_sec", 0.3), getattr(v, "min_interval_sec", 0.3))

    out = speech_csv_path(stem, speech_dir)
    ensure_dir(out.parent)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["start_time", "end_time"])
        w.writeheader()
        for s, e in intervals:
            w.writerow({"start_time": round(s, 3), "end_time": round(e, 3)})
    share = sum(e - s for s, e in intervals) / max(len(audio) / SAMPLE_RATE, 1e-9)
    print(f"[VAD] {stem}: {len(intervals)} интервалов речи, {share:.0%} времени")
    return intervals


def inside_speech(t, intervals, margin=0.0):
    """True, если момент t лежит строго внутри какого-либо интервала речи."""
    starts = [s for s, _ in intervals]
    i = bisect.bisect_right(starts, t) - 1
    return i >= 0 and intervals[i][0] + margin < t < intervals[i][1] - margin


def merge_scenes_through_speech(scenes, speech_intervals, penalty=None, margin=0.0):
    """ЖЁСТКИЙ речевой фильтр (как раньше): граница внутри речи удаляется, сцена сливается с предыдущей.

    Нужен как baseline для сравнения. В фильмах с непрерывным закадровым текстом он удаляет
    большую часть границ, поэтому основной способ использовать речь: мягкие признаки в fusion_speech.
    penalty оставлен для совместимости со старым вызовом и не используется.
    """
    if not speech_intervals:
        return scenes
    intervals = sorted(speech_intervals)
    filtered = []
    for scene in scenes:
        if filtered and inside_speech(scene["start_time"], intervals, margin):
            filtered[-1]["end_time"] = scene["end_time"]
            filtered[-1]["cuts"] = filtered[-1].get("cuts", 0) + scene.get("cuts", 0)
        else:
            filtered.append(dict(scene))
    return filtered
