"""Silero VAD extraction utilities.

VAD intervals are cached as evidence for later experiments. They are not used
as a hard boundary veto in the canonical scene-segmentation pipeline.
"""
from __future__ import annotations

import csv
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SPEECH_DIR = PROJECT_ROOT / "data" / "speech"
VAD_SAMPLE_RATE = 16000
_VAD_MODEL = None
_GET_SPEECH_TIMESTAMPS = None


def _get_vad():
    global _VAD_MODEL, _GET_SPEECH_TIMESTAMPS
    if _VAD_MODEL is None:
        print("[VAD] Loading Silero VAD...")
        model, utils = torch.hub.load(
            repo_or_dir="snakers4/silero-vad",
            model="silero_vad",
            force_reload=False,
            onnx=False,
        )
        if not utils or not callable(utils[0]):
            raise RuntimeError("Silero VAD did not provide get_speech_timestamps")
        _VAD_MODEL = model.eval()
        _GET_SPEECH_TIMESTAMPS = utils[0]
    return _VAD_MODEL, _GET_SPEECH_TIMESTAMPS


def _extract_audio(video_path: Path) -> Path:
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    wav_path = Path(handle.name)
    handle.close()
    command = [
        "ffmpeg", "-nostdin", "-y", "-i", str(video_path),
        "-vn", "-ac", "1", "-ar", str(VAD_SAMPLE_RATE),
        "-acodec", "pcm_s16le", str(wav_path),
    ]
    try:
        subprocess.run(
            command, check=True, stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE, text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        wav_path.unlink(missing_ok=True)
        detail = getattr(exc, "stderr", None)
        raise RuntimeError(f"Audio extraction failed for {video_path}: {detail or exc}") from exc
    return wav_path


def _read_cached_intervals(path: Path):
    intervals = []
    with path.open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            start = float(row["start_time"])
            end = float(row["end_time"])
            if not (np.isfinite(start) and np.isfinite(end) and 0 <= start < end):
                raise ValueError(f"Invalid speech interval in {path}: {start}, {end}")
            intervals.append((start, end))
    return intervals


def get_speech(video_path):
    """Return VAD speech intervals as (start_seconds, end_seconds) tuples."""
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(video_path)

    cache_path = SPEECH_DIR / f"{video_path.stem}_speech.csv"
    if cache_path.is_file():
        return _read_cached_intervals(cache_path)

    model, get_speech_timestamps = _get_vad()
    wav_path = _extract_audio(video_path)
    try:
        with wave.open(str(wav_path), "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())

        if sample_rate != VAD_SAMPLE_RATE or channels != 1 or sample_width != 2:
            raise RuntimeError(
                "Unexpected WAV format: expected mono 16 kHz PCM16, got "
                f"rate={sample_rate}, channels={channels}, width={sample_width}"
            )

        audio = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        if audio.size == 0:
            intervals = []
        else:
            timestamps = get_speech_timestamps(
                torch.from_numpy(audio),
                model,
                sampling_rate=sample_rate,
                threshold=0.5,
                return_seconds=True,
            )
            intervals = [
                (float(item["start"]), float(item["end"]))
                for item in timestamps
                if float(item["end"]) > float(item["start"])
            ]

        SPEECH_DIR.mkdir(parents=True, exist_ok=True)
        with cache_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=["start_time", "end_time"])
            writer.writeheader()
            writer.writerows(
                {"start_time": start, "end_time": end}
                for start, end in intervals
            )
        print(f"[VAD] {video_path.stem}: {len(intervals)} intervals")
        return intervals
    finally:
        wav_path.unlink(missing_ok=True)
