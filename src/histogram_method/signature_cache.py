"""Кэш сигнатур шотов: data/signatures_cache/<видео>_<метод>.pkl.

Формат тот же, что был в cv_threshold.py: список словарей
{start_time, end_time, signature: [вектор кадра, ...]}, эмбеддинги CLIP/DINO уже
центрированы по фильму. pickle читаем только собственный кэш проекта.
"""
import pickle
from pathlib import Path

from src.utils.datasets import SIGNATURES_DIR


def sig_path(stem, method):
    return SIGNATURES_DIR / f"{stem}_{method}.pkl"


def load_sigs(stem, method):
    """Сигнатуры из кэша или None, если кэша нет."""
    p = sig_path(stem, method)
    if not p.exists():
        return None
    with open(p, "rb") as f:
        return pickle.load(f)


def build_sigs(video_path, method, cfg, shots_dir=None):
    """Считает сигнатуры из видео и кладёт в кэш (нужны видео и torch/open_clip/transformers)."""
    # тяжёлые импорты здесь, чтобы оценка по готовому кэшу не требовала torch и scenedetect
    from src.histogram_method.centering import center_embeddings
    from src.histogram_method.shot_signature import shot_signature
    from src.scene_detect import detect_scenes

    shots = detect_scenes(str(video_path), threshold=cfg.shots.threshold, detector=cfg.shots.detector,
                          min_scene_len=cfg.shots.min_scene_len, cache_dir=shots_dir)
    if not shots:
        return None
    if method == "hsv":
        h = cfg.signature.hsv
        kw = dict(scale=h.scale, frame_step=h.frame_step, h_bins=h.h_bins, s_bins=h.s_bins, v_bins=h.v_bins)
    elif method == "clip":
        kw = dict(frame_step=cfg.signature.clip.frame_step)
    else:
        kw = dict(frame_step=cfg.signature.dino.frame_step)
    sigs = shot_signature(str(video_path), shots, method=method, **kw)
    sigs = [s for s in sigs if s.get("signature") is not None]
    if method in ("clip", "dino"):
        sigs = center_embeddings(sigs, method)
    SIGNATURES_DIR.mkdir(parents=True, exist_ok=True)
    with open(sig_path(Path(video_path).stem, method), "wb") as f:
        pickle.dump(sigs, f)
    return sigs


def get_sigs(stem, method, cfg=None, video_path=None, shots_dir=None):
    """Из кэша; если кэша нет и дано видео, считает и сохраняет. Иначе None."""
    sigs = load_sigs(stem, method)
    if sigs is None and video_path is not None and cfg is not None:
        sigs = build_sigs(video_path, method, cfg, shots_dir)
    return sigs
