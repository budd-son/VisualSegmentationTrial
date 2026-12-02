"""Compatibility wrappers around the canonical DINOv2 extractor."""
from src.histogram_method.shot_signature import _dino_embedding, shot_dino_signature


def frame_dino_signature(frame_bgr):
    return _dino_embedding(frame_bgr)
