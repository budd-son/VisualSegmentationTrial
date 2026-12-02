"""Compatibility wrappers around the canonical CLIP extractor."""
from src.histogram_method.shot_signature import _clip_embedding, shot_clip_signature


def frame_clip_signature(frame_bgr):
    return _clip_embedding(frame_bgr)
