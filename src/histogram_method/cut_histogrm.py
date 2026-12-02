"""Compatibility wrappers around the canonical HSV extractor."""
from src.histogram_method.shot_signature import _hsv_histogram, shot_hsv_signature


def frame_hsv_signature(
    frame_bgr, scale=0.5, h_bins=8, s_bins=8, v_bins=8,
):
    return _hsv_histogram(frame_bgr, scale, h_bins, s_bins, v_bins)
