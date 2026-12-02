"""Extract a fixed set of frame descriptors for every detected shot.

Three approximately equally spaced frames are sampled per shot. The
configuration therefore does not expose a frame_step parameter: it was
previously accepted but never used by this implementation.
"""
from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import torch


_CLIP_MODEL = None
_CLIP_PREPROCESS = None
_DINO_MODEL = None
_DINO_PROCESSOR = None
_DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _get_clip_model():
    global _CLIP_MODEL, _CLIP_PREPROCESS
    if _CLIP_MODEL is None:
        import open_clip
        print("[CLIP] Loading ViT-B/32...")
        model, _, preprocess = open_clip.create_model_and_transforms(
            "ViT-B-32", pretrained="openai"
        )
        _CLIP_MODEL = model.to(_DEVICE).eval()
        _CLIP_PREPROCESS = preprocess
    return _CLIP_MODEL, _CLIP_PREPROCESS


def _get_dino_model():
    global _DINO_MODEL, _DINO_PROCESSOR
    if _DINO_MODEL is None:
        from transformers import AutoImageProcessor, AutoModel
        model_name = "facebook/dinov2-base"
        print(f"[DINOv2] Loading {model_name}...")
        _DINO_PROCESSOR = AutoImageProcessor.from_pretrained(model_name)
        _DINO_MODEL = AutoModel.from_pretrained(model_name).to(_DEVICE).eval()
    return _DINO_MODEL, _DINO_PROCESSOR


def _extract_three_frames(video_path, shots):
    """Read up to three unique, evenly spaced frames from each shot."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not math.isfinite(fps) or fps <= 0 or total_frames <= 0:
            raise RuntimeError(
                f"Invalid video metadata for {video_path}: "
                f"fps={fps}, frame_count={total_frames}"
            )

        video_duration = total_frames / fps
        result = []
        for shot_index, shot in enumerate(shots):
            start_time = float(shot["start_time"])
            end_time = float(shot["end_time"])
            if not (math.isfinite(start_time) and math.isfinite(end_time)):
                raise ValueError(f"Non-finite shot timestamps at index {shot_index}")
            if start_time < 0 or end_time <= start_time or start_time >= video_duration:
                raise ValueError(
                    f"Invalid shot interval at index {shot_index}: "
                    f"{start_time}..{end_time} for video duration {video_duration}"
                )
            if end_time > video_duration + (1.0 / fps):
                raise ValueError(
                    f"Shot {shot_index} ends after video duration: "
                    f"{end_time} > {video_duration}"
                )

            start_frame = max(0, min(total_frames - 1, int(math.floor(start_time * fps))))
            # Treat the end timestamp as exclusive.
            end_frame = max(start_frame + 1, min(total_frames, int(math.ceil(end_time * fps))))
            length = end_frame - start_frame
            positions = sorted({
                min(end_frame - 1, start_frame + int(round(length * fraction)))
                for fraction in (0.25, 0.50, 0.75)
            })

            frames = []
            for frame_index in positions:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
                ok, frame = cap.read()
                if ok and frame is not None:
                    frames.append(frame)
            result.append(frames)
        return result
    finally:
        cap.release()


def _hsv_histogram(frame_bgr, scale=0.5, h_bins=8, s_bins=8, v_bins=8):
    if not (0 < scale <= 1):
        raise ValueError("HSV scale must be in (0, 1]")
    if min(h_bins, s_bins, v_bins) < 1:
        raise ValueError("HSV histogram bin counts must be positive")

    if scale != 1.0:
        height, width = frame_bgr.shape[:2]
        frame_bgr = cv2.resize(
            frame_bgr,
            (max(1, int(round(width * scale))), max(1, int(round(height * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist(
        [hsv], [0, 1, 2], None,
        [h_bins, s_bins, v_bins],
        [0, 180, 0, 256, 0, 256],
    ).flatten().astype(np.float32)
    total = float(hist.sum())
    if total <= 0:
        return None
    return hist / total


@torch.inference_mode()
def _clip_embedding(frame_bgr):
    from PIL import Image
    model, preprocess = _get_clip_model()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    tensor = preprocess(Image.fromarray(rgb)).unsqueeze(0).to(_DEVICE)
    embedding = model.encode_image(tensor)
    embedding = torch.nn.functional.normalize(embedding, dim=-1)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


@torch.inference_mode()
def _dino_embedding(frame_bgr):
    from PIL import Image
    model, processor = _get_dino_model()
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    inputs = {key: value.to(_DEVICE) for key, value in inputs.items()}
    outputs = model(**inputs)
    # Use the CLS token consistently as the global frame representation.
    embedding = outputs.last_hidden_state[:, 0]
    embedding = torch.nn.functional.normalize(embedding, dim=-1)
    return embedding.squeeze(0).cpu().numpy().astype(np.float32)


def shot_hsv_signature(
    video_path, shots, scale=0.5, h_bins=8, s_bins=8, v_bins=8,
):
    frames_by_shot = _extract_three_frames(video_path, shots)
    result = []
    for shot, frames in zip(shots, frames_by_shot):
        signatures = [
            _hsv_histogram(frame, scale, h_bins, s_bins, v_bins)
            for frame in frames
        ]
        signatures = [signature for signature in signatures if signature is not None]
        result.append({**shot, "signature": signatures or None})
    return result


def shot_clip_signature(video_path, shots):
    frames_by_shot = _extract_three_frames(video_path, shots)
    result = []
    for shot, frames in zip(shots, frames_by_shot):
        signatures = [_clip_embedding(frame) for frame in frames]
        result.append({**shot, "signature": signatures or None})
    return result


def shot_dino_signature(video_path, shots):
    frames_by_shot = _extract_three_frames(video_path, shots)
    result = []
    for shot, frames in zip(shots, frames_by_shot):
        signatures = [_dino_embedding(frame) for frame in frames]
        result.append({**shot, "signature": signatures or None})
    return result


def shot_signature(video_path, shots, method="hsv", **kwargs):
    if method == "hsv":
        return shot_hsv_signature(video_path, shots, **kwargs)
    if method == "clip":
        if kwargs:
            raise TypeError(f"Unexpected CLIP options: {sorted(kwargs)}")
        return shot_clip_signature(video_path, shots)
    if method == "dino":
        if kwargs:
            raise TypeError(f"Unexpected DINO options: {sorted(kwargs)}")
        return shot_dino_signature(video_path, shots)
    raise ValueError(f"Unknown signature method: {method}")
