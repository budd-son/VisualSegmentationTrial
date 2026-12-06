"""Оконная оценка границы (идея TextTiling, Hearst 1997, перенесённая на шоты).

Для склейки i берём k шотов слева и k шотов справа и считаем их среднее сходство.
Чем сильнее окна различаются, тем больше склейка похожа на границу сцены.
Оценка нормируется внутри фильма (z-оценка): у каждого фильма свой масштаб сходств,
поэтому один общий порог на сыром сходстве плохо переносится между фильмами.
"""
import numpy as np


def shot_descriptors(sig, method):
    """(n, кадров, размер) -> (n, размер): среднее по кадрам шота; эмбеддинги нормируются заново."""
    d = sig.mean(axis=1)
    if method != "hsv":
        d = d / (np.linalg.norm(d, axis=1, keepdims=True) + 1e-12)
    return d


def band_similarities(d, method, max_offset):
    """B[o, j] = сходство шотов j и j+o. HSV: пересечение гистограмм, остальное: косинус."""
    n = len(d)
    out = np.full((max_offset + 1, n), np.nan, np.float32)
    for o in range(1, min(max_offset, n - 1) + 1):
        a, b = d[: n - o], d[o:]
        out[o, : n - o] = np.minimum(a, b).sum(1) if method == "hsv" else (a * b).sum(1)
    return out


def window_scores(sig, method, k, desc=None):
    """score[i], i = 1..n-1: чем выше, тем больше склейка i похожа на границу. score[0] не используется."""
    d = shot_descriptors(sig, method) if desc is None else desc
    n = len(d)
    band = band_similarities(d, method, 2 * k)
    score = np.zeros(n)
    for i in range(1, n):
        left = np.arange(max(0, i - k), i)
        right = np.arange(i, min(n, i + k))
        offs = right[None, :] - left[:, None]          # смещения всех пар (слева, справа)
        score[i] = -float(band[offs, left[:, None]].mean())
    return score


def zscore_on_valid(score, valid):
    """Нормировка по допустимым склейкам фильма (valid: массив индексов)."""
    v = score[valid]
    return (score - v.mean()) / (v.std() + 1e-9)
