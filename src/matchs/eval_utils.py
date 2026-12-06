"""Общие утилиты оценки: загрузка границ и шотов, матчинг, подписи и группы методов.

Единственное место, где объявлено, как называются методы и к какой группе они относятся:
по группам ev_all.py печатает таблицу, а plotter.py раскрашивает графики.
"""
from __future__ import annotations

import bisect
import csv
from pathlib import Path


def load_bounds(path: Path | str) -> list[float]:
    """Возвращает список end_sec (все строки, кроме последней: она конец видео)."""
    p = Path(path)
    if not p.exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows:
        return []
    ek = next(k for k in rows[0] if k.startswith("end"))
    return [float(r[ek]) for r in rows[:-1]]


def load_scene_ends(path: Path | str) -> list[float]:
    """Все end_sec сцен, включая последнюю (конец размеченного фильма)."""
    p = Path(path)
    if not p.exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows:
        return []
    ek = next(k for k in rows[0] if k.startswith("end"))
    return [float(r[ek]) for r in rows]


def load_shots(path: Path | str) -> list[float]:
    """Читает *_shots.csv: первый столбец = время начала шота (склейки), в секундах."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[float] = []
    for r in csv.reader(open(p, encoding="utf-8")):
        try:
            out.append(float(r[0]))
        except (ValueError, IndexError):
            pass
    return sorted(set(out))


def nearest_idx(t: float, s: list[float]) -> int:
    """Индекс ближайшего шота к моменту t."""
    i = bisect.bisect_left(s, t)
    if i == 0:
        return 0
    if i == len(s):
        return len(s) - 1
    return i if s[i] - t < t - s[i - 1] else i - 1


def match_count(pred_idx: list[int], gt_idx: list[int], tol: int) -> int:
    """Жадный 1-к-1 матчинг по ближайшему (как в SceneEvaluator._match)."""
    used: set[int] = set()
    tp = 0
    for p in pred_idx:
        best, bd = None, 10 ** 9
        for j, g in enumerate(gt_idx):
            if j in used:
                continue
            d = abs(p - g)
            if d < bd:
                bd, best = d, j
        if bd <= tol:
            used.add(best)
            tp += 1
    return tp


# --------------------------------------------------------------------------- группы методов
BASELINES = {"allcuts": "все склейки", "grid": "сетка", "random": "случайные (по числу границ разметки)"}
OLD = {"hsv": "HSV", "clip": "CLIP", "dino": "DINOv2"}

GROUP_TITLES = {
    "baseline": "baseline",
    "old": "старое правило",
    "old_speech": "старое правило + жёсткий VAD",
    "window": "оконная оценка",
    "combo": "OR / AND",
    "fusion": "слияние признаков",
    "fusion_speech": "слияние + речь (VAD)",
}


def classify(method: str) -> tuple[str, str]:
    """(группа, подпись) по имени папки result_<method>."""
    if method in BASELINES:
        return "baseline", BASELINES[method]
    if method in OLD:
        return "old", OLD[method]
    if method.endswith("_speech") and method[:-7] in OLD:
        return "old_speech", f"{OLD[method[:-7]]} + VAD"
    if method.startswith("win_") and method[4:] in OLD:
        return "window", f"окно {OLD[method[4:]]}"
    if method == "fusion":
        return "fusion", "слияние"
    if method == "fusion_speech":
        return "fusion_speech", "слияние + речь"
    if method.endswith(("_or", "_and")):
        a, _, rest = method.partition("_")
        b, _, mode = rest.partition("_")
        return "combo", f"{mode.upper()}({OLD.get(a, a)}, {OLD.get(b, b)})"
    return "other", method


def has_speech(method: str) -> bool:
    return classify(method)[0] in ("old_speech", "fusion_speech")
