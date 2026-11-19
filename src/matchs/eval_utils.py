"""Общие утилиты для оценки: загрузка границ, шотов, матчинг.

Должны совпадать 1-в-1 с логикой eval_with_random_baseline.py,
иначе числа между скриптами будут несравнимы.
"""
from __future__ import annotations

import bisect
import csv
from pathlib import Path


def load_bounds(path: Path | str) -> list[float]:
    """Возвращает список end_sec (все строки, кроме последней — она конец видео)."""
    p = Path(path)
    if not p.exists():
        return []
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    if not rows:
        return []
    ek = next(k for k in rows[0] if k.startswith("end"))
    return [float(r[ek]) for r in rows[:-1]]


def load_shots(path: Path | str) -> list[float]:
    """Читает *_shots.csv: первый столбец = время склейки в секундах."""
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
    """Жадный 1-к-1 матчинг по ближайшему. Тот же, что в eval_with_random_baseline.py."""
    used: set[int] = set()
    tp = 0
    for p in pred_idx:
        best, bd = None, 10**9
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