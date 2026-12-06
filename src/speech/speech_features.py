"""Речевые признаки склейки (мягкое использование VAD).

Жёсткий фильтр удалял каждую склейку внутри речи; в закадровых фильмах это убивает 50-75% границ.
Здесь речь даёт числа, а вес каждого числа выучивает модель вместе с визуальными признаками.
"""
import numpy as np

SPEECH_FEATURES = ("sp_inside", "sp_before", "sp_after", "sp_delta", "sp_log_pause", "sp_log_edge")


class Speech:
    """Непересекающиеся интервалы речи и быстрые векторные запросы к ним."""

    def __init__(self, intervals):
        iv = sorted((float(s), float(e)) for s, e in intervals if e > s)
        merged = []
        for s, e in iv:
            if merged and s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        a = np.array(merged, dtype=np.float64).reshape(-1, 2)
        self.starts, self.ends = a[:, 0], a[:, 1]

    def covered_before(self, t):
        """Сколько секунд речи лежит левее t."""
        t = np.asarray(t, dtype=np.float64)
        if len(self.starts) == 0:
            return np.zeros_like(t)
        knots = np.empty(2 * len(self.starts))
        knots[0::2], knots[1::2] = self.starts, self.ends
        cum = np.empty_like(knots)
        cum[0::2] = np.r_[0.0, np.cumsum(self.ends - self.starts)[:-1]]
        cum[1::2] = np.cumsum(self.ends - self.starts)
        return np.interp(t, knots, cum)

    def fraction(self, t0, t1):
        """Доля отрезка [t0, t1], покрытая речью."""
        t0, t1 = np.asarray(t0, float), np.asarray(t1, float)
        return np.clip((self.covered_before(t1) - self.covered_before(t0)) / np.maximum(t1 - t0, 1e-9), 0.0, 1.0)

    def inside(self, t):
        t = np.asarray(t, float)
        if len(self.starts) == 0:
            return np.zeros(t.shape, bool)
        i = np.searchsorted(self.starts, t, side="right") - 1
        ok = i >= 0
        i = np.clip(i, 0, None)
        return ok & (t > self.starts[i]) & (t < self.ends[i])

    def pause_length(self, t, horizon):
        """Длина паузы, накрывающей t (0, если t внутри речи). До первой речи отсчёт от 0 с."""
        t = np.asarray(t, float)
        if len(self.starts) == 0:
            return np.full(t.shape, horizon)
        i = np.searchsorted(self.starts, t, side="right") - 1
        prev_end = np.where(i >= 0, self.ends[np.clip(i, 0, None)], 0.0)
        nxt = np.searchsorted(self.starts, t, side="right")
        next_start = np.where(nxt < len(self.starts), self.starts[np.clip(nxt, None, len(self.starts) - 1)], t + horizon)
        out = np.zeros(t.shape)
        in_pause = prev_end <= t
        out[in_pause] = np.minimum(next_start - prev_end, horizon)[in_pause]
        return out

    def edge_distance(self, t, cap):
        """Расстояние от t до ближайшего края речи, не больше cap."""
        t = np.asarray(t, float)
        if len(self.starts) == 0:
            return np.full(t.shape, cap)
        edges = np.sort(np.r_[self.starts, self.ends])
        j = np.searchsorted(edges, t)
        left = np.where(j > 0, t - edges[np.clip(j - 1, 0, None)], cap)
        right = np.where(j < len(edges), edges[np.clip(j, None, len(edges) - 1)] - t, cap)
        return np.minimum(np.minimum(left, right), cap)


def speech_features(cut_times, speech, window_sec=3.0, edge_cap_sec=30.0):
    """Шесть признаков для каждой склейки; cut_times[i] = время склейки i (начало шота i)."""
    t = np.asarray(cut_times, float)
    before = speech.fraction(t - window_sec, t)
    after = speech.fraction(t, t + window_sec)
    feats = {
        "sp_inside": speech.inside(t).astype(float),    # склейка внутри речи
        "sp_before": before,                            # доля речи в окне до склейки
        "sp_after": after,                              # доля речи в окне после склейки
        "sp_delta": np.abs(before - after),             # речь началась/закончилась у склейки
        "sp_log_pause": np.log1p(speech.pause_length(t, edge_cap_sec)),
        "sp_log_edge": np.log1p(speech.edge_distance(t, edge_cap_sec)),
    }
    for v in feats.values():
        v[0] = 0.0                                      # склейки 0 не существует
    return feats
