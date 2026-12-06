"""Фильм целиком (сигнатуры + разметка + речь) и признаки склеек для слияния.

Работаем в «индексах склеек»: склейка i (1..n-1) лежит между шотами i-1 и i,
её время = начало шота i.
"""
import bisect
from dataclasses import dataclass, field

import numpy as np

from src.histogram_method.signature_cache import load_sigs
from src.histogram_method.similarity import signatures_to_array
from src.histogram_method.window_scores import shot_descriptors, window_scores, zscore_on_valid
from src.matchs.matchs_bound import SceneEvaluator
from src.speech.speech_cache import load_speech
from src.speech.speech_features import SPEECH_FEATURES, Speech, speech_features
from src.utils.datasets import METHODS


@dataclass
class Film:
    dataset: str
    name: str
    start: np.ndarray                    # начала шотов, с
    end: np.ndarray                      # концы шотов, с
    sig: dict                            # метод -> массив (n, кадров, размер)
    gt: list = field(default_factory=list)       # границы разметки, с
    gt_end: float = 0.0
    speech: object = None                # Speech или None
    scene_end: float = 0.0               # окно оценки: min(конец видео, конец разметки)
    valid: np.ndarray = None             # допустимые склейки (индексы)
    valid_set: frozenset = frozenset()
    reachable: frozenset = frozenset()   # достижимые границы разметки (индексы склеек)

    @property
    def key(self):
        return f"{self.dataset}/{self.name}"

    @property
    def n(self):
        return len(self.start)


def _nearest(t, starts):
    i = bisect.bisect_left(starts, t)
    if i == 0:
        return 0
    if i == len(starts):
        return len(starts) - 1
    return i if starts[i] - t < t - starts[i - 1] else i - 1


def load_film(ds, name, cfg, with_speech=False):
    """Фильм из кэша сигнатур. Если кэша нет, подсказывает, как его создать."""
    shots, arrays = None, {}
    for m in METHODS:
        sigs = load_sigs(name, m)
        if sigs is None:
            raise FileNotFoundError(
                f"Нет кэша сигнатур {name}_{m}.pkl в data/signatures_cache/. "
                "Положите кэш туда или создайте его из видео: python src/scripts/extract_cache.py")
        sigs = [s for s in sigs if s.get("signature") is not None]
        arr = signatures_to_array(sigs)
        if arr is None:
            raise ValueError(f"{name}/{m}: у шотов разное число кадров, пересоздайте кэш")
        arrays[m] = arr
        if shots is None:
            shots = sigs
        elif len(sigs) != len(shots):
            raise ValueError(f"{name}: число шотов различается между методами, пересоздайте кэш")

    start = np.array([s["start_time"] for s in shots], dtype=np.float64)
    end = np.maximum(np.array([s["end_time"] for s in shots], dtype=np.float64), start)  # обрезанный шот: нулевая длина
    ends = SceneEvaluator._read_scene_ends(str(ds.gt_dir / f"{name}.csv"))
    gt, gt_end = ends[:-1], ends[-1]

    film = Film(ds.name, name, start, end, arrays, gt, gt_end)
    film.scene_end = min(gt_end, float(end.max()))
    film.valid = np.array([i for i in range(1, film.n) if end[i - 1] <= film.scene_end], dtype=int)
    film.valid_set = frozenset(film.valid.tolist())
    tol, starts, reach = cfg.evaluation.reach_tol_sec, list(start), set()
    for g in gt:
        if g > film.scene_end + tol:
            continue
        j = _nearest(g, starts)
        if abs(start[j] - g) <= tol and j >= 1:
            reach.add(j)
    film.reachable = frozenset(reach & film.valid_set)
    if with_speech:
        iv = load_speech(name, ds.speech_dir)
        film.speech = Speech(iv) if iv is not None else None
    return film


def visual_feature_names(cfg):
    return [f"{m}_k{k}" for m in METHODS for k in cfg.fusion.window_ks]


def build_features(film, cfg):
    """{имя признака: массив по склейкам}. Визуальные оценки нормированы внутри фильма."""
    out = {}
    for m in METHODS:
        desc = shot_descriptors(film.sig[m], m)
        for k in cfg.fusion.window_ks:
            out[f"{m}_k{k}"] = zscore_on_valid(window_scores(film.sig[m], m, k, desc), film.valid)
    if film.speech is not None:
        out.update(speech_features(film.start, film.speech, cfg.speech.window_sec, cfg.speech.edge_cap_sec))
    return out


__all__ = ["Film", "load_film", "build_features", "visual_feature_names", "SPEECH_FEATURES"]
