"""Слияние оконных оценок трёх признаков: логистическая регрессия + выбор порога.

Протоколы без утечки разметки:
  lofo        для каждого фильма модель и порог выбираются по ОСТАЛЬНЫМ фильмам корпуса;
  calibrated  веса обучены на другом корпусе (source), порог подбирается на целевом корпусе
              по остальным его видео (сам фильм порог не определяет).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


def make_grid(g):
    """Сетка порогов из секции конфига (границы включены)."""
    return np.round(np.arange(g.start, g.stop + g.step * 0.01, g.step), 4)


def peak_mask(score, radius):
    """True там, где оценка не меньше всех соседей в окне ±radius (немаксимумы подавляются)."""
    s = score.astype(float).copy()
    s[0] = -np.inf                                   # склейки 0 не существует
    padded = np.pad(s, radius, constant_values=-np.inf)
    window_max = np.max([padded[j: j + len(s)] for j in range(2 * radius + 1)], axis=0)
    return s >= window_max


class CutScores:
    """Оценки склеек одного фильма: число найденных границ и верных попаданий при любом пороге."""

    def __init__(self, film, score, nms_radius):
        self.film, self.score = film, score
        mask = peak_mask(score, nms_radius)
        cand = film.valid[mask[film.valid]]
        order = np.argsort(-score[cand], kind="stable")
        self.cand = cand[order]
        tp = np.fromiter((int(i) in film.reachable for i in self.cand), dtype=np.int64, count=len(self.cand))
        self._cum_tp = np.cumsum(tp)
        self._neg = -score[self.cand]

    def counts(self, thr):
        n = int(np.searchsorted(self._neg, -thr, side="right"))
        return (int(self._cum_tp[n - 1]) if n else 0), n

    def picks(self, thr):
        n = int(np.searchsorted(self._neg, -thr, side="right"))
        return sorted(int(i) for i in self.cand[:n])


def _f1(tp, n, g):
    p = tp / n if n else 0.0
    r = tp / g if g else 0.0
    return 2 * p * r / (p + r) if p + r else 0.0


class Scorer:
    """Метод, дающий оценку каждой склейке: граница = пик оценки выше порога."""

    def __init__(self, score_fn, grid, nms):
        self.score_fn, self.grid, self.nms, self._memo = score_fn, grid, nms, {}

    def cut_scores(self, film):
        if film.key not in self._memo:
            self._memo[film.key] = CutScores(film, self.score_fn(film), self.nms)
        return self._memo[film.key]

    def counts(self, film, thr):
        return self.cut_scores(film).counts(thr)

    def picks(self, film, thr):
        return self.cut_scores(film).picks(thr)


def choose_threshold(scorer, films):
    """Порог с максимальным микро-F1 на films; при равенстве берётся меньший."""
    g = sum(len(f.reachable) for f in films)
    best_f, best_thr = -1.0, float(scorer.grid[0])
    for thr in scorer.grid:
        tp = n = 0
        for f in films:
            a, b = scorer.counts(f, float(thr))
            tp += a
            n += b
        f1 = _f1(tp, n, g)
        if f1 > best_f:
            best_f, best_thr = f1, float(thr)
    return best_thr, best_f


# ----------------------------------------------------------------------------- обучение
def fit_lr(train, feats, names, cfg):
    """Логистическая регрессия по признакам names. Возвращает Scorer (+ веса в .weights)."""
    X = np.concatenate([np.stack([feats[f.key][n] for n in names], 1)[f.valid] for f in train])
    y = np.concatenate([np.array([1 if int(i) in f.reachable else 0 for i in f.valid]) for f in train])
    scaler = StandardScaler().fit(X)
    lr = LogisticRegression(C=cfg.fusion.C, class_weight="balanced", max_iter=cfg.fusion.max_iter)
    lr.fit(scaler.transform(X), y)

    def score(film):
        s = np.full(film.n, -99.0)
        Xf = np.stack([feats[film.key][n] for n in names], 1)[film.valid]
        s[film.valid] = lr.decision_function(scaler.transform(Xf))
        return s

    sc = Scorer(score, make_grid(cfg.fusion.grid_logit), cfg.fusion.nms_radius)
    sc.weights = dict(zip(names, lr.coef_[0].tolist()))
    return sc


def fit_window(train, feats, method, cfg):
    """Оконная оценка одного признака: размер окна k и порог выбираются по train."""
    grid = make_grid(cfg.fusion.grid_z)
    g = sum(len(f.reachable) for f in train)
    best = (-1.0, None)
    for k in cfg.fusion.window_ks:
        cand = Scorer(lambda f, k=k: feats[f.key][f"{method}_k{k}"], grid, cfg.fusion.nms_radius)
        for thr in grid:
            tp = n = 0
            for f in train:
                a, b = cand.counts(f, float(thr))
                tp += a
                n += b
            f1 = _f1(tp, n, g)
            if f1 > best[0]:
                best = (f1, cand)
    return best[1]


# ----------------------------------------------------------------------------- протоколы
def run_lofo(films, fit_fn):
    """leave-one-film-out. fit_fn(train_films) -> Scorer. Возвращает (предсказания, пороги)."""
    preds, thrs = {}, {}
    for held in films:
        train = [f for f in films if f is not held]
        scorer = fit_fn(train)
        thr, _ = choose_threshold(scorer, train)
        preds[held.key], thrs[held.key] = scorer.picks(held, thr), thr
    return preds, thrs


def run_calibrated(source, target, fit_fn):
    """Веса с source, порог по остальным видео target (leave-one-video-out)."""
    scorer = fit_fn(source)
    preds, thrs = {}, {}
    for held in target:
        others = [f for f in target if f is not held]
        thr, _ = choose_threshold(scorer, others)
        preds[held.key], thrs[held.key] = scorer.picks(held, thr), thr
    return preds, thrs


def run_transfer(source, target, fit_fn):
    """Веса и порог с source, к target применяется без подгонки."""
    scorer = fit_fn(source)
    thr, _ = choose_threshold(scorer, source)
    return {f.key: scorer.picks(f, thr) for f in target}, {f.key: thr for f in target}
