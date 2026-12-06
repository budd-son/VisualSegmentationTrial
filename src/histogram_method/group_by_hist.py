import numpy as np

from src.histogram_method.similarity import neighbour_similarities, similarity


def _make_scene(shots):
    start = shots[0]["start_time"]
    end = shots[-1]["end_time"]
    return {
        "start_time": start,
        "end_time": end,
        "duration": end - start,
        "cuts": len(shots),
    }


def compute_adaptive_threshold(shots_with_sigs, method, k=1.0, thr_mode="std"):
    """Порог по статистике сходств соседних шотов (режимы std и percentile)."""
    sims = [similarity(shots_with_sigs[i]["signature"], shots_with_sigs[i + 1]["signature"], method=method)
            for i in range(len(shots_with_sigs) - 1)]
    if not sims:
        return 0.0
    sims = np.array(sims, dtype=np.float32)

    if thr_mode == "percentile":
        thr = float(np.percentile(sims, k))
        print(f"[{method}] threshold (percentile k={k}%): thr={thr:.3f} "
              f"(mean={sims.mean():.3f}, std={sims.std():.3f})")
    else:
        mean_sim, std_sim = float(sims.mean()), float(sims.std())
        thr = mean_sim - k * std_sim
        print(f"[{method}] threshold (mean - {k}*std): thr={thr:.3f} "
              f"(mean={mean_sim:.3f}, std={std_sim:.3f})")
    return thr


def group_shots_by_hist(shots_with_sigs,
                        threshold=None,
                        lookback=5,
                        min_duration=2.0,
                        min_shots=2,
                        method="hsv",
                        k=1.0,
                        thr_mode="std",
                        sims=None):
    """Старое правило группировки шотов в сцены (baseline).

    Шот присоединяется к текущей сцене, если его сходство с последними `lookback`
    шотами сцены не ниже порога. Иначе ставится граница, но только если сцена уже
    не короче min_duration секунд и содержит не меньше min_shots шотов
    (принудительное слияние).

    sims: готовые сходства из neighbour_similarities (чтобы не считать заново
    для каждого порога). Если None, считаются здесь.
    """
    if threshold is None:
        threshold = compute_adaptive_threshold(shots_with_sigs, method, k=k, thr_mode=thr_mode)
    if not shots_with_sigs:
        return []

    if sims is None:
        sims = neighbour_similarities(shots_with_sigs, method, lookback)
    if sims is None:                                   # нестандартные сигнатуры: медленный путь
        return _group_slow(shots_with_sigs, threshold, lookback, min_duration, min_shots, method)

    scenes = []
    first = 0                                          # текущая сцена = шоты first..i-1
    for i in range(1, len(shots_with_sigs)):
        lo = max(first, i - lookback)                  # последние lookback шотов ТЕКУЩЕЙ сцены
        best = float(np.nanmax(sims[i, : i - lo])) if i - lo > 0 else 0.0
        if best >= threshold:
            continue
        duration = shots_with_sigs[i - 1]["end_time"] - shots_with_sigs[first]["start_time"]
        if duration < min_duration or (i - first) < min_shots:
            continue                                   # принудительно склеиваем
        scenes.append(_make_scene(shots_with_sigs[first:i]))
        first = i
    scenes.append(_make_scene(shots_with_sigs[first:]))
    return scenes


def _group_slow(shots, threshold, lookback, min_duration, min_shots, method):
    """Исходная (медленная) реализация, нужна как запасной путь и для проверки быстрой."""
    scenes, current = [], []
    for shot in shots:
        sig = shot["signature"]
        if not current:
            current.append(shot)
            continue
        recent = current[-lookback:]
        best = max(similarity(s["signature"], sig, method=method) for s in recent)
        if best >= threshold:
            current.append(shot)
            continue
        duration = current[-1]["end_time"] - current[0]["start_time"]
        if duration < min_duration or len(current) < min_shots:
            current.append(shot)
        else:
            scenes.append(_make_scene(current))
            current = [shot]
    if current:
        scenes.append(_make_scene(current))
    return scenes
