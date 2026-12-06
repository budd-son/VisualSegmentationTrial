import numpy as np


def hist_similarity(h1, h2):
    """Пересечение гистограмм (HSV): сумма поэлементных минимумов, от 0 до 1."""
    return float(np.minimum(h1, h2).sum())


def cosine_similarity(e1, e2):
    n1 = np.linalg.norm(e1)
    n2 = np.linalg.norm(e2)
    if n1 < 1e-9 or n2 < 1e-9:
        return 0.0
    return float(np.dot(e1, e2) / (n1 * n2))


def multi_embedding_similarity(embs_a, embs_b):
    """Максимум попарных косинусов между двумя наборами кадров."""
    if not embs_a or not embs_b:
        return 0.0
    best = -1.0
    for a in embs_a:
        na = np.linalg.norm(a)
        if na < 1e-9:
            continue
        for b in embs_b:
            nb = np.linalg.norm(b)
            if nb < 1e-9:
                continue
            c = float(np.dot(a, b) / (na * nb))
            if c > best:
                best = c
    return best


def similarity(sig1, sig2, method="hsv"):
    """Сходство двух шотов (у каждого несколько кадров): максимум по всем парам кадров."""
    if method == "hsv":
        if not sig1 or not sig2:
            return 0.0
        best = 0.0
        for h1 in sig1:
            for h2 in sig2:
                score = float(np.minimum(h1, h2).sum())
                if score > best:
                    best = score
        return best
    return multi_embedding_similarity(sig1, sig2)


# --------------------------------------------------------------------------
# Быстрая версия: сходства всех соседних шотов считаются одним махом (numpy).
# Нужна, чтобы перебирать десятки порогов без повторного вычисления сходств.
# --------------------------------------------------------------------------
def signatures_to_array(shots_with_sigs):
    """Список шотов -> массив (n_шотов, кадров, размер). None, если у шотов разное число кадров."""
    try:
        arr = np.stack([np.asarray(s["signature"], dtype=np.float32) for s in shots_with_sigs])
    except (ValueError, TypeError):
        return None
    return arr if arr.ndim == 3 and arr.shape[1] > 0 else None


def neighbour_similarities(shots_with_sigs, method, lookback):
    """D[i, d-1] = сходство шота i-d и шота i (максимум по парам кадров), d = 1..lookback.

    Возвращает None, если сигнатуры нельзя уложить в массив (тогда group_by_hist
    использует медленный проверенный путь).
    """
    sig = signatures_to_array(shots_with_sigs)
    if sig is None:
        return None
    n = len(sig)
    if method != "hsv":
        sig = sig / (np.linalg.norm(sig, axis=2, keepdims=True) + 1e-12)
    out = np.full((n, lookback), np.nan, np.float32)
    for d in range(1, lookback + 1):
        if n - d <= 0:
            break
        a, b = sig[: n - d], sig[d:]
        if method == "hsv":
            sims = np.minimum(a[:, :, None, :], b[:, None, :, :]).sum(-1)
        else:
            sims = np.einsum("nad,nbd->nab", a, b)
        out[d:, d - 1] = sims.reshape(n - d, -1).max(1)
    return out
