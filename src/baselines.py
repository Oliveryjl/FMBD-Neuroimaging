from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike


def _upper_triangular_flat(M: np.ndarray) -> np.ndarray:
    idx = np.triu_indices(M.shape[0], k=1)
    return M[idx]


def static_fc_features(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    C = np.corrcoef(X, rowvar=False)
    C = np.nan_to_num(C, nan=0.0, posinf=0.0, neginf=0.0)
    return _upper_triangular_flat(C)


def dynamic_fc_features(X: ArrayLike, window: int = 30, step: int = 5) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    T, R = X.shape
    if T < window:
        return np.concatenate([static_fc_features(X), np.zeros(R * (R - 1) // 2)])

    vecs = []
    for start in range(0, T - window + 1, step):
        vecs.append(static_fc_features(X[start:start + window]))
    V = np.vstack(vecs)
    return np.concatenate([V.mean(axis=0), V.std(axis=0)])


def dfa_hurst_1d(x: ArrayLike, scales: np.ndarray | None = None, order: int = 1) -> float:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 32:
        return np.nan

    y = np.cumsum(x - np.mean(x))
    if scales is None:
        scales = np.unique(np.floor(np.logspace(np.log10(8), np.log10(max(9, n // 4)), 10)).astype(int))

    Fs, Ss = [], []
    for s in scales:
        nseg = n // int(s)
        if nseg < 2:
            continue
        vals = []
        xx = np.arange(int(s))
        for start in range(0, nseg * int(s), int(s)):
            seg = y[start:start + int(s)]
            coef = np.polyfit(xx, seg, deg=order)
            vals.append(np.mean((seg - np.polyval(coef, xx)) ** 2))
        if vals:
            Fs.append(np.sqrt(np.mean(vals)))
            Ss.append(int(s))

    if len(Ss) < 3:
        return np.nan

    return float(np.polyfit(np.log(Ss), np.log(np.maximum(Fs, 1e-12)), 1)[0])


def hurst_features(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    h = np.asarray([dfa_hurst_1d(X[:, r]) for r in range(X.shape[1])], dtype=np.float64)
    # Keep one value per atlas region.  Cohort-level imputation is deliberately
    # deferred to the training folds rather than performed during extraction.
    return h


def alff_falff_features(X: ArrayLike, tr: float = 3.0, low_band=(0.01, 0.08)) -> np.ndarray:
    """
    ROI-level ALFF/fALFF approximation from ROI time series.
    This is not voxel-level ALFF, but it is a useful baseline when only ROI signals are available.
    """
    X = np.asarray(X, dtype=np.float64)
    X = X - X.mean(axis=0, keepdims=True)
    T, R = X.shape
    freqs = np.fft.rfftfreq(T, d=tr)
    amp = np.abs(np.fft.rfft(X, axis=0))

    low = (freqs >= low_band[0]) & (freqs <= low_band[1])
    nonzero = freqs > 0

    alff = amp[low].mean(axis=0) if np.any(low) else np.zeros(R)
    total = amp[nonzero].sum(axis=0) + 1e-8
    falff = amp[low].sum(axis=0) / total if np.any(low) else np.zeros(R)

    # Regional tokens are required by the paper's conventional and learned
    # baselines.  Returning only four scan-level summaries would erase the
    # atlas-level information used by those comparisons.
    return np.concatenate([alff, falff]).astype(np.float64)


def roi_signal_summary_features(X: ArrayLike) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    skew = ((X - mean) ** 3).mean(axis=0) / (std ** 3 + 1e-8)
    kurt = ((X - mean) ** 4).mean(axis=0) / (std ** 4 + 1e-8)
    return np.concatenate([mean, std, skew, kurt]).astype(np.float64)
