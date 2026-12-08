from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike


@dataclass
class MFDFAResult:
    q: np.ndarray
    scales: np.ndarray
    Hq: np.ndarray
    tau: np.ndarray
    alpha: np.ndarray
    f_alpha: np.ndarray
    delta_H: float
    delta_alpha: float
    Df: float
    Pc: float
    alpha0: float
    f0: float
    fwhm: float


def _segment_variances(profile: np.ndarray, scale: int, order: int) -> np.ndarray:
    n = len(profile)
    nseg = n // scale
    x = np.arange(scale, dtype=float)
    vals = []

    for start in range(0, nseg * scale, scale):
        seg = profile[start:start + scale]
        coef = np.polyfit(x, seg, deg=order)
        vals.append(np.mean((seg - np.polyval(coef, x)) ** 2))

    for start in range(n - nseg * scale, n, scale):
        seg = profile[start:start + scale]
        if len(seg) == scale:
            coef = np.polyfit(x, seg, deg=order)
            vals.append(np.mean((seg - np.polyval(coef, x)) ** 2))

    return np.asarray(vals, dtype=np.float64)


def _fwhm(alpha: np.ndarray, f_alpha: np.ndarray) -> float:
    if len(alpha) < 3:
        return 0.0

    order = np.argsort(alpha)
    a = alpha[order]
    f = f_alpha[order]
    fmax = np.nanmax(f)
    half = fmax / 2.0
    above = f >= half

    if not np.any(above):
        return 0.0

    idx = np.where(above)[0]
    return float(a[idx[-1]] - a[idx[0]])


def mfdfa_1d(
    x: ArrayLike,
    q: ArrayLike | None = None,
    scales: ArrayLike | None = None,
    order: int = 1,
    eps: float = 1e-12,
) -> MFDFAResult:
    """
    MFDFA estimator. Features are named to match the planned paper design:
    H(q), Delta H, Delta alpha, Df, Pc.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x[np.isfinite(x)]
    n = len(x)
    if n < 32:
        raise ValueError(f"Time series too short: {n}")

    if q is None:
        q = np.asarray([-5, -3, -1, 0, 1, 3, 5], dtype=np.float64)
    else:
        q = np.asarray(q, dtype=np.float64)

    if scales is None:
        min_s = max(8, order + 3)
        max_s = max(min_s + 1, n // 4)
        scales = np.unique(np.floor(np.logspace(np.log10(min_s), np.log10(max_s), 12)).astype(int))
    else:
        scales = np.asarray(scales, dtype=int)

    profile = np.cumsum(x - np.mean(x))
    valid_scales = []
    F = []

    for s in scales:
        vars_s = _segment_variances(profile, int(s), order=order)
        vars_s = np.maximum(vars_s, eps)
        if len(vars_s) < 4:
            continue

        f_s = []
        for qq in q:
            if abs(qq) < eps:
                f_s.append(np.exp(0.5 * np.mean(np.log(vars_s))))
            else:
                f_s.append(np.mean(vars_s ** (qq / 2.0)) ** (1.0 / qq))
        valid_scales.append(int(s))
        F.append(f_s)

    if len(valid_scales) < 4:
        raise ValueError("Not enough valid scales for MFDFA.")

    scales = np.asarray(valid_scales, dtype=int)
    F = np.asarray(F, dtype=np.float64).T

    log_s = np.log(scales.astype(float))
    Hq = np.zeros(len(q), dtype=np.float64)
    for i in range(len(q)):
        Hq[i] = np.polyfit(log_s, np.log(np.maximum(F[i], eps)), deg=1)[0]

    tau = q * Hq - 1.0
    alpha = np.gradient(tau, q)
    f_alpha = q * alpha - tau

    delta_H = float(np.nanmax(Hq) - np.nanmin(Hq))
    delta_alpha = float(np.nanmax(alpha) - np.nanmin(alpha))

    # Ni-style MFS features computed from the estimated singularity spectrum.
    # q>0 corresponds to high-probability/concentrated regions, q<0 to low-probability/rarified regions.
    pos_idx = int(np.argmax(q))
    neg_idx = int(np.argmin(q))
    Df = float(f_alpha[pos_idx] - f_alpha[neg_idx])

    zero_idx = int(np.argmin(np.abs(q)))
    alpha0 = float(alpha[zero_idx])
    f0 = float(f_alpha[zero_idx])
    fwhm = _fwhm(alpha, f_alpha)
    Pc = float((alpha0 / (f0 + eps)) * fwhm)

    return MFDFAResult(
        q=q,
        scales=scales,
        Hq=Hq,
        tau=tau,
        alpha=alpha,
        f_alpha=f_alpha,
        delta_H=delta_H,
        delta_alpha=delta_alpha,
        Df=Df,
        Pc=Pc,
        alpha0=alpha0,
        f0=f0,
        fwhm=fwhm,
    )


def mfdfa_subject_features(
    X: ArrayLike,
    q: ArrayLike | None = None,
    scales: ArrayLike | None = None,
    order: int = 1,
) -> tuple[np.ndarray, dict]:
    """
    Return subject-level multifractal features:
      mean H(q), std H(q), mean DeltaH/std, mean DeltaAlpha/std,
      mean Df/std, mean Pc/std, mean alpha0/std.
    """
    X = np.asarray(X, dtype=np.float64)
    T, R = X.shape

    results = []
    failures = 0
    for r in range(R):
        try:
            results.append(mfdfa_1d(X[:, r], q=q, scales=scales, order=order))
        except Exception:
            failures += 1

    if not results:
        raise RuntimeError("MFDFA failed for all ROIs.")

    H = np.vstack([res.Hq for res in results])
    delta_H = np.asarray([res.delta_H for res in results])
    delta_alpha = np.asarray([res.delta_alpha for res in results])
    Df = np.asarray([res.Df for res in results])
    Pc = np.asarray([res.Pc for res in results])
    alpha0 = np.asarray([res.alpha0 for res in results])

    vec = np.concatenate([
        H.mean(axis=0), H.std(axis=0),
        [delta_H.mean(), delta_H.std()],
        [delta_alpha.mean(), delta_alpha.std()],
        [Df.mean(), Df.std()],
        [Pc.mean(), Pc.std()],
        [alpha0.mean(), alpha0.std()],
    ]).astype(np.float64)

    meta = {
        "q": results[0].q.tolist(),
        "scales": results[0].scales.tolist(),
        "n_rois": int(R),
        "n_rois_used": int(len(results)),
        "n_rois_failed": int(failures),
        "delta_H_mean": float(delta_H.mean()),
        "delta_alpha_mean": float(delta_alpha.mean()),
        "Df_mean": float(Df.mean()),
        "Pc_mean": float(Pc.mean()),
    }
    return vec, meta


def mfdfa_feature_names(q: ArrayLike | None = None) -> list[str]:
    """Return names in exactly the order used by ``mfdfa_subject_features``."""
    if q is None:
        q_values = np.asarray([-5, -3, -1, 0, 1, 3, 5], dtype=np.float64)
    else:
        q_values = np.asarray(q, dtype=np.float64)

    def q_name(value: float) -> str:
        return f"{value:g}".replace("-", "m").replace(".", "p")

    names = [f"Hq_mean_q{q_name(v)}" for v in q_values]
    names += [f"Hq_std_q{q_name(v)}" for v in q_values]
    for statistic in ["delta_H", "delta_alpha", "Df", "Pc", "alpha0"]:
        names.extend([f"{statistic}_mean", f"{statistic}_std"])
    return names
