from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import cho_factor, cho_solve, qr


@dataclass
class FractionalModelResult:
    A: np.ndarray
    A_without_u: np.ndarray
    alpha: np.ndarray
    B: np.ndarray
    u: np.ndarray
    rel_error_without_u: float
    rel_error_with_u: float


def minmax_scale(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    lo = np.min(X, axis=0, keepdims=True)
    hi = np.max(X, axis=0, keepdims=True)
    return (X - lo) / (hi - lo + eps)


def zscore(X: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    return (X - np.mean(X, axis=0, keepdims=True)) / (np.std(X, axis=0, keepdims=True) + eps)


def preprocess_timeseries(X: ArrayLike, scaling: str = "minmax") -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    X = X[np.isfinite(X).all(axis=1)]
    if scaling == "minmax":
        return minmax_scale(X)
    if scaling == "zscore":
        return zscore(X)
    if scaling == "none":
        return X.copy()
    raise ValueError("scaling must be one of {'minmax', 'zscore', 'none'}")


def haar_wavelet_fractional_order(x: ArrayLike) -> float:
    """
    Haar wavelet variance-slope estimator, following the logic of the COPD MATLAB
    WT_estimator_v3.m code. It gives one fractional-order proxy per signal.
    """
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    x = x - np.mean(x)
    n = len(x)
    max_level = int(np.floor(np.log2(n)))
    if max_level < 3:
        return 0.0

    n2 = 2 ** max_level
    a = x[:n2].copy()
    levels, log_vars = [], []

    for level in range(1, max_level):
        even, odd = a[0::2], a[1::2]
        detail = (even - odd) / np.sqrt(2.0)
        v = np.var(detail)
        if np.isfinite(v) and v > 1e-12:
            levels.append(level)
            log_vars.append(np.log2(v))
        a = (even + odd) / np.sqrt(2.0)
        if len(a) < 4:
            break

    if len(levels) < 2:
        return 0.0

    slope = np.polyfit(np.asarray(levels, dtype=float), np.asarray(log_vars, dtype=float), 1)[0]
    return float(slope / 2.0)


def fractional_coefficients(alpha: float, memory: int) -> np.ndarray:
    c = np.empty(memory + 1, dtype=np.float64)
    c[0] = 1.0
    for j in range(1, memory + 1):
        c[j] = c[j - 1] * (j - 1 - alpha) / j
    return c


def fractional_expansion(x: ArrayLike, alpha: float, memory: int = 20) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).reshape(-1)
    c = fractional_coefficients(alpha, memory)
    return np.convolve(x, c, mode="full")[: len(x)]


def estimate_alpha(X: np.ndarray) -> np.ndarray:
    return np.asarray([haar_wavelet_fractional_order(X[:, r]) for r in range(X.shape[1])], dtype=np.float64)


def build_fractional_response(X: np.ndarray, alpha: np.ndarray, memory: int) -> np.ndarray:
    T, R = X.shape
    Y = np.zeros((T, R), dtype=np.float64)
    for r in range(R):
        Y[:, r] = fractional_expansion(X[:, r], alpha[r], memory=memory)
    return Y


def fit_A(Y: np.ndarray, X: np.ndarray, ridge: float = 1e-6) -> tuple[np.ndarray, np.ndarray]:
    """
    Fit Y(t) ~= A X(t-1). Returns A with shape R x R and prediction.
    """
    X_lag = X[:-1]
    Y_t = Y[1:]
    R = X.shape[1]
    lhs = X_lag.T @ X_lag + ridge * np.eye(R)
    rhs = X_lag.T @ Y_t
    coef = np.linalg.solve(lhs, rhs)  # R x R, columns are targets
    A = coef.T
    pred = X_lag @ coef
    return A, pred


def select_B_from_A(A: np.ndarray, num_inputs: int | None = None, threshold: float = 0.01) -> np.ndarray:
    R = A.shape[0]
    if num_inputs is None:
        num_inputs = max(1, R // 2)
    num_inputs = min(num_inputs, max(1, R - 1))

    B0 = np.zeros_like(A)
    B0[np.abs(A) > threshold] = A[np.abs(A) > threshold]
    try:
        _, _, piv = qr(B0, pivoting=True, mode="economic")
        cols = [int(i) for i in piv if np.linalg.norm(B0[:, i]) > 1e-8]
    except Exception:
        cols = []

    # Retain every valid QR-ranked column.  If the thresholded initial
    # operator is rank deficient, complete the dictionary with coordinate
    # vectors as specified in the paper instead of discarding the valid
    # columns and replacing the whole dictionary.
    selected = [B0[:, col].copy() for col in cols[:num_inputs]]
    if len(selected) < num_inputs:
        for coordinate in range(R):
            basis = np.zeros(R, dtype=np.float64)
            basis[coordinate] = 1.0
            if selected:
                span = np.column_stack(selected)
                residual = basis - span @ np.linalg.lstsq(span, basis, rcond=None)[0]
                if np.linalg.norm(residual) <= 1e-8:
                    continue
            selected.append(basis)
            if len(selected) == num_inputs:
                break

    if len(selected) != num_inputs:
        raise RuntimeError(
            f"Could not construct {num_inputs} independent input directions"
        )
    return np.column_stack(selected)


def soft_threshold(x: np.ndarray, kappa: float) -> np.ndarray:
    return np.sign(x) * np.maximum(np.abs(x) - kappa, 0.0)


def lasso_admm(B: np.ndarray, y: np.ndarray, lam: float = 0.5, rho: float = 2.0, max_iter: int = 80) -> np.ndarray:
    m, n = B.shape
    BtB = B.T @ B
    Bty = B.T @ y
    P = BtB + rho * np.eye(n)
    x = np.zeros(n)
    z = np.zeros(n)
    u = np.zeros(n)

    for _ in range(max_iter):
        x = np.linalg.solve(P, Bty + rho * (z - u))
        z_old = z.copy()
        z = soft_threshold(x + u, lam / rho)
        u = u + x - z
        if np.linalg.norm(x - z) < 1e-4 and np.linalg.norm(rho * (z - z_old)) < 1e-3:
            break
    return z


def lasso_admm_batch(
    B: np.ndarray,
    Y: np.ndarray,
    lam: float = 0.5,
    rho: float = 2.0,
    max_iter: int = 80,
) -> np.ndarray:
    """Solve the independent sparse-input problems for all time points.

    This is algebraically equivalent to calling :func:`lasso_admm` for every
    row of ``Y``.  A shared Cholesky factorization and batched right-hand sides
    remove thousands of repeated small linear-system factorizations.
    """
    Y = np.asarray(Y, dtype=np.float64)
    if Y.ndim != 2 or Y.shape[1] != B.shape[0]:
        raise ValueError(
            f"Expected Y with shape (time, {B.shape[0]}), got {Y.shape}"
        )

    n_time = Y.shape[0]
    n_inputs = B.shape[1]
    BtY = B.T @ Y.T
    factor = cho_factor(B.T @ B + rho * np.eye(n_inputs), lower=True)

    x = np.zeros((n_inputs, n_time), dtype=np.float64)
    z = np.zeros_like(x)
    dual = np.zeros_like(x)
    active = np.ones(n_time, dtype=bool)

    for _ in range(max_iter):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break

        x_new = cho_solve(
            factor,
            BtY[:, idx] + rho * (z[:, idx] - dual[:, idx]),
        )
        z_old = z[:, idx].copy()
        z_new = soft_threshold(x_new + dual[:, idx], lam / rho)
        dual_new = dual[:, idx] + x_new - z_new

        x[:, idx] = x_new
        z[:, idx] = z_new
        dual[:, idx] = dual_new

        primal = np.linalg.norm(x_new - z_new, axis=0)
        dual_residual = np.linalg.norm(rho * (z_new - z_old), axis=0)
        active[idx[(primal < 1e-4) & (dual_residual < 1e-3)]] = False

    return z.T


def fit_fractional_model(
    X_raw: ArrayLike,
    memory: int = 20,
    scaling: str = "minmax",
    n_iter: int = 8,
    lasso_lambda: float = 0.5,
    B_threshold: float = 0.01,
    ridge: float = 1e-6,
) -> FractionalModelResult:
    """
    COPD-style fractional-order dynamic model for one T x R rs-fMRI matrix.
    """
    X = preprocess_timeseries(X_raw, scaling=scaling)
    T, R = X.shape
    if T <= memory + 8:
        raise ValueError(f"Time series too short for memory={memory}: T={T}")

    alpha = estimate_alpha(X)
    Y = build_fractional_response(X, alpha=alpha, memory=memory)

    A0, pred0 = fit_A(Y, X, ridge=ridge)
    B = select_B_from_A(A0, threshold=B_threshold)
    u = np.zeros((T - 1, B.shape[1]), dtype=np.float64)
    A = A0.copy()

    for _ in range(n_iter):
        X_lag = X[:-1]
        residual = Y[1:] - X_lag @ A.T
        u = lasso_admm_batch(B, residual, lam=lasso_lambda)

        Y_minus_Bu = Y[1:] - u @ B.T
        lhs = X_lag.T @ X_lag + ridge * np.eye(R)
        rhs = X_lag.T @ Y_minus_Bu
        coef = np.linalg.solve(lhs, rhs)
        A = coef.T

    pred_no_u = X[:-1] @ A0.T
    pred_with_u = X[:-1] @ A.T + u @ B.T
    denom = np.linalg.norm(Y[1:]) + 1e-8
    rel0 = float(np.linalg.norm(Y[1:] - pred_no_u) / denom)
    rel1 = float(np.linalg.norm(Y[1:] - pred_with_u) / denom)

    return FractionalModelResult(
        A=A,
        A_without_u=A0,
        alpha=alpha,
        B=B,
        u=u.T,
        rel_error_without_u=rel0,
        rel_error_with_u=rel1,
    )
