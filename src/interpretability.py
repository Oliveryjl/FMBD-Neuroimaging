from __future__ import annotations

"""Fold-output aggregation and covariate-adjusted clinical associations."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import rankdata, t as student_t


def benjamini_hochberg(p_values: Sequence[float]) -> np.ndarray:
    """Benjamini-Hochberg adjusted p-values with monotonicity correction."""
    p = np.asarray(p_values, dtype=np.float64)
    adjusted = np.full(p.shape, np.nan, dtype=np.float64)
    finite = np.flatnonzero(np.isfinite(p))
    if finite.size == 0:
        return adjusted
    order = finite[np.argsort(p[finite])]
    ranked = p[order] * finite.size / np.arange(1, finite.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.clip(ranked, 0.0, 1.0)
    return adjusted


def _covariate_design(frame: pd.DataFrame, covariates: Sequence[str]) -> np.ndarray:
    if not covariates:
        return np.ones((len(frame), 1), dtype=np.float64)
    pieces = []
    for column in covariates:
        series = frame[column]
        if pd.api.types.is_numeric_dtype(series):
            values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
            pieces.append(values[:, None])
        else:
            dummies = pd.get_dummies(series.astype("string"), prefix=column, drop_first=True)
            pieces.append(dummies.to_numpy(dtype=float))
    return np.column_stack([np.ones(len(frame)), *pieces])


def partial_spearman(
    x: Sequence[float],
    y: Sequence[float],
    covariates: np.ndarray,
) -> tuple[float, float, int]:
    """Partial Spearman correlation by rank residualization.

    Both variables are ranked, residualized against the supplied covariate
    design, and correlated.  The p-value uses the partial-correlation t test
    with degrees of freedom ``n - rank(C) - 1``.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    covariates = np.asarray(covariates, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y) & np.isfinite(covariates).all(axis=1)
    x = x[finite]
    y = y[finite]
    design = covariates[finite]
    n = len(x)
    if n < 4:
        return float("nan"), float("nan"), n
    x_rank = rankdata(x)
    y_rank = rankdata(y)
    x_residual = x_rank - design @ np.linalg.lstsq(design, x_rank, rcond=None)[0]
    y_residual = y_rank - design @ np.linalg.lstsq(design, y_rank, rcond=None)[0]
    denominator = np.linalg.norm(x_residual) * np.linalg.norm(y_residual)
    if denominator <= 1e-12:
        return float("nan"), float("nan"), n
    rho = float(np.dot(x_residual, y_residual) / denominator)
    rho = float(np.clip(rho, -1.0, 1.0))
    degrees = n - int(np.linalg.matrix_rank(design)) - 1
    if degrees <= 0 or abs(rho) >= 1.0:
        p_value = 0.0 if abs(rho) >= 1.0 else float("nan")
    else:
        statistic = rho * np.sqrt(degrees / max(1e-15, 1.0 - rho * rho))
        p_value = float(2.0 * student_t.sf(abs(statistic), degrees))
    return rho, p_value, n


def partial_spearman_table(
    frame: pd.DataFrame,
    markers: Sequence[str],
    outcomes: Sequence[str],
    covariates: Sequence[str],
) -> pd.DataFrame:
    required = [*markers, *outcomes, *covariates]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"Clinical table lacks columns: {missing}")
    design = _covariate_design(frame, covariates)
    rows = []
    for marker in markers:
        x = pd.to_numeric(frame[marker], errors="coerce").to_numpy(dtype=float)
        for outcome in outcomes:
            y = pd.to_numeric(frame[outcome], errors="coerce").to_numpy(dtype=float)
            rho, p_value, n = partial_spearman(x, y, design)
            rows.append(
                {
                    "marker": marker,
                    "outcome": outcome,
                    "partial_spearman_rho": rho,
                    "p_unadjusted": p_value,
                    "n_complete": n,
                    "covariates": ",".join(covariates),
                }
            )
    result = pd.DataFrame(rows)
    result["p_fdr_bh"] = benjamini_hochberg(result["p_unadjusted"].to_numpy())
    return result


def aggregate_feature_importance(
    attribution: pd.DataFrame,
    feature_mapping: pd.DataFrame,
) -> pd.DataFrame:
    """Aggregate normalized feature importance to ROI/network groups."""
    value_column = "mean_normalized_absolute_shap"
    for name, table, required in [
        ("attribution", attribution, ["feature", value_column]),
        ("feature mapping", feature_mapping, ["feature", "group"]),
    ]:
        missing = [column for column in required if column not in table.columns]
        if missing:
            raise ValueError(f"{name} table lacks columns: {missing}")
    if feature_mapping["feature"].duplicated().any():
        raise ValueError("Feature mapping must contain one group per feature")
    merged = attribution.merge(feature_mapping[["feature", "group"]], on="feature", how="left")
    merged["group"] = merged["group"].fillna("unmapped")
    result = (
        merged.groupby("group", as_index=False)[value_column]
        .sum()
        .sort_values(value_column, ascending=False)
        .reset_index(drop=True)
    )
    return result


def top_k_jaccard(first: Sequence[str], second: Sequence[str], k: int = 20) -> float:
    if k < 1:
        raise ValueError("k must be positive")
    a = set(list(first)[:k])
    b = set(list(second)[:k])
    union = a | b
    return float(len(a & b) / len(union)) if union else float("nan")

