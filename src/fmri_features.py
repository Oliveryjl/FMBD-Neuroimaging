from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

from .fractional_dynamics import fit_fractional_model
from .multifractal import mfdfa_subject_features, mfdfa_feature_names
from .baselines import (
    static_fc_features,
    dynamic_fc_features,
    hurst_features,
    alff_falff_features,
    roi_signal_summary_features,
)


def fractional_multifractal_components(
    X: np.ndarray,
    memory: int = 20,
    scaling: str = "minmax",
    mfdfa_order: int = 1,
) -> tuple[dict[str, np.ndarray], dict]:
    frac = fit_fractional_model(X, memory=memory, scaling=scaling)
    mf_vec, mf_meta = mfdfa_subject_features(X, order=mfdfa_order)
    components = {
        "A": frac.A.reshape(-1),
        "A_without_u": frac.A_without_u.reshape(-1),
        "alpha": frac.alpha.reshape(-1),
        "multifractal": mf_vec,
        "errors": np.asarray(
            [frac.rel_error_without_u, frac.rel_error_with_u],
            dtype=np.float64,
        ),
    }

    meta = {
        "n_timepoints": int(X.shape[0]),
        "n_rois": int(X.shape[1]),
        "A_shape": list(frac.A.shape),
        "alpha_mean": float(np.mean(frac.alpha)),
        "alpha_std": float(np.std(frac.alpha)),
        "rel_error_without_u": frac.rel_error_without_u,
        "rel_error_with_u": frac.rel_error_with_u,
        "mfdfa": mf_meta,
        "component_sizes": {key: int(value.size) for key, value in components.items()},
    }
    return components, meta


def fractional_multifractal_features(
    X: np.ndarray,
    memory: int = 20,
    scaling: str = "minmax",
    mfdfa_order: int = 1,
) -> tuple[np.ndarray, dict]:
    components, meta = fractional_multifractal_components(
        X,
        memory=memory,
        scaling=scaling,
        mfdfa_order=mfdfa_order,
    )
    z = np.concatenate(
        [
            components["A"],
            components["alpha"],
            components["multifractal"],
            components["errors"],
        ]
    )
    return z, meta


def fmbd_feature_names(n_rois: int, q: np.ndarray | None = None) -> list[str]:
    names = [
        f"A_target_{target + 1:03d}_source_{source + 1:03d}"
        for target in range(n_rois)
        for source in range(n_rois)
    ]
    names += [f"alpha_roi_{roi + 1:03d}" for roi in range(n_rois)]
    names += mfdfa_feature_names(q)
    names += ["relative_error_without_u", "relative_error_with_u"]
    return names


def baseline_feature_names(feature_set: str, n_rois: int) -> list[str]:
    feature_set = feature_set.lower()
    if feature_set == "static_fc":
        return [
            f"fc_roi_{i + 1:03d}_roi_{j + 1:03d}"
            for i in range(n_rois)
            for j in range(i + 1, n_rois)
        ]
    if feature_set == "dynamic_fc":
        base = baseline_feature_names("static_fc", n_rois)
        return [f"dynamic_mean_{name}" for name in base] + [
            f"dynamic_std_{name}" for name in base
        ]
    if feature_set == "hurst":
        return [f"hurst_roi_{roi + 1:03d}" for roi in range(n_rois)]
    if feature_set == "alff_falff":
        return [f"alff_roi_{roi + 1:03d}" for roi in range(n_rois)] + [
            f"falff_roi_{roi + 1:03d}" for roi in range(n_rois)
        ]
    if feature_set == "roi_summary":
        return [
            f"{statistic}_roi_{roi + 1:03d}"
            for statistic in ["mean", "std", "skew", "kurtosis"]
            for roi in range(n_rois)
        ]
    raise ValueError(f"No feature-name schema for {feature_set!r}")


def extract_fmri_feature_set(
    X: np.ndarray,
    feature_set: str,
    memory: int = 20,
    scaling: str = "minmax",
    tr: float = 3.0,
    window: int = 30,
    step: int = 5,
) -> tuple[np.ndarray, dict]:
    feature_set = feature_set.lower()

    if feature_set == "fractional_multifractal":
        return fractional_multifractal_features(X, memory=memory, scaling=scaling)

    if feature_set == "static_fc":
        return static_fc_features(X), {"feature_set": feature_set}

    if feature_set == "dynamic_fc":
        return dynamic_fc_features(X, window=window, step=step), {"feature_set": feature_set, "window": window, "step": step}

    if feature_set == "hurst":
        return hurst_features(X), {"feature_set": feature_set}

    if feature_set == "alff_falff":
        return alff_falff_features(X, tr=tr), {"feature_set": feature_set, "tr": tr}

    if feature_set == "roi_summary":
        return roi_signal_summary_features(X), {"feature_set": feature_set}

    raise ValueError(
        "feature_set must be one of "
        "{'fractional_multifractal', 'static_fc', 'dynamic_fc', 'hurst', 'alff_falff', 'roi_summary'}"
    )


def extract_cohort_fmri_features(
    timeseries: list[np.ndarray],
    subject_ids: list[str],
    out_dir: str | Path,
    feature_set: str,
    memory: int = 20,
    scaling: str = "minmax",
    tr: float | list[float] | np.ndarray = 3.0,
    window: int = 30,
    step: int = 5,
) -> tuple[np.ndarray, pd.DataFrame]:
    if len(timeseries) != len(subject_ids):
        raise ValueError(
            "timeseries and subject_ids must have the same length: "
            f"got {len(timeseries)} and {len(subject_ids)}"
        )

    if np.isscalar(tr):
        tr_values = np.full(len(timeseries), float(tr), dtype=float)
    else:
        tr_values = np.asarray(tr, dtype=float)
        if tr_values.shape != (len(timeseries),):
            raise ValueError(
                "Subject-specific TR values must match the cohort length: "
                f"got {tr_values.shape} for {len(timeseries)} subjects"
            )
    if not np.isfinite(tr_values).all() or np.any(tr_values <= 0):
        raise ValueError(f"TR values must be finite and positive: {tr_values}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    X_rows, qc_rows, failures = [], [], []
    for input_index, (sid, X, subject_tr) in enumerate(
        zip(subject_ids, timeseries, tr_values)
    ):
        try:
            vec, meta = extract_fmri_feature_set(
                X,
                feature_set=feature_set,
                memory=memory,
                scaling=scaling,
                tr=float(subject_tr),
                window=window,
                step=step,
            )
            X_rows.append(vec)
            qc = {
                "input_index": int(input_index),
                "subject_id": str(sid),
                "n_timepoints": int(X.shape[0]),
                "n_rois": int(X.shape[1]),
            }
            for k, v in meta.items():
                if isinstance(v, (int, float, str)):
                    qc[k] = v
            if "mfdfa" in meta:
                for k, v in meta["mfdfa"].items():
                    if isinstance(v, (int, float)):
                        qc[f"mfdfa_{k}"] = v
            qc_rows.append(qc)
            (out_dir / f"{sid}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception as e:
            failures.append({
                "input_index": int(input_index),
                "subject_id": str(sid),
                "error": str(e),
            })

    if failures:
        pd.DataFrame(failures).to_csv(out_dir / "failures.csv", index=False)

    if not X_rows:
        raise RuntimeError(f"Feature extraction failed for all subjects for feature_set={feature_set}.")

    return np.vstack(X_rows), pd.DataFrame(qc_rows)
