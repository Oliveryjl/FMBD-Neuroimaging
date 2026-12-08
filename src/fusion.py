from __future__ import annotations

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.base import clone

from .models import make_classifier
from .metrics import classification_metrics, entropy_from_prob
from .paper_evaluation import (
    _linear_class_contributions,
    encode_outcome,
    fit_inner_selected_model,
    make_outer_splits,
    summarize_oof,
    validate_outer_splits,
)


def concat_features(*arrays: np.ndarray) -> np.ndarray:
    return np.concatenate([np.asarray(a, dtype=np.float64) for a in arrays], axis=1)


def trust_weighted_late_fusion_cv(
    X_fmri: np.ndarray,
    X_t1: np.ndarray,
    y_raw,
    fmri_qc_score: np.ndarray | None = None,
    t1_qc_score: np.ndarray | None = None,
    model_name: str = "mlp",
    n_splits: int = 5,
    seed: int = 42,
    eps: float = 1e-8,
) -> dict:
    """
    Train separate fMRI and T1 models and combine probabilities by subject-level trust.

    trust_m = qc_m * exp(-entropy(p_m)).
    If QC is missing, qc_m defaults to 1.
    """
    enc = LabelEncoder()
    y = enc.fit_transform(np.asarray(y_raw).astype(str))
    n = len(y)

    if fmri_qc_score is None:
        fmri_qc_score = np.ones(n, dtype=float)
    if t1_qc_score is None:
        t1_qc_score = np.ones(n, dtype=float)

    fmri_qc_score = np.asarray(fmri_qc_score, dtype=float)
    t1_qc_score = np.asarray(t1_qc_score, dtype=float)

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = []

    for fold, (tr, te) in enumerate(cv.split(X_fmri, y), start=1):
        f_model = make_classifier(model_name, seed=seed + fold)
        t_model = make_classifier(model_name, seed=seed + 100 + fold)

        f_model.fit(X_fmri[tr], y[tr])
        t_model.fit(X_t1[tr], y[tr])

        pf = f_model.predict_proba(X_fmri[te])
        pt = t_model.predict_proba(X_t1[te])

        # Normalize entropy by log(C) for comparability.
        C = pf.shape[1]
        ef = entropy_from_prob(pf) / (np.log(C) + eps)
        et = entropy_from_prob(pt) / (np.log(C) + eps)

        tf = fmri_qc_score[te] * np.exp(-ef)
        tt = t1_qc_score[te] * np.exp(-et)
        denom = tf + tt + eps
        wf = tf / denom
        wt = tt / denom

        p = wf[:, None] * pf + wt[:, None] * pt
        pred = np.argmax(p, axis=1)

        m = classification_metrics(y[te], pred, p)
        m["fold"] = fold
        m["mean_fmri_weight"] = float(wf.mean())
        m["mean_t1_weight"] = float(wt.mean())
        folds.append(m)

    metric_keys = sorted(k for k in set().union(*(f.keys() for f in folds)) if k not in {"fold", "confusion_matrix"})
    return {
        "classes": enc.classes_.tolist(),
        "model": model_name,
        "folds": folds,
        "mean": {k: float(np.mean([f[k] for f in folds if k in f])) for k in metric_keys},
        "std": {k: float(np.std([f[k] for f in folds if k in f])) for k in metric_keys},
    }


def training_quantile_quality(
    train_qc: np.ndarray | None,
    test_qc: np.ndarray | None,
    minimum_quality: float = 0.05,
) -> np.ndarray:
    """Map high-is-poor QC metrics to quality using training quantiles only.

    Missing terms are omitted participant by participant.  If an entire
    modality has no available QC term, quality is one as specified in Eq. (6)
    of the manuscript.
    """
    if test_qc is None:
        if train_qc is None:
            raise ValueError("At least test_qc shape information is required")
        return np.ones(len(train_qc), dtype=np.float64)
    test = np.asarray(test_qc, dtype=np.float64)
    if test.ndim == 1:
        test = test[:, None]
    if train_qc is None:
        return np.ones(len(test), dtype=np.float64)
    train = np.asarray(train_qc, dtype=np.float64)
    if train.ndim == 1:
        train = train[:, None]
    if train.shape[1] != test.shape[1]:
        raise ValueError(
            f"QC column mismatch: train={train.shape}, test={test.shape}"
        )

    normalized = np.full(test.shape, np.nan, dtype=np.float64)
    for column in range(train.shape[1]):
        finite_train = train[np.isfinite(train[:, column]), column]
        if finite_train.size == 0:
            continue
        q05, q95 = np.quantile(finite_train, [0.05, 0.95])
        finite_test = np.isfinite(test[:, column])
        if q95 - q05 <= 1e-12:
            normalized[finite_test, column] = 0.0
        else:
            normalized[finite_test, column] = np.clip(
                (test[finite_test, column] - q05) / (q95 - q05),
                0.0,
                1.0,
            )

    quality = np.ones(len(test), dtype=np.float64)
    for row in range(len(test)):
        available = np.isfinite(normalized[row])
        if np.any(available):
            quality[row] = np.clip(
                1.0 - float(np.mean(normalized[row, available])),
                minimum_quality,
                1.0,
            )
    return quality


def nested_quality_entropy_fusion(
    X_fmri: np.ndarray,
    X_t1: np.ndarray,
    labels,
    fmri_qc: np.ndarray | None = None,
    t1_qc: np.ndarray | None = None,
    outer_splits=None,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
    n_bootstrap: int = 10_000,
    n_jobs: int = -1,
    uniform: bool = False,
    collect_attributions: bool = False,
    class_order=None,
) -> dict:
    """Nested decision fusion matching the final FMBD paper.

    Separate functional and structural models are selected in the inner folds.
    Their locked outer-test probabilities are combined with training-quantile
    QC and normalized predictive entropy.  ``uniform=True`` implements the
    prespecified equal-weight ablation.
    """
    X_fmri = np.asarray(X_fmri, dtype=np.float64)
    X_t1 = np.asarray(X_t1, dtype=np.float64)
    if len(X_fmri) != len(X_t1):
        raise ValueError("Functional and structural matrices must be paired")

    outcome = encode_outcome(labels, class_order=class_order)
    y = outcome.values
    if outer_splits is None:
        outer_splits = make_outer_splits(y, n_splits=outer_folds, seed=seed)
    else:
        outer_splits = list(outer_splits)
    outer_splits = validate_outer_splits(outer_splits, y)

    if fmri_qc is not None:
        fmri_qc = np.asarray(fmri_qc, dtype=np.float64)
    if t1_qc is not None:
        t1_qc = np.asarray(t1_qc, dtype=np.float64)

    probability = np.full((len(y), len(outcome.classes)), np.nan, dtype=np.float64)
    fmri_weight = np.full(len(y), np.nan, dtype=np.float64)
    signed_fmri = (
        np.zeros((len(y), len(outcome.classes), X_fmri.shape[1]), dtype=np.float64)
        if collect_attributions
        else None
    )
    signed_t1 = (
        np.zeros((len(y), len(outcome.classes), X_t1.shape[1]), dtype=np.float64)
        if collect_attributions
        else None
    )
    seen = np.zeros(len(y), dtype=int)
    folds = []
    for fold_index, (train, test) in enumerate(outer_splits, start=1):
        functional = fit_inner_selected_model(
            X_fmri[train],
            y[train],
            inner_splits=inner_folds,
            seed=seed + fold_index,
            n_jobs=n_jobs,
        )
        structural = fit_inner_selected_model(
            X_t1[train],
            y[train],
            inner_splits=inner_folds,
            seed=seed + 100 + fold_index,
            n_jobs=n_jobs,
        )
        pf = functional.predict_proba(X_fmri[test])
        ps = structural.predict_proba(X_t1[test])

        if uniform:
            wf = np.full(len(test), 0.5, dtype=np.float64)
        else:
            qf = training_quantile_quality(
                None if fmri_qc is None else fmri_qc[train],
                None if fmri_qc is None else fmri_qc[test],
            ) if fmri_qc is not None else np.ones(len(test), dtype=np.float64)
            qs = training_quantile_quality(
                None if t1_qc is None else t1_qc[train],
                None if t1_qc is None else t1_qc[test],
            ) if t1_qc is not None else np.ones(len(test), dtype=np.float64)
            class_count = pf.shape[1]
            ef = entropy_from_prob(pf) / (np.log(class_count) + 1e-12)
            es = entropy_from_prob(ps) / (np.log(class_count) + 1e-12)
            trust_f = qf * np.exp(-ef)
            trust_s = qs * np.exp(-es)
            wf = trust_f / (trust_f + trust_s + 1e-12)

        fused = wf[:, None] * pf + (1.0 - wf)[:, None] * ps
        probability[test] = fused
        fmri_weight[test] = wf
        if signed_fmri is not None and signed_t1 is not None:
            functional_signed = _linear_class_contributions(
                functional.best_estimator_, X_fmri[test], X_fmri.shape[1]
            )
            structural_signed = _linear_class_contributions(
                structural.best_estimator_, X_t1[test], X_t1.shape[1]
            )
            signed_fmri[test] = functional_signed * wf[:, None, None]
            signed_t1[test] = structural_signed * (1.0 - wf)[:, None, None]
        seen[test] += 1
        fold_summary = summarize_oof(
            y[test],
            fused,
            outcome.classes,
            n_bootstrap=0,
            seed=seed + 200 + fold_index,
        )
        folds.append(
            {
                "fold": fold_index,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "functional_best_inner_score": float(functional.best_score_),
                "structural_best_inner_score": float(structural.best_score_),
                "functional_best_params": functional.best_params_,
                "structural_best_params": structural.best_params_,
                "mean_functional_weight": float(np.mean(wf)),
                "metrics": fold_summary["primary"],
                "test_indices": np.asarray(test, dtype=int).tolist(),
            }
        )

    if not np.all(seen == 1) or not np.isfinite(probability).all():
        raise RuntimeError("Decision fusion did not yield one finite OOF prediction per participant")
    pooled = summarize_oof(
        y,
        probability,
        outcome.classes,
        n_bootstrap=n_bootstrap,
        seed=seed + 2000,
    )
    result = {
        "classes": outcome.classes.astype(str).tolist(),
        "n_subjects": int(len(y)),
        "n_features_fmri": int(X_fmri.shape[1]),
        "n_features_t1": int(X_t1.shape[1]),
        "outer_folds": int(len(outer_splits)),
        "inner_folds": int(inner_folds),
        "fusion": "uniform" if uniform else "quality_entropy",
        "folds": folds,
        "pooled_oof": pooled,
        "oof_probability": probability,
        "oof_prediction": np.argmax(probability, axis=1),
        "encoded_outcome": y,
        "functional_weight": fmri_weight,
    }
    if signed_fmri is not None and signed_t1 is not None:
        result["oof_signed_class_attribution_fmri"] = signed_fmri
        result["oof_signed_class_attribution_t1"] = signed_t1
        result["oof_attribution_fmri"] = np.mean(np.abs(signed_fmri), axis=1)
        result["oof_attribution_t1"] = np.mean(np.abs(signed_t1), axis=1)
    return result
