from __future__ import annotations

"""Leakage-controlled evaluation used by the final FMBD manuscript.

This module is deliberately independent of the early convenience CV helpers.
Every supervised transform is fitted inside the inner or outer training set,
and every participant receives exactly one locked out-of-fold prediction.
"""

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np
from sklearn.feature_selection import SelectPercentile, VarianceThreshold, f_classif
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from .metrics import (
    classification_metrics,
    classwise_metrics,
    primary_auroc,
)


@dataclass(frozen=True)
class EncodedOutcome:
    values: np.ndarray
    classes: np.ndarray
    encoder: LabelEncoder


def encode_outcome(
    labels: Sequence[str],
    class_order: Sequence[str] | None = None,
) -> EncodedOutcome:
    encoder = LabelEncoder()
    string_labels = np.asarray(labels).astype(str)
    if class_order is None:
        values = encoder.fit_transform(string_labels)
    else:
        ordered = np.asarray(class_order).astype(str)
        if set(ordered) != set(np.unique(string_labels)):
            raise ValueError(
                f"class_order={ordered.tolist()} does not match labels="
                f"{np.unique(string_labels).tolist()}"
            )
        encoder.classes_ = ordered
        lookup = {label: index for index, label in enumerate(ordered)}
        values = np.asarray([lookup[label] for label in string_labels], dtype=int)
    return EncodedOutcome(values=values, classes=encoder.classes_, encoder=encoder)


def paper_pipeline(seed: int) -> tuple[Pipeline, dict[str, list[float]]]:
    """Return the exact fold-contained tabular pipeline reported in the paper."""
    pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("variance", VarianceThreshold()),
            ("scaler", StandardScaler()),
            ("select", SelectPercentile(score_func=f_classif)),
            (
                "classifier",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=5000,
                    random_state=seed,
                ),
            ),
        ]
    )
    grid = {
        "select__percentile": [1, 5, 20],
        "classifier__C": [0.1, 1.0, 10.0],
    }
    return pipeline, grid


def make_outer_splits(
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> list[tuple[np.ndarray, np.ndarray]]:
    y = np.asarray(y)
    counts = np.bincount(y)
    if len(counts) < 2 or int(counts.min()) < n_splits:
        raise ValueError(
            f"Each class needs at least {n_splits} participants; counts={counts.tolist()}"
        )
    splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    placeholder = np.zeros((len(y), 1), dtype=np.float64)
    return [(train, test) for train, test in splitter.split(placeholder, y)]


def make_held_site_splits(sites: Sequence[str]) -> list[tuple[np.ndarray, np.ndarray]]:
    sites = np.asarray(sites).astype(str)
    unique_sites = np.unique(sites)
    if len(unique_sites) < 2:
        raise ValueError("Held-site evaluation requires at least two acquisition sites")
    splits = []
    for site in unique_sites:
        test = np.flatnonzero(sites == site)
        train = np.flatnonzero(sites != site)
        splits.append((train, test))
    return splits


def validate_outer_splits(
    outer_splits: Sequence[tuple[np.ndarray, np.ndarray]],
    y: np.ndarray,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Validate the leakage and coverage contract of externally supplied folds.

    This is intentionally stricter than scikit-learn's estimator checks.  It
    catches malformed saved folds and held-site definitions before any model is
    fitted: train/test indices must be disjoint and in range, every participant
    must occur in exactly one test fold, and every training partition must
    contain every endpoint class so that probability columns remain aligned.
    """
    y = np.asarray(y, dtype=int)
    n_subjects = len(y)
    expected_classes = set(np.unique(y).tolist())
    normalized: list[tuple[np.ndarray, np.ndarray]] = []
    seen = np.zeros(n_subjects, dtype=int)

    if not outer_splits:
        raise ValueError("At least one outer split is required")

    for fold_index, (train_raw, test_raw) in enumerate(outer_splits, start=1):
        train = np.asarray(train_raw, dtype=int).reshape(-1)
        test = np.asarray(test_raw, dtype=int).reshape(-1)
        if train.size == 0 or test.size == 0:
            raise ValueError(f"Outer fold {fold_index} has an empty train or test set")
        if np.unique(train).size != train.size or np.unique(test).size != test.size:
            raise ValueError(f"Outer fold {fold_index} contains duplicate indices")
        if train.min() < 0 or test.min() < 0 or train.max() >= n_subjects or test.max() >= n_subjects:
            raise ValueError(f"Outer fold {fold_index} contains an out-of-range index")
        if np.intersect1d(train, test).size:
            raise ValueError(f"Outer fold {fold_index} leaks participants across train and test")
        train_classes = set(np.unique(y[train]).tolist())
        if train_classes != expected_classes:
            raise ValueError(
                f"Outer fold {fold_index} training partition lacks endpoint classes: "
                f"expected={sorted(expected_classes)}, observed={sorted(train_classes)}"
            )
        seen[test] += 1
        normalized.append((train, test))

    if not np.all(seen == 1):
        values, counts = np.unique(seen, return_counts=True)
        raise ValueError(
            "Outer splits must provide exactly one test assignment per participant; "
            f"assignment_counts={dict(zip(values.tolist(), counts.tolist()))}"
        )
    return normalized


def _scoring_name(n_classes: int) -> str:
    return "roc_auc" if n_classes == 2 else "roc_auc_ovr"


def fit_inner_selected_model(
    X: np.ndarray,
    y: np.ndarray,
    inner_splits: int,
    seed: int,
    n_jobs: int = -1,
) -> GridSearchCV:
    class_counts = np.bincount(y)
    if int(class_counts.min()) < inner_splits:
        raise ValueError(
            f"Inner CV needs at least {inner_splits} training examples per class; "
            f"counts={class_counts.tolist()}"
        )
    inner = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=seed,
    )
    pipeline, grid = paper_pipeline(seed)
    search = GridSearchCV(
        pipeline,
        param_grid=grid,
        scoring=_scoring_name(len(class_counts)),
        cv=inner,
        refit=True,
        n_jobs=n_jobs,
        error_score="raise",
        return_train_score=False,
    )
    search.fit(X, y)
    return search


def _metric_snapshot(y: np.ndarray, probability: np.ndarray) -> dict:
    prediction = np.argmax(probability, axis=1)
    labels = np.arange(probability.shape[1])
    metrics = classification_metrics(y, prediction, probability, labels=labels)
    try:
        auroc = primary_auroc(metrics)
    except KeyError:
        auroc = float("nan")
    return {
        "balanced_accuracy": float(metrics["balanced_accuracy"]),
        "f1": float(metrics["f1"] if len(labels) == 2 else metrics["macro_f1"]),
        "auroc": auroc,
    }


def stratified_bootstrap_indices(
    y: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> Iterable[np.ndarray]:
    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(y == value) for value in np.unique(y)]
    for _ in range(n_bootstrap):
        yield np.concatenate(
            [rng.choice(group, size=len(group), replace=True) for group in groups]
        )


def bootstrap_confidence_intervals(
    y: np.ndarray,
    probability: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, list[float]]:
    if n_bootstrap <= 0:
        return {}
    values = {"balanced_accuracy": [], "f1": [], "auroc": []}
    for indices in stratified_bootstrap_indices(y, n_bootstrap, seed):
        snapshot = _metric_snapshot(y[indices], probability[indices])
        for key in values:
            values[key].append(snapshot[key])
    return {
        key: [
            float(np.quantile(series, 0.025)),
            float(np.quantile(series, 0.975)),
        ]
        for key, series in values.items()
    }


def summarize_oof(
    y: np.ndarray,
    probability: np.ndarray,
    class_names: Sequence[str],
    n_bootstrap: int,
    seed: int,
) -> dict:
    prediction = np.argmax(probability, axis=1)
    encoded_labels = np.arange(probability.shape[1])
    metrics = classification_metrics(
        y,
        prediction,
        probability,
        labels=encoded_labels,
    )
    classwise = classwise_metrics(y, prediction, probability, encoded_labels)
    for row, name in zip(classwise, class_names):
        row["class_name"] = str(name)
    return {
        "metrics": metrics,
        "primary": _metric_snapshot(y, probability),
        "classwise": classwise,
        "confusion_matrix": metrics["confusion_matrix"],
        "confidence_intervals": bootstrap_confidence_intervals(
            y,
            probability,
            n_bootstrap=n_bootstrap,
            seed=seed,
        ),
    }


def _linear_class_contributions(
    fitted_pipeline: Pipeline,
    X: np.ndarray,
    n_original_features: int,
) -> np.ndarray:
    """Signed class-conditional linear-SHAP values in original feature space.

    For a standardized linear logistic model, SHAP relative to the training
    mean is coefficient times standardized feature value.  Binary logistic
    regression stores only the positive-class coefficient, so the negative
    class receives its sign-reversed contribution.  Columns removed by the
    variance or ANOVA selectors are restored as zeros.
    """
    imputed = fitted_pipeline.named_steps["imputer"].transform(X)
    variance = fitted_pipeline.named_steps["variance"]
    varied = variance.transform(imputed)
    scaled = fitted_pipeline.named_steps["scaler"].transform(varied)
    selector = fitted_pipeline.named_steps["select"]
    selected = selector.transform(scaled)
    classifier = fitted_pipeline.named_steps["classifier"]
    coefficients = np.asarray(classifier.coef_, dtype=np.float64)
    if coefficients.shape[0] == 1:
        positive = selected * coefficients[0]
        contribution = np.stack([-positive, positive], axis=1)
    else:
        contribution = selected[:, None, :] * coefficients[None, :, :]

    varied_indices = variance.get_support(indices=True)
    selected_indices = varied_indices[selector.get_support(indices=True)]
    output = np.zeros(
        (len(X), contribution.shape[1], n_original_features),
        dtype=np.float64,
    )
    output[:, :, selected_indices] = contribution
    return output


def _linear_contributions(
    fitted_pipeline: Pipeline,
    X: np.ndarray,
    n_original_features: int,
) -> np.ndarray:
    """Mean absolute linear-SHAP values mapped to original feature columns."""
    signed = _linear_class_contributions(fitted_pipeline, X, n_original_features)
    return np.mean(np.abs(signed), axis=1)


def nested_oof_predict(
    X: np.ndarray,
    labels: Sequence[str],
    outer_splits: Sequence[tuple[np.ndarray, np.ndarray]] | None = None,
    outer_folds: int = 5,
    inner_folds: int = 3,
    seed: int = 42,
    n_bootstrap: int = 10_000,
    n_jobs: int = -1,
    collect_attributions: bool = False,
    class_order: Sequence[str] | None = None,
) -> dict:
    X = np.asarray(X, dtype=np.float64)
    outcome = encode_outcome(labels, class_order=class_order)
    y = outcome.values
    if outer_splits is None:
        outer_splits = make_outer_splits(y, n_splits=outer_folds, seed=seed)
    else:
        outer_splits = list(outer_splits)
    outer_splits = validate_outer_splits(outer_splits, y)

    probability = np.full((len(y), len(outcome.classes)), np.nan, dtype=np.float64)
    attribution = (
        np.zeros((len(y), X.shape[1]), dtype=np.float64)
        if collect_attributions
        else None
    )
    signed_attribution = (
        np.zeros((len(y), len(outcome.classes), X.shape[1]), dtype=np.float64)
        if collect_attributions
        else None
    )
    folds = []
    seen = np.zeros(len(y), dtype=int)
    for fold_index, (train, test) in enumerate(outer_splits, start=1):
        search = fit_inner_selected_model(
            X[train],
            y[train],
            inner_splits=inner_folds,
            seed=seed + fold_index,
            n_jobs=n_jobs,
        )
        fold_probability = search.predict_proba(X[test])
        probability[test] = fold_probability
        seen[test] += 1
        if attribution is not None:
            signed_fold = _linear_class_contributions(
                search.best_estimator_,
                X[test],
                X.shape[1],
            )
            signed_attribution[test] = signed_fold
            attribution[test] = np.mean(np.abs(signed_fold), axis=1)
        fold_summary = summarize_oof(
            y[test],
            fold_probability,
            outcome.classes,
            n_bootstrap=0,
            seed=seed + 100 + fold_index,
        )
        folds.append(
            {
                "fold": fold_index,
                "n_train": int(len(train)),
                "n_test": int(len(test)),
                "train_indices": np.asarray(train, dtype=int).tolist(),
                "test_indices": np.asarray(test, dtype=int).tolist(),
                "best_inner_score": float(search.best_score_),
                "best_params": search.best_params_,
                "selected_features": int(
                    search.best_estimator_.named_steps["select"].get_support().sum()
                ),
                "metrics": fold_summary["primary"],
            }
        )

    if not np.all(seen == 1):
        raise RuntimeError(
            "Nested evaluation must produce exactly one OOF prediction per participant; "
            f"counts={np.unique(seen, return_counts=True)}"
        )
    if not np.isfinite(probability).all():
        raise RuntimeError("Nested evaluation produced non-finite OOF probabilities")

    pooled = summarize_oof(
        y,
        probability,
        outcome.classes,
        n_bootstrap=n_bootstrap,
        seed=seed + 1000,
    )
    result = {
        "classes": outcome.classes.astype(str).tolist(),
        "n_subjects": int(len(y)),
        "n_features": int(X.shape[1]),
        "outer_folds": int(len(outer_splits)),
        "inner_folds": int(inner_folds),
        "folds": folds,
        "pooled_oof": pooled,
        "oof_probability": probability,
        "oof_prediction": np.argmax(probability, axis=1),
        "encoded_outcome": y,
    }
    if attribution is not None:
        result["oof_attribution"] = attribution
        result["oof_signed_class_attribution"] = signed_attribution
    return result


def paired_auroc_bootstrap(
    y: np.ndarray,
    probability_a: np.ndarray,
    probability_b: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> dict[str, float | list[float]]:
    observed = _metric_snapshot(y, probability_a)["auroc"] - _metric_snapshot(
        y, probability_b
    )["auroc"]
    differences = []
    for indices in stratified_bootstrap_indices(y, n_bootstrap, seed):
        differences.append(
            _metric_snapshot(y[indices], probability_a[indices])["auroc"]
            - _metric_snapshot(y[indices], probability_b[indices])["auroc"]
        )
    values = np.asarray(differences, dtype=np.float64)
    lower, upper = np.quantile(values, [0.025, 0.975])
    # Two-sided bootstrap sign test with a +1 finite-sample correction.
    left = (np.sum(values <= 0.0) + 1.0) / (len(values) + 1.0)
    right = (np.sum(values >= 0.0) + 1.0) / (len(values) + 1.0)
    p_value = min(1.0, 2.0 * min(left, right))
    return {
        "delta_auroc": float(observed),
        "ci": [float(lower), float(upper)],
        "p_unadjusted": float(p_value),
    }


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    values = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(values)
    adjusted = np.empty_like(values)
    running = 0.0
    total = len(values)
    for rank, index in enumerate(order):
        candidate = (total - rank) * values[index]
        running = max(running, candidate)
        adjusted[index] = min(1.0, running)
    return adjusted.tolist()
