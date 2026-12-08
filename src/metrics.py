from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix


def classification_metrics(y_true, y_pred, y_prob=None, labels=None) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if labels is None:
        labels = np.unique(np.concatenate([y_true, y_pred]))
    labels = np.asarray(labels)
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
    if len(labels) == 2:
        out["f1"] = float(f1_score(y_true, y_pred, pos_label=labels[-1]))
    if y_prob is not None:
        y_prob = np.asarray(y_prob, dtype=np.float64)
        try:
            if y_prob.ndim == 2 and y_prob.shape[1] == 2:
                out["auc"] = float(roc_auc_score(y_true, y_prob[:, 1]))
            elif y_prob.ndim == 2 and y_prob.shape[1] > 2:
                value = float(
                    roc_auc_score(
                        y_true,
                        y_prob,
                        labels=labels,
                        multi_class="ovr",
                        average="macro",
                    )
                )
                out["macro_auroc"] = value
                # Backward-compatible alias used by the early scripts.
                out["auc_ovr"] = value
        except Exception:
            pass
    return out


def classwise_metrics(y_true, y_pred, y_prob, labels) -> list[dict]:
    """Recall, F1, and one-vs-rest AUROC for every locked class."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob, dtype=np.float64)
    labels = np.asarray(labels)
    recalls = []
    f1_values = []
    for label in labels:
        truth = y_true == label
        predicted = y_pred == label
        tp = int(np.sum(truth & predicted))
        recalls.append(tp / max(1, int(np.sum(truth))))
        f1_values.append(float(f1_score(truth, predicted, zero_division=0)))

    rows = []
    for column, label in enumerate(labels):
        try:
            auroc = float(roc_auc_score((y_true == label).astype(int), y_prob[:, column]))
        except ValueError:
            auroc = float("nan")
        rows.append(
            {
                "class_index": int(label),
                "recall": float(recalls[column]),
                "f1": float(f1_values[column]),
                "auroc": auroc,
                "support": int(np.sum(y_true == label)),
            }
        )
    return rows


def primary_auroc(metrics: dict) -> float:
    if "macro_auroc" in metrics:
        return float(metrics["macro_auroc"])
    return float(metrics["auc"])


def entropy_from_prob(prob: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    prob = np.asarray(prob, dtype=np.float64)
    return -np.sum(prob * np.log(prob + eps), axis=1)
