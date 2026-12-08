from __future__ import annotations

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import VarianceThreshold, SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier


def make_classifier(name: str = "mlp", seed: int = 42, k_best: int | None = None):
    name = name.lower()
    steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("var", VarianceThreshold()),
        ("scaler", StandardScaler()),
    ]

    if k_best is not None and k_best > 0:
        steps.append(("select", SelectKBest(score_func=f_classif, k=k_best)))

    if name == "logreg":
        clf = LogisticRegression(max_iter=5000, class_weight="balanced", random_state=seed)
    elif name == "svm":
        clf = SVC(C=1.0, kernel="rbf", gamma="scale", class_weight="balanced", probability=True, random_state=seed)
    elif name == "mlp":
        clf = MLPClassifier(
            hidden_layer_sizes=(256, 128, 64),
            activation="relu",
            alpha=1e-4,
            learning_rate_init=1e-3,
            batch_size=32,
            max_iter=500,
            early_stopping=True,
            random_state=seed,
        )
    elif name == "rf":
        # RF does not need scaling, but keeping imputation is useful.
        return Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("var", VarianceThreshold()),
            ("clf", RandomForestClassifier(
                n_estimators=500,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            )),
        ])
    else:
        raise ValueError("name must be one of {'mlp', 'logreg', 'svm', 'rf'}")

    steps.append(("clf", clf))
    return Pipeline(steps)
