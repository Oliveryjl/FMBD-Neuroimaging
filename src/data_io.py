from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd
import warnings


def load_one_timeseries(path: str | Path, array_index: int | None = None) -> np.ndarray:
    path = Path(str(path).replace("\\", "/"))
    if not path.exists():
        raise FileNotFoundError(path)

    if str(path).lower().endswith(".npy"):
        X = np.load(path)

        # Case 1: one subject per file, already T x R.
        if X.ndim == 2:
            pass

        # Case 2: one cohort file, indexed as N x T x R.
        elif X.ndim == 3:
            if array_index is None:
                raise ValueError(
                    f"Loaded a 3D cohort array {X.shape} from {path}, "
                    "but no rsfmri_index was provided."
                )

            idx = int(array_index)

            # Support both 0-based and 1-based indexing.
            if 0 <= idx < X.shape[0]:
                X = X[idx]
            elif 1 <= idx <= X.shape[0]:
                X = X[idx - 1]
            else:
                raise IndexError(
                    f"rsfmri_index={idx} is out of range for array shape {X.shape}"
                )
        else:
            raise ValueError(f"Expected 2D or 3D .npy array, got {X.shape} from {path}")

    elif str(path).lower().endswith(".csv"):
        df = pd.read_csv(path)
        X = df.select_dtypes(include=[np.number]).to_numpy()

    elif str(path).lower().endswith(".tsv"):
        df = pd.read_csv(path, sep="\t")
        X = df.select_dtypes(include=[np.number]).to_numpy()

    else:
        raise ValueError(f"Unsupported ROI time-series file: {path}")

    X = np.asarray(X, dtype=np.float64)

    if X.ndim != 2:
        raise ValueError(f"Expected T x R array after indexing, got {X.shape} from {path}")

    # Common mistake: saved as R x T.
    if X.shape[0] < X.shape[1] and X.shape[0] <= 512 and X.shape[1] > 512:
        # In your case 197 x 434 should NOT be transposed.
        # This branch is kept conservative.
        pass

    # Handle NaN/Inf without deleting most time points.
    if not np.isfinite(X).all():
        X = X.astype(np.float64, copy=True)
        X[~np.isfinite(X)] = np.nan

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            col_mean = np.nanmean(X, axis=0)

        col_mean = np.where(np.isfinite(col_mean), col_mean, 0.0)

        bad = np.isnan(X)
        if bad.any():
            rows, cols = np.where(bad)
            X[rows, cols] = col_mean[cols]

    # Remove zero-variance columns only if needed.
    # std = np.std(X, axis=0)
    # valid_cols = std > 1e-8
    # if valid_cols.sum() < 2:
    #     raise ValueError(f"Too few valid ROI columns after cleaning: {valid_cols.sum()}")

    # X = X[:, valid_cols]
    if X.shape[1] < 2:
        raise ValueError(f"Too few ROI columns after cleaning: {X.shape[1]}")

    if X.shape[0] < 32:
        raise ValueError(f"Too few time points after cleaning: {X.shape[0]}")

    return X



def read_manifest(manifest_csv: str | Path, subject_col: str = "subject_id", label_col: str = "label") -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    for col in [subject_col, label_col]:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in {manifest_csv}")
    df[subject_col] = df[subject_col].astype(str)
    return df


def load_timeseries_from_manifest(
    manifest_csv: str | Path,
    path_col: str = "rsfmri_ts_path",
    subject_col: str = "subject_id",
    label_col: str = "label",
    index_col: str = "rsfmri_index",
) -> tuple[list[np.ndarray], pd.DataFrame]:
    df = read_manifest(manifest_csv, subject_col=subject_col, label_col=label_col)
    if path_col not in df.columns:
        raise ValueError(f"Missing path column {path_col} in {manifest_csv}")

    ts_list = []
    rows = []
    failures = []

    for _, row in df.iterrows():
        try:
            array_index = None
            if index_col in df.columns and pd.notna(row[index_col]):
                array_index = int(row[index_col])

            X = load_one_timeseries(row[path_col], array_index=array_index)
            ts_list.append(X)
            rows.append(row)
        except Exception as e:
            failures.append(
                {
                    "subject_id": row[subject_col],
                    "path": row[path_col],
                    "error": str(e),
                }
            )

    if failures:
        Path("outputs").mkdir(exist_ok=True)
        pd.DataFrame(failures).to_csv("outputs/load_timeseries_failures.csv", index=False)

    if not ts_list:
        raise RuntimeError("No valid rs-fMRI ROI time series loaded.")

    return ts_list, pd.DataFrame(rows).reset_index(drop=True)


def load_tabular_features(
    csv_path: str | Path,
    subject_col: str = "subject_id",
    label_col: str | None = "label",
    prefix: str = "",
    exclude_cols: list[str] | tuple[str, ...] | set[str] | None = None,
) -> tuple[pd.DataFrame, list[str]]:
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Tabular feature file not found: {csv_path}\n"
            "Provide a CSV with one row per subject, a subject column, a label column, "
            "and numeric feature columns. For T1 experiments this should be a prepared "
            "morphometry/ROI feature table, not raw t1w.nii.gz image paths."
        )

    df = pd.read_csv(csv_path)
    if subject_col not in df.columns:
        raise ValueError(f"Missing subject column {subject_col} in {csv_path}")
    if label_col and label_col not in df.columns:
        raise ValueError(f"Missing label column {label_col} in {csv_path}")

    df[subject_col] = df[subject_col].astype(str)

    exclude = {subject_col}
    if label_col and label_col in df.columns:
        exclude.add(label_col)
    if exclude_cols:
        exclude.update(str(column) for column in exclude_cols)
    feature_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]

    if not feature_cols:
        raise ValueError(
            f"No numeric feature columns found in {csv_path}. "
            f"Columns {subject_col!r} and {label_col!r} are identifiers/labels; "
            "all remaining model inputs must be numeric."
        )

    if prefix:
        rename = {c: f"{prefix}{c}" for c in feature_cols}
        df = df.rename(columns=rename)
        feature_cols = [rename[c] for c in feature_cols]

    return df, feature_cols
