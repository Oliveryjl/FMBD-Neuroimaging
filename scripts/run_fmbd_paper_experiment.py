#!/usr/bin/env python
from __future__ import annotations

"""Run the leakage-controlled experiment specified by the final FMBD paper.

Formal mode enforces the staging cohort contract.  ``--rehearsal`` keeps the
same 5x3 nested evaluation but permits a smaller non-AD dataset for software
validation; every output is then marked as non-clinical rehearsal evidence.
"""

import argparse
import hashlib
import json
from pathlib import Path
import re
import sys
import time

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.baselines import (
    alff_falff_features,
    dynamic_fc_features,
    roi_signal_summary_features,
    static_fc_features,
)
from src.data_io import load_one_timeseries
from src.fmri_features import (
    baseline_feature_names,
    fmbd_feature_names,
    fractional_multifractal_components,
)
from src.fusion import nested_quality_entropy_fusion
from src.fractional_dynamics import (
    build_fractional_response,
    fit_A,
    preprocess_timeseries,
)
from src.paper_evaluation import (
    encode_outcome,
    holm_adjust,
    make_held_site_splits,
    make_outer_splits,
    nested_oof_predict,
    paired_auroc_bootstrap,
)


FORMAL_STAGING_COUNTS = {"CU": 150, "MCI": 200, "AD": 150}
DEFAULT_FMRI_QC = ["mean_fd", "censoring_fraction", "median_std_dvars"]
DEFAULT_T1_QC = [
    "joint_variation_coefficient",
    "entropy_focus",
    "segmentation_outlier_fraction",
]
COMMON_NON_FEATURE_COLUMNS = {
    "subject_id",
    "label",
    "diagnosis",
    "conversion_label",
    "site",
    "site_id",
    "visit",
    "visit_code",
    "age",
    "sex",
    "education",
    "phase",
    "scanner",
    "manufacturer",
    "mean_fd",
    "censoring_fraction",
    "median_std_dvars",
    "joint_variation_coefficient",
    "entropy_focus",
    "segmentation_outlier_fraction",
}

FEATURE_CACHE_VERSION = 3
FEATURE_CACHE_MATRICES = [
    "A",
    "A_without_u",
    "alpha",
    "multifractal",
    "errors",
    "fmbd",
    "fmbd_without_all_fractional",
    "fmbd_without_alpha",
    "fmbd_without_A",
    "fmbd_without_u",
    "fmbd_without_multifractal",
    "static_fc",
    "dynamic_fc",
    "alff_falff",
    "regional_signal_summaries",
]
LARGE_ATTRIBUTION_KEYS = {
    "oof_attribution",
    "oof_signed_class_attribution",
    "oof_attribution_fmri",
    "oof_attribution_t1",
    "oof_signed_class_attribution_fmri",
    "oof_signed_class_attribution_t1",
}


def _split_csv(value: str) -> list[str]:
    return [part.strip() for part in value.split(",") if part.strip()]


def _parse_counts(value: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in _split_csv(value):
        label, count = item.split(":", 1)
        counts[label.strip()] = int(count)
    return counts


def _slug(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_")


def _jsonable(value):
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    return value


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _matrix_sequence_sha256(matrices: list[np.ndarray]) -> str:
    """Hash a locked sequence of time-series matrices without serializing it."""
    digest = hashlib.sha256()
    for index, matrix in enumerate(matrices):
        array = np.ascontiguousarray(matrix, dtype=np.float64)
        digest.update(index.to_bytes(8, byteorder="little", signed=False))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _subject_tr_values(tr: float | list[float] | np.ndarray, n_subjects: int) -> np.ndarray:
    if np.isscalar(tr):
        values = np.full(n_subjects, float(tr), dtype=float)
    else:
        values = np.asarray(tr, dtype=float)
        if values.shape != (n_subjects,):
            raise ValueError(
                "Subject-specific TR values must match the locked cohort: "
                f"got {values.shape}, expected {(n_subjects,)}"
            )
    if not np.isfinite(values).all() or np.any(values <= 0):
        raise ValueError(f"TR values must be finite and positive: {values}")
    return values


def _feature_cache_contract(
    primary: list[np.ndarray],
    filtered: list[np.ndarray],
    subject_ids: list[str],
    *,
    memory: int,
    tr: float | list[float] | np.ndarray,
    window: int,
    step: int,
    precomputed_fmbd_path: Path | None,
    precomputed_order_path: Path | None,
) -> dict:
    """Return the content and implementation signature for reusable features."""
    implementation_files = [
        Path(__file__),
        PROJECT_ROOT / "src" / "baselines.py",
        PROJECT_ROOT / "src" / "fmri_features.py",
        PROJECT_ROOT / "src" / "fractional_dynamics.py",
        PROJECT_ROOT / "src" / "multifractal.py",
    ]
    tr_values = _subject_tr_values(tr, len(subject_ids))
    return {
        "version": FEATURE_CACHE_VERSION,
        "subject_ids": [str(value) for value in subject_ids],
        "primary_sha256": _matrix_sequence_sha256(primary),
        "filtered_sha256": _matrix_sequence_sha256(filtered),
        "parameters": {
            "memory": int(memory),
            "tr_seconds_by_subject": [float(value) for value in tr_values],
            "dynamic_window": int(window),
            "dynamic_step": int(step),
        },
        "precomputed_fmbd_sha256": (
            _file_sha256(precomputed_fmbd_path) if precomputed_fmbd_path is not None else None
        ),
        "precomputed_subject_order_sha256": (
            _file_sha256(precomputed_order_path) if precomputed_order_path is not None else None
        ),
        "implementation_sha256": {
            path.name: _file_sha256(path) for path in implementation_files
        },
    }


def _read_cohort(
    manifest_csv: Path,
    t1_csv: Path,
    subject_col: str,
    label_col: str,
    t1_qc_cols: list[str],
) -> tuple[pd.DataFrame, list[str]]:
    manifest = pd.read_csv(manifest_csv)
    t1 = pd.read_csv(t1_csv)
    for table_name, table in [("manifest", manifest), ("T1 table", t1)]:
        if subject_col not in table.columns:
            raise ValueError(f"{table_name} lacks {subject_col!r}")
        if table[subject_col].duplicated().any():
            duplicated = table.loc[table[subject_col].duplicated(), subject_col].tolist()
            raise ValueError(f"Duplicate subjects in {table_name}: {duplicated[:10]}")
        table[subject_col] = table[subject_col].astype(str)
    if label_col not in manifest.columns:
        raise ValueError(f"Manifest lacks outcome column {label_col!r}")
    if manifest[label_col].isna().any():
        raise ValueError(f"Manifest outcome column {label_col!r} contains missing values")
    manifest = manifest.assign(_manifest_order=np.arange(len(manifest), dtype=int))

    if label_col in t1.columns:
        t1 = t1.rename(columns={label_col: "_t1_label"})
    reserved = set(COMMON_NON_FEATURE_COLUMNS)
    reserved.update(t1_qc_cols)
    reserved.update({subject_col, label_col, "_t1_label"})
    feature_cols = [
        column
        for column in t1.columns
        if column not in reserved and pd.api.types.is_numeric_dtype(t1[column])
    ]
    if not feature_cols:
        raise ValueError("No numeric T1 morphometry columns were found")

    keep = [subject_col, *feature_cols]
    keep += [column for column in t1_qc_cols if column in t1.columns]
    if "_t1_label" in t1.columns:
        keep.append("_t1_label")
    paired = manifest.merge(
        t1[keep], on=subject_col, how="inner", validate="one_to_one", sort=False
    )
    if len(paired) != len(manifest):
        missing = sorted(set(manifest[subject_col]) - set(paired[subject_col]))
        raise ValueError(f"Missing paired T1 features for {len(missing)} participants: {missing[:10]}")
    if "_t1_label" in paired.columns:
        disagreement = paired[label_col].astype(str) != paired["_t1_label"].astype(str)
        if disagreement.any():
            rows = paired.loc[disagreement, [subject_col, label_col, "_t1_label"]]
            raise ValueError(f"Outcome disagreement between manifest and T1 table:\n{rows}")
    paired = paired.sort_values("_manifest_order").drop(columns="_manifest_order")
    return paired.reset_index(drop=True), feature_cols


def _qc_matrix(frame: pd.DataFrame, columns: list[str]) -> np.ndarray | None:
    available = [column for column in columns if column in frame.columns]
    if not available:
        return None
    return frame[available].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)


def _load_timeseries(frame: pd.DataFrame, path_col: str) -> list[np.ndarray]:
    if path_col not in frame.columns:
        raise ValueError(f"Manifest lacks time-series path column {path_col!r}")
    matrices = []
    for row_index, value in enumerate(frame[path_col]):
        try:
            matrices.append(load_one_timeseries(value))
        except Exception as error:
            raise RuntimeError(
                f"Failed to load {path_col} for row {row_index}: {value}: {error}"
            ) from error
    return matrices


def _extract_feature_matrices(
    primary: list[np.ndarray],
    filtered: list[np.ndarray],
    subject_ids: list[str],
    memory: int,
    tr: float | list[float] | np.ndarray,
    window: int,
    step: int,
    precomputed_fmbd: np.ndarray | None = None,
) -> tuple[dict[str, np.ndarray], list[str], pd.DataFrame]:
    roi_counts = {matrix.shape[1] for matrix in primary + filtered}
    if len(roi_counts) != 1:
        raise ValueError(f"All scans must use the same atlas; ROI counts={sorted(roi_counts)}")
    n_rois = roi_counts.pop()

    component_rows: dict[str, list[np.ndarray]] = {
        "A": [],
        "A_without_u": [],
        "alpha": [],
        "multifractal": [],
        "errors": [],
    }
    qc_rows = []
    if precomputed_fmbd is not None:
        precomputed_fmbd = np.asarray(precomputed_fmbd, dtype=np.float64)
        expected = n_rois ** 2 + n_rois + 24 + 2
        if precomputed_fmbd.shape != (len(primary), expected):
            raise ValueError(
                f"Precomputed FMBD matrix must have shape {(len(primary), expected)}, "
                f"got {precomputed_fmbd.shape}"
            )

    for index, (subject_id, matrix) in enumerate(zip(subject_ids, primary), start=1):
        started = time.perf_counter()
        if precomputed_fmbd is None:
            components, meta = fractional_multifractal_components(
                matrix,
                memory=memory,
                scaling="minmax",
            )
            delta_h = float(meta["mfdfa"]["delta_H_mean"])
            delta_alpha = float(meta["mfdfa"]["delta_alpha_mean"])
        else:
            row = precomputed_fmbd[index - 1]
            boundary_a = n_rois ** 2
            boundary_alpha = boundary_a + n_rois
            boundary_mf = boundary_alpha + 24
            alpha = row[boundary_a:boundary_alpha].copy()
            scaled = preprocess_timeseries(matrix, scaling="minmax")
            response = build_fractional_response(scaled, alpha=alpha, memory=memory)
            A_without_u, prediction = fit_A(response, scaled, ridge=1e-6)
            denominator = np.linalg.norm(response[1:]) + 1e-8
            error_without_u = float(
                np.linalg.norm(response[1:] - prediction) / denominator
            )
            components = {
                "A": row[:boundary_a].copy(),
                "A_without_u": A_without_u.reshape(-1),
                "alpha": alpha,
                "multifractal": row[boundary_alpha:boundary_mf].copy(),
                "errors": row[boundary_mf:].copy(),
            }
            # The first error is recomputed from exactly the no-U fit used by
            # the ablation, preventing stale cache values from entering it.
            components["errors"][0] = error_without_u
            delta_h = float("nan")
            delta_alpha = float("nan")
        for name in component_rows:
            component_rows[name].append(components[name])
        qc_rows.append(
            {
                "subject_id": subject_id,
                "n_timepoints": int(matrix.shape[0]),
                "n_rois": int(matrix.shape[1]),
                "relative_error_without_u": float(components["errors"][0]),
                "relative_error_with_u": float(components["errors"][1]),
                "alpha_mean": float(np.mean(components["alpha"])),
                "delta_H_mean": delta_h,
                "delta_alpha_mean": delta_alpha,
                "seconds": float(time.perf_counter() - started),
            }
        )
        print(f"FMBD features {index}/{len(subject_ids)}: {subject_id}", flush=True)

    components = {name: np.vstack(rows) for name, rows in component_rows.items()}
    tr_values = _subject_tr_values(tr, len(subject_ids))
    matrices: dict[str, np.ndarray] = {
        **components,
        "fmbd": np.concatenate(
            [
                components["A"],
                components["alpha"],
                components["multifractal"],
                components["errors"],
            ],
            axis=1,
        ),
        "fmbd_without_all_fractional": components["multifractal"],
        "fmbd_without_alpha": np.concatenate(
            [components["A"], components["multifractal"], components["errors"]],
            axis=1,
        ),
        "fmbd_without_A": np.concatenate(
            [components["alpha"], components["multifractal"], components["errors"]],
            axis=1,
        ),
        "fmbd_without_u": np.concatenate(
            [
                components["A_without_u"],
                components["alpha"],
                components["multifractal"],
                components["errors"][:, :1],
            ],
            axis=1,
        ),
        "fmbd_without_multifractal": np.concatenate(
            [components["A"], components["alpha"], components["errors"]],
            axis=1,
        ),
        "static_fc": np.vstack([static_fc_features(matrix) for matrix in filtered]),
        "dynamic_fc": np.vstack(
            [dynamic_fc_features(matrix, window=window, step=step) for matrix in filtered]
        ),
        "alff_falff": np.vstack(
            [
                alff_falff_features(matrix, tr=float(subject_tr))
                for matrix, subject_tr in zip(filtered, tr_values)
            ]
        ),
        "regional_signal_summaries": np.vstack(
            [roi_signal_summary_features(matrix) for matrix in primary]
        ),
    }
    return matrices, fmbd_feature_names(n_rois), pd.DataFrame(qc_rows)


def _save_feature_cache(
    feature_dir: Path,
    matrices: dict[str, np.ndarray],
    subject_ids: list[str],
    fmbd_names: list[str],
    extraction_qc: pd.DataFrame,
    cache_contract: dict,
) -> None:
    feature_dir.mkdir(parents=True, exist_ok=True)
    for name, matrix in matrices.items():
        np.save(feature_dir / f"{name}.npy", matrix)
    (feature_dir / "subject_order.json").write_text(
        json.dumps(subject_ids, indent=2), encoding="utf-8"
    )
    (feature_dir / "fmbd_feature_names.txt").write_text(
        "\n".join(fmbd_names), encoding="utf-8"
    )
    extraction_qc.to_csv(feature_dir / "fractional_extraction_qc.csv", index=False)
    (feature_dir / "feature_cache_contract.json").write_text(
        json.dumps(cache_contract, indent=2), encoding="utf-8"
    )


def _load_feature_cache(
    feature_dir: Path,
    subject_ids: list[str],
    expected_contract: dict,
) -> tuple[dict[str, np.ndarray], list[str], pd.DataFrame] | None:
    order_path = feature_dir / "subject_order.json"
    contract_path = feature_dir / "feature_cache_contract.json"
    if not order_path.exists() or not contract_path.exists():
        return None
    cached_order = json.loads(order_path.read_text(encoding="utf-8"))
    if cached_order != subject_ids:
        raise ValueError("Cached feature subject order differs from the locked cohort")
    cached_contract = json.loads(contract_path.read_text(encoding="utf-8"))
    if cached_contract != expected_contract:
        return None
    if not all(
        (feature_dir / f"{name}.npy").exists() for name in FEATURE_CACHE_MATRICES
    ):
        return None
    matrices = {
        name: np.load(feature_dir / f"{name}.npy") for name in FEATURE_CACHE_MATRICES
    }
    malformed = {
        name: matrix.shape
        for name, matrix in matrices.items()
        if matrix.ndim != 2 or matrix.shape[0] != len(subject_ids)
    }
    if malformed:
        raise ValueError(f"Cached feature matrices have invalid shapes: {malformed}")
    names = (feature_dir / "fmbd_feature_names.txt").read_text(encoding="utf-8").splitlines()
    qc = pd.read_csv(feature_dir / "fractional_extraction_qc.csv")
    return matrices, names, qc


def _save_result(
    name: str,
    result: dict,
    subject_ids: list[str],
    true_labels: np.ndarray,
    result_dir: Path,
    feature_names: list[str] | None = None,
    modality_feature_names: dict[str, list[str]] | None = None,
) -> dict:
    slug = _slug(name)
    method_dir = result_dir / slug
    method_dir.mkdir(parents=True, exist_ok=True)
    classes = np.asarray(result["classes"]).astype(str)
    probability = np.asarray(result["oof_probability"], dtype=float)
    prediction = np.asarray(result["oof_prediction"], dtype=int)
    frame = pd.DataFrame(
        {
            "subject_id": subject_ids,
            "true_label": true_labels.astype(str),
            "predicted_label": classes[prediction],
        }
    )
    for column, class_name in enumerate(classes):
        frame[f"probability_{class_name}"] = probability[:, column]
    if "functional_weight" in result:
        frame["functional_weight"] = np.asarray(result["functional_weight"], dtype=float)
    frame.to_csv(method_dir / "locked_oof_predictions.csv", index=False)

    attribution_blocks: list[tuple[str, np.ndarray, np.ndarray | None, list[str]]] = []
    if "oof_attribution" in result and feature_names is not None:
        attribution_blocks.append(
            (
                "combined",
                np.asarray(result["oof_attribution"], dtype=float),
                np.asarray(result.get("oof_signed_class_attribution"), dtype=float)
                if "oof_signed_class_attribution" in result
                else None,
                feature_names,
            )
        )
    if modality_feature_names is not None:
        for modality, names in modality_feature_names.items():
            absolute_key = f"oof_attribution_{modality}"
            signed_key = f"oof_signed_class_attribution_{modality}"
            if absolute_key in result:
                attribution_blocks.append(
                    (
                        modality,
                        np.asarray(result[absolute_key], dtype=float),
                        np.asarray(result[signed_key], dtype=float)
                        if signed_key in result
                        else None,
                        names,
                    )
                )

    if attribution_blocks:
        all_absolute = []
        all_names = []
        all_modalities = []
        for modality, absolute, signed, names in attribution_blocks:
            if len(names) != absolute.shape[1]:
                raise ValueError(
                    f"Attribution feature-name mismatch for {modality}: "
                    f"{len(names)} names for {absolute.shape[1]} columns"
                )
            np.save(method_dir / f"locked_oof_absolute_linear_shap_{modality}.npy", absolute)
            if signed is not None:
                np.save(method_dir / f"locked_oof_signed_class_linear_shap_{modality}.npy", signed)
                signed_rows = []
                for class_index, class_name in enumerate(classes):
                    for feature_index, feature_name in enumerate(names):
                        values = signed[:, class_index, feature_index]
                        signed_rows.append(
                            {
                                "modality": modality,
                                "class": class_name,
                                "feature": feature_name,
                                "mean_signed_shap": float(np.mean(values)),
                                "mean_absolute_shap": float(np.mean(np.abs(values))),
                            }
                        )
                pd.DataFrame(signed_rows).to_csv(
                    method_dir / f"signed_class_attribution_summary_{modality}.csv",
                    index=False,
                )
            all_absolute.append(absolute)
            all_names.extend(names)
            all_modalities.extend([modality] * len(names))

        combined_absolute = np.concatenate(all_absolute, axis=1)
        denominator = combined_absolute.sum(axis=1, keepdims=True)
        normalized = np.divide(
            combined_absolute,
            denominator,
            out=np.zeros_like(combined_absolute),
            where=denominator > 0,
        )
        pd.DataFrame(
            {
                "modality": all_modalities,
                "feature": all_names,
                "mean_normalized_absolute_shap": normalized.mean(axis=0),
            }
        ).sort_values("mean_normalized_absolute_shap", ascending=False).to_csv(
            method_dir / "feature_attribution_summary.csv", index=False
        )

    serializable = {
        key: value
        for key, value in result.items()
        if key
        not in {
            "oof_probability",
            "oof_prediction",
            "encoded_outcome",
            "functional_weight",
            "oof_attribution",
            "oof_signed_class_attribution",
            "oof_attribution_fmri",
            "oof_attribution_t1",
            "oof_signed_class_attribution_fmri",
            "oof_signed_class_attribution_t1",
        }
    }
    (method_dir / "nested_result.json").write_text(
        json.dumps(_jsonable(serializable), indent=2), encoding="utf-8"
    )
    primary = result["pooled_oof"]["primary"]
    return {
        "method": name,
        "n_subjects": int(result["n_subjects"]),
        "n_features": int(result.get("n_features", result.get("n_features_fmri", 0))),
        "balanced_accuracy": float(primary["balanced_accuracy"]),
        "f1": float(primary["f1"]),
        "auroc": float(primary["auroc"]),
    }


def _release_persisted_attributions(result: dict) -> None:
    """Release large arrays after they have been exported by ``_save_result``."""
    for key in LARGE_ATTRIBUTION_KEYS:
        result.pop(key, None)


def _external_feature_matrix(
    specification: str,
    subject_ids: list[str],
    subject_col: str,
) -> tuple[str, np.ndarray, list[str]]:
    name, path_text = specification.split("=", 1)
    table = pd.read_csv(path_text)
    if subject_col not in table.columns:
        raise ValueError(f"External feature table {path_text} lacks {subject_col}")
    table[subject_col] = table[subject_col].astype(str)
    if table[subject_col].duplicated().any():
        raise ValueError(f"External feature table {path_text} contains duplicates")
    columns = [
        column
        for column in table.columns
        if column != subject_col and pd.api.types.is_numeric_dtype(table[column])
    ]
    if not columns:
        raise ValueError(f"External feature table {path_text} has no numeric features")
    aligned = pd.DataFrame({subject_col: subject_ids}).merge(
        table[[subject_col, *columns]], on=subject_col, how="left", validate="one_to_one"
    )
    if aligned[columns].isna().all(axis=1).any():
        raise ValueError(f"External feature table {path_text} lacks locked participants")
    return name.strip(), aligned[columns].to_numpy(dtype=float), columns


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest_csv", type=Path, required=True)
    parser.add_argument("--t1_csv", type=Path, required=True)
    parser.add_argument("--out_dir", type=Path, default=Path("outputs/fmbd_paper_experiment"))
    parser.add_argument("--subject_col", default="subject_id")
    parser.add_argument("--label_col", default="label")
    parser.add_argument("--primary_path_col", default="rsfmri_ts_path")
    parser.add_argument("--bandpass_path_col", default="rsfmri_bandpass_path")
    parser.add_argument("--site_col", default="site")
    parser.add_argument("--fmri_qc_cols", default=",".join(DEFAULT_FMRI_QC))
    parser.add_argument("--t1_qc_cols", default=",".join(DEFAULT_T1_QC))
    parser.add_argument("--class_order", default="CU,MCI,AD")
    parser.add_argument("--expected_counts", default="CU:150,MCI:200,AD:150")
    parser.add_argument("--expected_rois", type=int, default=100)
    parser.add_argument("--expected_t1_features", type=int, default=300)
    parser.add_argument("--memory", type=int, default=20)
    parser.add_argument("--tr", type=float, default=None)
    parser.add_argument("--dynamic_window", type=int, default=30)
    parser.add_argument("--dynamic_step", type=int, default=5)
    parser.add_argument("--outer_folds", type=int, default=5)
    parser.add_argument("--inner_folds", type=int, default=3)
    parser.add_argument("--bootstrap", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_jobs", type=int, default=-1)
    parser.add_argument("--reuse_features", action="store_true")
    parser.add_argument(
        "--precomputed_fmbd_npy",
        type=Path,
        default=None,
        help=(
            "Optional previously extracted 10,126-column FMBD matrix in locked "
            "subject order. The no-U operator is still recomputed from raw signals."
        ),
    )
    parser.add_argument(
        "--precomputed_fmbd_subject_order",
        type=Path,
        default=None,
        help=(
            "JSON list of subject IDs matching --precomputed_fmbd_npy row order. "
            "Required in formal mode to prevent silent participant misalignment."
        ),
    )
    parser.add_argument("--rehearsal", action="store_true")
    parser.add_argument(
        "--external_feature",
        action="append",
        default=[],
        metavar="NAME=CSV",
        help="Precomputed BrainLM/NeuroSTORM or other participant embeddings.",
    )
    parser.add_argument(
        "--paired_comparators",
        default="ALFF/fALFF,Simple rs-fMRI + T1 concatenation,Paired-Modality Cross-Attention,BrainLM + T1 fusion",
    )
    args = parser.parse_args()

    if args.outer_folds < 2 or args.inner_folds < 2:
        raise ValueError("Outer and inner fold counts must both be at least two")
    if args.bootstrap < 1:
        raise ValueError("At least one bootstrap replicate is required")
    if args.memory < 1:
        raise ValueError("Fractional-memory length must be positive")
    if args.dynamic_window < 2 or args.dynamic_step < 1:
        raise ValueError("Dynamic-FC window must be >=2 and step must be >=1")

    started = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    fmri_qc_cols = _split_csv(args.fmri_qc_cols)
    t1_qc_cols = _split_csv(args.t1_qc_cols)
    paired, t1_feature_cols = _read_cohort(
        args.manifest_csv,
        args.t1_csv,
        args.subject_col,
        args.label_col,
        t1_qc_cols,
    )
    labels = paired[args.label_col].astype(str).to_numpy()
    subject_ids = paired[args.subject_col].astype(str).tolist()
    class_order = _split_csv(args.class_order)
    if args.rehearsal and set(class_order) != set(np.unique(labels)):
        class_order = sorted(np.unique(labels).tolist())
    outcome = encode_outcome(labels, class_order=class_order)
    outer_splits = make_outer_splits(
        outcome.values,
        n_splits=args.outer_folds,
        seed=args.seed,
    )

    warnings: list[str] = []
    observed_counts = pd.Series(labels).value_counts().to_dict()
    if args.rehearsal:
        warnings.append(
            "NON-CLINICAL PIPELINE REHEARSAL: outputs are not AD/MCI evidence and "
            "must not replace the paper's locked ADNI OOF predictions."
        )
    else:
        expected_counts = _parse_counts(args.expected_counts)
        if observed_counts != expected_counts:
            raise ValueError(
                f"Formal cohort mismatch: expected {expected_counts}, observed {observed_counts}"
            )
        if len(t1_feature_cols) != args.expected_t1_features:
            raise ValueError(
                f"Formal T1 feature mismatch: expected {args.expected_t1_features}, "
                f"observed {len(t1_feature_cols)}"
            )
        for required in [args.bandpass_path_col, args.site_col, *fmri_qc_cols, *t1_qc_cols]:
            if required not in paired.columns:
                raise ValueError(f"Formal manifest is missing required column {required!r}")

    primary = _load_timeseries(paired, args.primary_path_col)
    if args.bandpass_path_col in paired.columns:
        filtered = _load_timeseries(paired, args.bandpass_path_col)
    else:
        filtered = primary
        warnings.append(
            f"{args.bandpass_path_col!r} was absent; rehearsal reused primary signals "
            "for ALFF/fALFF and FC. Formal paper runs must provide band-passed signals."
        )
    roi_counts = {matrix.shape[1] for matrix in primary + filtered}
    if roi_counts != {args.expected_rois}:
        raise ValueError(
            f"Expected Schaefer-{args.expected_rois} matrices; observed ROI counts={roi_counts}"
        )

    if args.tr is not None:
        tr = _subject_tr_values(float(args.tr), len(paired))
    elif "tr_seconds" in paired.columns:
        tr = _subject_tr_values(
            pd.to_numeric(paired["tr_seconds"], errors="raise").to_numpy(dtype=float),
            len(paired),
        )
    else:
        tr = _subject_tr_values(3.0, len(paired))
        warnings.append("TR was not uniquely available; defaulted to 3.0 seconds")

    feature_dir = args.out_dir / "feature_matrices"
    cache_contract = _feature_cache_contract(
        primary,
        filtered,
        subject_ids,
        memory=args.memory,
        tr=tr,
        window=args.dynamic_window,
        step=args.dynamic_step,
        precomputed_fmbd_path=args.precomputed_fmbd_npy,
        precomputed_order_path=args.precomputed_fmbd_subject_order,
    )
    cached = (
        _load_feature_cache(feature_dir, subject_ids, cache_contract)
        if args.reuse_features
        else None
    )
    cache_reused = cached is not None
    if args.reuse_features and cached is None and feature_dir.exists():
        print("Feature cache is incomplete or stale; recomputing it.", flush=True)
    if cached is None:
        precomputed_fmbd = (
            np.load(args.precomputed_fmbd_npy)
            if args.precomputed_fmbd_npy is not None
            else None
        )
        if precomputed_fmbd is not None:
            if args.precomputed_fmbd_subject_order is None:
                if not args.rehearsal:
                    raise ValueError(
                        "Formal precomputed FMBD input requires "
                        "--precomputed_fmbd_subject_order"
                    )
                warnings.append(
                    "Rehearsal precomputed FMBD rows were assumed to follow manifest order."
                )
            else:
                supplied_order = json.loads(
                    args.precomputed_fmbd_subject_order.read_text(encoding="utf-8")
                )
                supplied_order = [str(value) for value in supplied_order]
                if supplied_order != subject_ids:
                    raise ValueError(
                        "Precomputed FMBD subject order differs from the locked cohort"
                    )
        matrices, fmbd_names, extraction_qc = _extract_feature_matrices(
            primary,
            filtered,
            subject_ids,
            memory=args.memory,
            tr=tr,
            window=args.dynamic_window,
            step=args.dynamic_step,
            precomputed_fmbd=precomputed_fmbd,
        )
        _save_feature_cache(
            feature_dir,
            matrices,
            subject_ids,
            fmbd_names,
            extraction_qc,
            cache_contract,
        )
    else:
        matrices, fmbd_names, extraction_qc = cached

    expected_fmbd_features = args.expected_rois ** 2 + args.expected_rois + 24 + 2
    if matrices["fmbd"].shape[1] != expected_fmbd_features:
        raise ValueError(
            f"FMBD vector must contain {expected_fmbd_features} features; "
            f"observed {matrices['fmbd'].shape[1]}"
        )
    X_t1 = paired[t1_feature_cols].to_numpy(dtype=float)
    matrices["t1"] = X_t1
    matrices["simple_concat"] = np.concatenate(
        [matrices["static_fc"], matrices["alff_falff"], X_t1], axis=1
    )
    matrices["feature_fusion"] = np.concatenate([matrices["fmbd"], X_t1], axis=1)
    for matrix_name in ["t1", "simple_concat", "feature_fusion"]:
        np.save(feature_dir / f"{matrix_name}.npy", matrices[matrix_name])
    fmri_qc = _qc_matrix(paired, fmri_qc_cols)
    t1_qc = _qc_matrix(paired, t1_qc_cols)

    locked = paired.copy()
    locked.insert(0, "locked_row", np.arange(len(locked)))
    locked.to_csv(args.out_dir / "locked_cohort_manifest.csv", index=False)
    feature_inventory = pd.DataFrame(
        [
            {
                "feature_set": name,
                "n_subjects": int(matrix.shape[0]),
                "n_features": int(matrix.shape[1]),
                "finite_fraction": float(np.isfinite(matrix).mean()),
            }
            for name, matrix in matrices.items()
        ]
    )
    feature_inventory.to_csv(args.out_dir / "feature_inventory.csv", index=False)

    results: dict[str, dict] = {}
    summary_rows: list[dict] = []
    result_dir = args.out_dir / "methods"

    def run_tabular(name: str, matrix: np.ndarray, names: list[str] | None = None, attribution: bool = False):
        print(f"\n=== {name} ===", flush=True)
        result = nested_oof_predict(
            matrix,
            labels,
            outer_splits=outer_splits,
            inner_folds=args.inner_folds,
            seed=args.seed,
            n_bootstrap=args.bootstrap,
            n_jobs=args.n_jobs,
            collect_attributions=attribution,
            class_order=class_order,
        )
        results[name] = result
        summary_rows.append(
            _save_result(name, result, subject_ids, labels, result_dir, feature_names=names)
        )
        _release_persisted_attributions(result)

    run_tabular("ALFF/fALFF", matrices["alff_falff"])
    run_tabular("Static FC", matrices["static_fc"])
    run_tabular("Dynamic FC", matrices["dynamic_fc"])
    run_tabular("Regional signal summaries", matrices["regional_signal_summaries"])
    run_tabular("T1 morphometry", X_t1, names=t1_feature_cols)
    run_tabular("Simple rs-fMRI + T1 concatenation", matrices["simple_concat"])
    run_tabular(
        "Feature fusion only",
        matrices["feature_fusion"],
        names=[*fmbd_names, *t1_feature_cols],
        attribution=True,
    )
    run_tabular(
        "Without T1 morphometry",
        matrices["fmbd"],
        names=fmbd_names,
        attribution=True,
    )

    for specification in args.external_feature:
        name, matrix, names = _external_feature_matrix(
            specification, subject_ids, args.subject_col
        )
        run_tabular(name, matrix, names=names)

    def run_fusion(
        name: str,
        fmri_matrix: np.ndarray,
        uniform: bool = False,
        attribution: bool = False,
        fmri_names: list[str] | None = None,
    ):
        print(f"\n=== {name} ===", flush=True)
        result = nested_quality_entropy_fusion(
            fmri_matrix,
            X_t1,
            labels,
            fmri_qc=fmri_qc,
            t1_qc=t1_qc,
            outer_splits=outer_splits,
            inner_folds=args.inner_folds,
            seed=args.seed,
            n_bootstrap=args.bootstrap,
            n_jobs=args.n_jobs,
            uniform=uniform,
            collect_attributions=attribution,
            class_order=class_order,
        )
        results[name] = result
        modality_names = None
        if attribution:
            if fmri_names is None:
                raise ValueError(f"Feature names are required for attribution: {name}")
            modality_names = {"fmri": fmri_names, "t1": t1_feature_cols}
        summary_rows.append(
            _save_result(
                name,
                result,
                subject_ids,
                labels,
                result_dir,
                modality_feature_names=modality_names,
            )
        )
        _release_persisted_attributions(result)

    run_fusion(
        "Full FMBD",
        matrices["fmbd"],
        attribution=True,
        fmri_names=fmbd_names,
    )
    run_fusion("Uniform decision average", matrices["fmbd"], uniform=True)
    run_fusion("Without all fractional dynamics", matrices["fmbd_without_all_fractional"])
    run_fusion("Without regional orders alpha", matrices["fmbd_without_alpha"])
    run_fusion("Without directed coupling A", matrices["fmbd_without_A"])
    run_fusion("Without sparse inputs U", matrices["fmbd_without_u"])
    run_fusion("Without multifractal descriptors", matrices["fmbd_without_multifractal"])

    if args.site_col in paired.columns and paired[args.site_col].nunique() > 1:
        site_splits = make_held_site_splits(paired[args.site_col].astype(str).to_numpy())
        held_site = nested_quality_entropy_fusion(
            matrices["fmbd"],
            X_t1,
            labels,
            fmri_qc=fmri_qc,
            t1_qc=t1_qc,
            outer_splits=site_splits,
            inner_folds=args.inner_folds,
            seed=args.seed,
            n_bootstrap=args.bootstrap,
            n_jobs=args.n_jobs,
            class_order=class_order,
        )
        results["Pooled held-site FMBD"] = held_site
        summary_rows.append(
            _save_result(
                "Pooled held-site FMBD", held_site, subject_ids, labels, result_dir
            )
        )
    else:
        warnings.append("Held-site analysis was skipped because no multi-site column was available")

    summary = pd.DataFrame(summary_rows).sort_values("auroc", ascending=False)
    summary.to_csv(args.out_dir / "metrics_summary.csv", index=False)

    comparisons = []
    full = results["Full FMBD"]
    y_encoded = np.asarray(full["encoded_outcome"], dtype=int)
    for offset, comparator in enumerate(_split_csv(args.paired_comparators)):
        if comparator not in results:
            warnings.append(
                f"Paired comparison {comparator!r} is evaluated when supplied through "
                "--external_feature NAME=CSV as a pretrained/learned comparator."
            )
            continue
        comparison = paired_auroc_bootstrap(
            y_encoded,
            np.asarray(full["oof_probability"]),
            np.asarray(results[comparator]["oof_probability"]),
            n_bootstrap=args.bootstrap,
            seed=args.seed + 5000 + offset,
        )
        comparisons.append({"method_a": "Full FMBD", "method_b": comparator, **comparison})
    if comparisons:
        adjusted = holm_adjust([row["p_unadjusted"] for row in comparisons])
        for row, p_adjusted in zip(comparisons, adjusted):
            row["p_holm"] = p_adjusted
            row["ci_low"], row["ci_high"] = row.pop("ci")
        pd.DataFrame(comparisons).to_csv(
            args.out_dir / "paired_auroc_comparisons.csv", index=False
        )

    metadata = {
        "status": "completed",
        "mode": "rehearsal" if args.rehearsal else "formal",
        "warning": warnings,
        "paper_contract": {
            "outer_folds": 5,
            "inner_folds": 3,
            "bootstrap_replicates": 10_000,
            "expected_rois": 100,
            "expected_fmbd_features": 10_126,
            "expected_t1_features": 300,
            "formal_staging_counts": FORMAL_STAGING_COUNTS,
        },
        "actual_run": {
            "n_subjects": int(len(paired)),
            "label_counts": observed_counts,
            "outer_folds": args.outer_folds,
            "inner_folds": args.inner_folds,
            "bootstrap_replicates": args.bootstrap,
            "n_rois": args.expected_rois,
            "n_fmbd_features": int(matrices["fmbd"].shape[1]),
            "n_t1_features": int(X_t1.shape[1]),
            "tr_seconds": [float(value) for value in tr],
            "seed": args.seed,
            "feature_cache_reused": cache_reused,
            "elapsed_seconds": float(time.time() - started),
        },
        "data": {
            "manifest": str(args.manifest_csv.resolve()),
            "manifest_sha256": _file_sha256(args.manifest_csv),
            "t1_features": str(args.t1_csv.resolve()),
            "t1_sha256": _file_sha256(args.t1_csv),
        },
    }
    (args.out_dir / "run_metadata.json").write_text(
        json.dumps(_jsonable(metadata), indent=2), encoding="utf-8"
    )
    print("\n" + summary.to_string(index=False))
    print(f"\nOutputs: {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
