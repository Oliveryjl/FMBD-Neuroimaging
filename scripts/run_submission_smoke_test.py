#!/usr/bin/env python
from __future__ import annotations

"""Run an anonymous end-to-end execution test of the FMBD paper pipeline.

The generated data are synthetic and are used only to verify software wiring,
array dimensions, nested splitting, output schemas, and attribution export.
They are not scientific evidence and are deleted unless ``--keep`` is used.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_METHODS = 16  # 15 cohort methods plus pooled held-site FMBD.


def _make_inputs(root: Path, seed: int = 2027) -> tuple[Path, Path, Path, Path]:
    rng = np.random.default_rng(seed)
    subjects = [f"SYN{i:03d}" for i in range(18)]
    labels = np.repeat(["CU", "MCI", "AD"], 6)
    sites = np.tile(["SITE_A", "SITE_B"], 9)

    timeseries_dir = root / "timeseries"
    timeseries_dir.mkdir(parents=True, exist_ok=True)
    manifest_rows = []
    for index, (subject, label, site) in enumerate(zip(subjects, labels, sites)):
        signal = rng.normal(0.0, 1.0, size=(72, 100))
        class_shift = {"CU": 0.0, "MCI": 0.12, "AD": 0.24}[label]
        signal[:, :5] += class_shift
        primary_path = timeseries_dir / f"{subject}_primary.npy"
        filtered_path = timeseries_dir / f"{subject}_bandpass.npy"
        np.save(primary_path, signal)
        # A deterministic smoothing surrogate is sufficient for interface QA.
        filtered = np.vstack([signal[0], (signal[1:] + signal[:-1]) / 2.0])
        np.save(filtered_path, filtered)
        manifest_rows.append(
            {
                "subject_id": subject,
                "label": label,
                "site": site,
                "rsfmri_ts_path": str(primary_path),
                "rsfmri_bandpass_path": str(filtered_path),
                "tr_seconds": 3.0,
                "mean_fd": 0.08 + 0.005 * (index % 5),
                "censoring_fraction": 0.01 * (index % 4),
                "median_std_dvars": 0.9 + 0.02 * (index % 3),
            }
        )
    manifest_path = root / "synthetic_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    t1_rows = []
    for subject, label in zip(subjects, labels):
        row = {
            "subject_id": subject,
            "label": label,
            "joint_variation_coefficient": float(rng.uniform(0.2, 0.6)),
            "entropy_focus": float(rng.uniform(0.3, 0.8)),
            "segmentation_outlier_fraction": float(rng.uniform(0.0, 0.1)),
        }
        shift = {"CU": 0.0, "MCI": 0.15, "AD": 0.30}[label]
        row.update({f"t1_feature_{j:03d}": float(rng.normal(shift, 1.0)) for j in range(18)})
        t1_rows.append(row)
    t1_path = root / "synthetic_t1.csv"
    pd.DataFrame(t1_rows).to_csv(t1_path, index=False)

    # Exact Schaefer-100 FMBD contract: vec(A), alpha, 24 MF-DFA values, 2 errors.
    fmbd = rng.normal(0.0, 0.15, size=(len(subjects), 10_126))
    fmbd[:, 10_000:10_100] = rng.uniform(0.1, 0.9, size=(len(subjects), 100))
    fmbd[:, -2:] = rng.uniform(0.01, 0.2, size=(len(subjects), 2))
    fmbd_path = root / "synthetic_precomputed_fmbd.npy"
    np.save(fmbd_path, fmbd)
    order_path = root / "synthetic_subject_order.json"
    order_path.write_text(json.dumps(subjects, indent=2), encoding="utf-8")
    return manifest_path, t1_path, fmbd_path, order_path


def _verify_outputs(output_dir: Path) -> None:
    summary_path = output_dir / "metrics_summary.csv"
    metadata_path = output_dir / "run_metadata.json"
    if not summary_path.exists() or not metadata_path.exists():
        raise RuntimeError("The formal entry point did not create its required summary files")
    summary = pd.read_csv(summary_path)
    if len(summary) != EXPECTED_METHODS:
        raise RuntimeError(f"Expected {EXPECTED_METHODS} methods, observed {len(summary)}")
    if not np.isfinite(summary[["balanced_accuracy", "f1", "auroc"]].to_numpy()).all():
        raise RuntimeError("The metric summary contains a non-finite value")

    method_dirs = list((output_dir / "methods").glob("*/locked_oof_predictions.csv"))
    if len(method_dirs) != EXPECTED_METHODS:
        raise RuntimeError("One or more method-level OOF prediction files are missing")
    for path in method_dirs:
        frame = pd.read_csv(path)
        if len(frame) != 18 or frame["subject_id"].nunique() != 18:
            raise RuntimeError(f"OOF coverage failure in {path}")
        probability_columns = [column for column in frame if column.startswith("probability_")]
        probability = frame[probability_columns].to_numpy(dtype=float)
        if not np.isfinite(probability).all() or not np.allclose(probability.sum(axis=1), 1.0):
            raise RuntimeError(f"Invalid OOF probabilities in {path}")

    full_dir = output_dir / "methods" / "Full_FMBD"
    required_attributions = [
        "locked_oof_signed_class_linear_shap_fmri.npy",
        "locked_oof_signed_class_linear_shap_t1.npy",
        "feature_attribution_summary.csv",
    ]
    missing = [name for name in required_attributions if not (full_dir / name).exists()]
    if missing:
        raise RuntimeError(f"Full FMBD attribution export is incomplete: {missing}")

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("mode") != "rehearsal" or metadata.get("status") != "completed":
        raise RuntimeError("Smoke-test run metadata was not marked as completed rehearsal")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", type=Path, default=None, help="Keep generated QA files here")
    args = parser.parse_args()

    temporary = None
    if args.keep is None:
        temporary = tempfile.TemporaryDirectory(prefix="fmbd_submission_smoke_")
        work_dir = Path(temporary.name)
    else:
        work_dir = args.keep.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

    manifest, t1, fmbd, order = _make_inputs(work_dir)
    output_dir = work_dir / "outputs"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_fmbd_paper_experiment.py"),
        "--manifest_csv", str(manifest),
        "--t1_csv", str(t1),
        "--out_dir", str(output_dir),
        "--precomputed_fmbd_npy", str(fmbd),
        "--precomputed_fmbd_subject_order", str(order),
        "--rehearsal",
        "--outer_folds", "3",
        "--inner_folds", "2",
        "--bootstrap", "20",
        "--n_jobs", "1",
        "--tr", "3.0",
    ]
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    _verify_outputs(output_dir)
    print("PASS: anonymous end-to-end FMBD submission smoke test")
    print(f"Verified {EXPECTED_METHODS} method outputs and one OOF prediction per participant")
    if args.keep is not None:
        print(f"QA artifacts retained at: {work_dir}")
    if temporary is not None:
        temporary.cleanup()


if __name__ == "__main__":
    main()
