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

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from examples.generate_synthetic_cohort import write_synthetic_cohort


def _write_precomputed_features(
    root: Path, subjects: list[str], rng: np.random.Generator
) -> tuple[Path, Path]:
    # Exact Schaefer-100 FMBD contract: vec(A), alpha, 24 MF-DFA values, 2 errors.
    fmbd = rng.normal(0.0, 0.15, size=(len(subjects), 10_126))
    fmbd[:, 10_000:10_100] = rng.uniform(0.1, 0.9, size=(len(subjects), 100))
    fmbd[:, -2:] = rng.uniform(0.01, 0.2, size=(len(subjects), 2))
    fmbd_path = root / "synthetic_precomputed_fmbd.npy"
    np.save(fmbd_path, fmbd)
    order_path = root / "synthetic_subject_order.json"
    order_path.write_text(json.dumps(subjects, indent=2), encoding="utf-8")
    return fmbd_path, order_path


def _verify_outputs(output_dir: Path, *, extract_features: bool) -> None:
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

    features = output_dir / "feature_matrices"
    contract = json.loads((features / "feature_cache_contract.json").read_text(encoding="utf-8"))
    if (contract["precomputed_fmbd_sha256"] is None) != extract_features:
        raise RuntimeError("The runner used the wrong FMBD input mode")
    feature_matrix = np.load(features / "fmbd.npy")
    if feature_matrix.shape != (18, 10_126) or not np.isfinite(feature_matrix).all():
        raise RuntimeError("Expected a finite 18 by 10,126 FMBD feature matrix")


def main() -> None:
    parser = argparse.ArgumentParser(description="Check the FMBD pipeline on synthetic data")
    parser.add_argument(
        "--extract-features",
        action="store_true",
        help="Extract FMBD features from generated ROI signals rather than using a fixture",
    )
    parser.add_argument("--keep", type=Path, default=None, help="Keep generated QA files here")
    args = parser.parse_args()

    temporary = None
    if args.keep is None:
        temporary = tempfile.TemporaryDirectory(prefix="fmbd_submission_smoke_")
        work_dir = Path(temporary.name)
    else:
        work_dir = args.keep.resolve()
        work_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(2027)
    manifest, t1, subjects = write_synthetic_cohort(work_dir, rng)
    output_dir = work_dir / "outputs"
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "run_fmbd_paper_experiment.py"),
        "--manifest_csv", str(manifest),
        "--t1_csv", str(t1),
        "--out_dir", str(output_dir),
        "--rehearsal",
        "--outer_folds", "3",
        "--inner_folds", "2",
        "--bootstrap", "20",
        "--n_jobs", "1",
        "--tr", "3.0",
    ]
    if not args.extract_features:
        fmbd, order = _write_precomputed_features(work_dir, subjects, rng)
        command.extend([
            "--precomputed_fmbd_npy", str(fmbd),
            "--precomputed_fmbd_subject_order", str(order),
        ])
    completed = subprocess.run(command, cwd=PROJECT_ROOT, check=False)
    if completed.returncode != 0:
        raise SystemExit(completed.returncode)
    _verify_outputs(output_dir, extract_features=args.extract_features)
    mode = "extracted from synthetic ROI signals" if args.extract_features else "precomputed synthetic fixture"
    print(f"PASS: FMBD smoke test ({mode})")
    print(f"Verified {EXPECTED_METHODS} method outputs and one OOF prediction per participant")
    if args.keep is not None:
        print(f"QA artifacts retained at: {work_dir}")
    if temporary is not None:
        temporary.cleanup()


if __name__ == "__main__":
    main()
