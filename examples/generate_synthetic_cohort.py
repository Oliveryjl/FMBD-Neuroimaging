"""Generate a small, artificial FMBD cohort for local software checks."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def write_synthetic_cohort(
    root: Path, rng: np.random.Generator
) -> tuple[Path, Path, list[str]]:
    """Write generated signals and paired T1 rows using the runner schema."""
    root = root.resolve()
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

    return manifest_path, t1_path, subjects


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out_dir", type=Path, help="A new output directory")
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()

    if args.out_dir.exists():
        parser.error("out_dir already exists; choose a new directory")
    args.out_dir.mkdir(parents=True, exist_ok=False)
    manifest, t1, subjects = write_synthetic_cohort(
        args.out_dir, np.random.default_rng(args.seed)
    )
    print(f"Generated {len(subjects)} synthetic participant records")
    print(f"ROI manifest: {manifest}")
    print(f"T1 table: {t1}")


if __name__ == "__main__":
    main()
