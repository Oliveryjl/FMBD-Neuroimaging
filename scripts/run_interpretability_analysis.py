#!/usr/bin/env python
from __future__ import annotations

"""Aggregate FMBD attributions and compute adjusted clinical associations."""

import argparse
from pathlib import Path
import sys

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.interpretability import aggregate_feature_importance, partial_spearman_table


def _columns(value: str) -> list[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=Path, required=True)
    parser.add_argument("--attribution_csv", type=Path)
    parser.add_argument("--feature_mapping_csv", type=Path)
    parser.add_argument("--clinical_csv", type=Path)
    parser.add_argument("--markers", default="")
    parser.add_argument("--outcomes", default="MMSE,ADAS_Cog,CDR_SB")
    parser.add_argument("--covariates", default="age,sex,education,site")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    produced = 0
    if args.attribution_csv is not None or args.feature_mapping_csv is not None:
        if args.attribution_csv is None or args.feature_mapping_csv is None:
            raise ValueError("Attribution aggregation requires both CSV inputs")
        grouped = aggregate_feature_importance(
            pd.read_csv(args.attribution_csv),
            pd.read_csv(args.feature_mapping_csv),
        )
        grouped.to_csv(args.out_dir / "network_attribution_summary.csv", index=False)
        produced += 1

    if args.clinical_csv is not None:
        markers = _columns(args.markers)
        if not markers:
            raise ValueError("Clinical analysis requires --markers")
        associations = partial_spearman_table(
            pd.read_csv(args.clinical_csv),
            markers=markers,
            outcomes=_columns(args.outcomes),
            covariates=_columns(args.covariates),
        )
        associations.to_csv(args.out_dir / "clinical_partial_spearman.csv", index=False)
        produced += 1

    if produced == 0:
        raise ValueError("Provide attribution/mapping inputs, a clinical table, or both")
    print(f"Wrote {produced} interpretability output table(s) to {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
