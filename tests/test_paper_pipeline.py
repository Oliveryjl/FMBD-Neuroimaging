from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from src.baselines import (
    alff_falff_features,
    hurst_features,
    roi_signal_summary_features,
)
from scripts.run_fmbd_paper_experiment import (
    FEATURE_CACHE_MATRICES,
    LARGE_ATTRIBUTION_KEYS,
    _feature_cache_contract,
    _load_feature_cache,
    _release_persisted_attributions,
    _save_feature_cache,
    _subject_tr_values,
)
from src.fractional_dynamics import lasso_admm, lasso_admm_batch, select_B_from_A
from src.fusion import nested_quality_entropy_fusion, training_quantile_quality
from src.fmri_features import extract_cohort_fmri_features, fractional_multifractal_features
from src.interpretability import (
    aggregate_feature_importance,
    benjamini_hochberg,
    partial_spearman_table,
    top_k_jaccard,
)
from src.paper_evaluation import (
    make_outer_splits,
    nested_oof_predict,
    validate_outer_splits,
)


class PaperPipelineTests(unittest.TestCase):
    def test_full_fmbd_extraction_dimension(self):
        rng = np.random.default_rng(0)
        X = rng.normal(size=(80, 6))
        vector, meta = fractional_multifractal_features(X, memory=10)
        self.assertEqual(vector.shape, (6 * 6 + 6 + 24 + 2,))
        self.assertEqual(meta["component_sizes"]["A_without_u"], 36)

    def test_regional_baseline_dimensions(self):
        rng = np.random.default_rng(1)
        X = rng.normal(size=(96, 10))
        self.assertEqual(alff_falff_features(X, tr=2.0).shape, (20,))
        self.assertEqual(hurst_features(X).shape, (10,))
        self.assertEqual(roi_signal_summary_features(X).shape, (40,))

    def test_subject_specific_tr_is_used_for_alff(self):
        rng = np.random.default_rng(19)
        signal = rng.normal(size=(120, 4))
        with tempfile.TemporaryDirectory(prefix="fmbd_tr_test_") as directory:
            features, qc = extract_cohort_fmri_features(
                [signal, signal.copy()],
                subject_ids=["S1", "S2"],
                out_dir=directory,
                feature_set="alff_falff",
                tr=[2.0, 3.0],
            )
        self.assertEqual(qc["tr"].tolist(), [2.0, 3.0])
        self.assertFalse(np.allclose(features[0], features[1]))
        self.assertTrue(np.array_equal(_subject_tr_values(2.5, 2), [2.5, 2.5]))
        with self.assertRaisesRegex(ValueError, "match the locked cohort"):
            _subject_tr_values([2.0], 2)

    def test_input_dictionary_retains_valid_columns_and_completes_basis(self):
        A = np.zeros((6, 6), dtype=float)
        A[:, 2] = np.arange(1, 7)
        B = select_B_from_A(A, num_inputs=3, threshold=0.01)
        self.assertEqual(B.shape, (6, 3))
        self.assertEqual(np.linalg.matrix_rank(B), 3)
        self.assertTrue(any(np.allclose(B[:, column], A[:, 2]) for column in range(3)))

    def test_batched_sparse_input_solver_matches_scalar_reference(self):
        rng = np.random.default_rng(17)
        B = rng.normal(size=(12, 5))
        residual = rng.normal(size=(16, 12))
        batched = lasso_admm_batch(B, residual, max_iter=40)
        scalar = np.vstack([lasso_admm(B, row, max_iter=40) for row in residual])
        self.assertTrue(np.allclose(batched, scalar, atol=1e-10, rtol=1e-10))

    def test_feature_cache_contract_rejects_changed_signal(self):
        rng = np.random.default_rng(18)
        primary = [rng.normal(size=(40, 4)), rng.normal(size=(42, 4))]
        filtered = [matrix * 0.9 for matrix in primary]
        subject_ids = ["S1", "S2"]

        def contract(signal):
            return _feature_cache_contract(
                signal,
                filtered,
                subject_ids,
                memory=20,
                tr=3.0,
                window=30,
                step=5,
                precomputed_fmbd_path=None,
                precomputed_order_path=None,
            )

        matrices = {
            name: rng.normal(size=(2, 3)) for name in FEATURE_CACHE_MATRICES
        }
        qc = pd.DataFrame({"subject_id": subject_ids})
        with tempfile.TemporaryDirectory(prefix="fmbd_cache_test_") as directory:
            cache_dir = Path(directory)
            exact_contract = contract(primary)
            _save_feature_cache(
                cache_dir,
                matrices,
                subject_ids,
                ["f1", "f2", "f3"],
                qc,
                exact_contract,
            )
            self.assertIsNotNone(
                _load_feature_cache(cache_dir, subject_ids, exact_contract)
            )

            changed = [matrix.copy() for matrix in primary]
            changed[0][0, 0] += 1e-3
            self.assertIsNone(
                _load_feature_cache(cache_dir, subject_ids, contract(changed))
            )

    def test_persisted_attributions_are_released_after_export(self):
        result = {
            "oof_probability": np.ones((3, 2), dtype=float) / 2.0,
            "metrics": {"balanced_accuracy": 0.5},
        }
        for key in LARGE_ATTRIBUTION_KEYS:
            result[key] = np.ones((3, 2, 4), dtype=float)

        _release_persisted_attributions(result)

        self.assertIn("oof_probability", result)
        self.assertIn("metrics", result)
        self.assertTrue(LARGE_ATTRIBUTION_KEYS.isdisjoint(result))

    def test_nested_oof_is_complete_and_leakage_contained(self):
        rng = np.random.default_rng(2)
        y = np.repeat(["CU", "MCI", "AD"], 12)
        X = rng.normal(size=(len(y), 60))
        X[:, :3] += np.repeat([0.0, 0.8, 1.6], 12)[:, None]
        encoded = np.repeat([0, 1, 2], 12)
        splits = make_outer_splits(encoded, n_splits=3, seed=4)
        result = nested_oof_predict(
            X,
            y,
            outer_splits=splits,
            inner_folds=2,
            n_bootstrap=20,
            n_jobs=1,
            collect_attributions=True,
            class_order=["CU", "MCI", "AD"],
        )
        probability = result["oof_probability"]
        self.assertEqual(probability.shape, (36, 3))
        self.assertTrue(np.isfinite(probability).all())
        self.assertTrue(np.allclose(probability.sum(axis=1), 1.0))
        test_indices = [index for fold in result["folds"] for index in fold["test_indices"]]
        self.assertEqual(sorted(test_indices), list(range(36)))
        self.assertEqual(result["oof_signed_class_attribution"].shape, (36, 3, 60))

    def test_malformed_outer_splits_fail_before_model_fitting(self):
        y = np.repeat([0, 1], 4)
        malformed = [
            (np.asarray([0, 1, 4, 5, 6, 7]), np.asarray([0, 2, 3])),
            (np.asarray([0, 1, 2, 3, 4, 5]), np.asarray([6, 7])),
        ]
        with self.assertRaisesRegex(ValueError, "leaks participants"):
            validate_outer_splits(malformed, y)

    def test_quality_quantiles_use_training_data(self):
        train = np.asarray([[0.0], [1.0], [2.0], [3.0], [4.0]])
        test = np.asarray([[0.0], [4.0], [np.nan]])
        quality = training_quantile_quality(train, test)
        self.assertGreater(quality[0], quality[1])
        self.assertEqual(quality[2], 1.0)

    def test_nested_decision_fusion_produces_one_oof_prediction(self):
        rng = np.random.default_rng(5)
        labels = np.repeat(["sMCI", "pMCI"], 15)
        Xf = rng.normal(size=(30, 40))
        Xs = rng.normal(size=(30, 20))
        Xf[15:, :2] += 0.8
        Xs[15:, :2] += 0.6
        qc = rng.uniform(0.0, 0.4, size=(30, 3))
        splits = make_outer_splits(np.repeat([0, 1], 15), n_splits=3, seed=6)
        result = nested_quality_entropy_fusion(
            Xf,
            Xs,
            labels,
            fmri_qc=qc,
            t1_qc=None,
            outer_splits=splits,
            inner_folds=2,
            n_bootstrap=20,
            n_jobs=1,
            collect_attributions=True,
            class_order=["sMCI", "pMCI"],
        )
        self.assertEqual(result["oof_probability"].shape, (30, 2))
        self.assertTrue(np.isfinite(result["functional_weight"]).all())
        self.assertTrue(np.all((result["functional_weight"] >= 0) & (result["functional_weight"] <= 1)))
        self.assertEqual(result["oof_signed_class_attribution_fmri"].shape, (30, 2, 40))
        self.assertEqual(result["oof_signed_class_attribution_t1"].shape, (30, 2, 20))

    def test_interpretability_statistics_and_grouping(self):
        n = 30
        frame = pd.DataFrame(
            {
                "marker": np.arange(n, dtype=float),
                "outcome": np.arange(n, dtype=float) + 0.01,
                "age": np.tile([60.0, 70.0], n // 2),
                "sex": np.tile(["F", "M"], n // 2),
            }
        )
        result = partial_spearman_table(
            frame,
            markers=["marker"],
            outcomes=["outcome"],
            covariates=["age", "sex"],
        )
        self.assertGreater(result.loc[0, "partial_spearman_rho"], 0.99)
        self.assertLess(result.loc[0, "p_fdr_bh"], 0.001)
        adjusted = benjamini_hochberg([0.01, 0.03, 0.02])
        self.assertTrue(np.all((adjusted >= 0) & (adjusted <= 1)))

        attribution = pd.DataFrame(
            {
                "feature": ["f1", "f2", "f3"],
                "mean_normalized_absolute_shap": [0.2, 0.3, 0.5],
            }
        )
        mapping = pd.DataFrame(
            {"feature": ["f1", "f2", "f3"], "group": ["DMN", "DMN", "LIM"]}
        )
        grouped = aggregate_feature_importance(attribution, mapping)
        self.assertAlmostEqual(grouped["mean_normalized_absolute_shap"].sum(), 1.0)
        self.assertEqual(top_k_jaccard(["a", "b"], ["b", "a"], k=2), 1.0)


if __name__ == "__main__":
    unittest.main()
