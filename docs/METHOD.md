# Method and inputs

1. **Represent resting-state fMRI.** The [fractional model](../src/fractional_dynamics.py) estimates regional memory orders, directed predictive couplings, and sparse latent inputs. The [multifractal module](../src/multifractal.py) summarizes how signal fluctuations scale. The [feature extractor](../src/fmri_features.py) combines the flattened coupling matrix, regional memory orders, 24 scaling descriptors, and two residual summaries. With 100 parcels this gives 10,126 values per participant.
2. **Combine modalities.** Numeric T1 morphometry provides a second view. The [fusion module](../src/fusion.py) includes feature concatenation and late fusion that weights probability vectors using training-derived image quality and predictive entropy.
3. **Evaluate by subject.** The [evaluation module](../src/paper_evaluation.py) keeps preprocessing, feature selection, and tuning inside the training folds. It collects one out-of-fold prediction per participant, supports paired AUROC comparisons and held-site evaluation, and exports attribution information.

## Run with authorized derivatives

See the [example schemas](../examples/README.md) and the options exposed by the formal runner:

```bash
python scripts/run_fmbd_paper_experiment.py --help
```

For the study protocol, prepare paired rows with a matching subject order, labels, QC fields and sites, plus numeric ROI arrays and T1 features. Formal mode validates the input contract, including the expected class counts and feature dimensions. The [synthetic test](../scripts/run_submission_smoke_test.py) shows an end-to-end invocation in rehearsal mode.

The source covers the FMBD feature, fusion, and evaluation pipeline. The formal runner can also evaluate supplied numeric comparison embeddings. Preparing clinical derivatives and training external foundation models require separate inputs and tooling.
