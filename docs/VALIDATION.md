# Software validation

Verified on Windows with Python 3.12.1 and the dependency versions in [requirements.txt](../requirements.txt).

| Check | Result |
| --- | --- |
| Generated-signal feature extraction | 80 time points across six regions produced 68 features: 36 couplings, six memory orders, 24 multifractal features, and two residual summaries |
| Unit suite | 12 tests passed, including feature dimensions, sparse-input solver equivalence, cache invalidation, fold isolation and fusion |
| End-to-end synthetic evaluation | 16 method outputs, each with one normalized out-of-fold probability vector per generated participant, plus attribution outputs |

```bash
python -m examples.extract_synthetic_features
python -m unittest discover -s tests -v
python scripts/run_submission_smoke_test.py
python scripts/verify_repository.py
```

The first command runs the feature extractor on one generated signal. The end-to-end check uses 18 synthetic participants and precomputed, generated FMBD feature rows to exercise evaluation. These checks cover software behavior and output contracts. Clinical performance requires the authorized cohorts and protocol.
