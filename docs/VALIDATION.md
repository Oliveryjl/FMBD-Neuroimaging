# Software validation

Verified on Windows with Python 3.12.1 and the dependency versions in [requirements.txt](../requirements.txt).

| Check | Result |
| --- | --- |
| Generated-signal feature extraction | 80 time points across six regions produced 68 features: 36 couplings, six memory orders, 24 multifractal features, and two residual summaries |
| Unit suite | 12 tests passed, including feature dimensions, sparse-input solver equivalence, cache invalidation, fold isolation and fusion |
| Synthetic evaluation with a precomputed fixture | 16 method outputs, each with one normalized out-of-fold probability vector per generated participant, plus attribution outputs |
| End-to-end extraction and evaluation | 18 generated 100-region signals produced a finite 18 × 10,126 FMBD matrix. The same 16 method outputs passed the probability and attribution checks. |

```bash
python -m examples.extract_synthetic_features
python -m unittest discover -s tests -v
python scripts/run_submission_smoke_test.py
python scripts/run_submission_smoke_test.py --extract-features
python scripts/verify_repository.py
```

The first command runs the feature extractor on one generated signal. The default smoke test exercises evaluation with a precomputed synthetic fixture. The extraction mode runs the public feature extractor first, then applies the same evaluation. GitHub Actions runs the default checks. The full extraction check is available as a local command. Clinical performance requires the authorized cohorts and protocol.
