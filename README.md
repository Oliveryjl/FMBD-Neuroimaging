# FMBD Neuroimaging

**Fractional and multifractal brain dynamics for multimodal Alzheimer's disease research**

[中文简介](README.zh-CN.md) · [Methods and inputs](docs/METHOD.md) · [Validation](docs/VALIDATION.md) · [Data and scope](DATA_NOTICE.md)

FMBD studies how the temporal structure of resting-state fMRI complements T1 morphometry for Alzheimer's disease staging and mild cognitive impairment conversion research. This repository contains the Python implementation for extracting FMBD features, combining the two modalities, and evaluating predictions with nested subject-level cross-validation.

[![FMBD architecture showing functional and structural pathways, fusion, and prediction tasks](docs/figures/fmbd-architecture.png)](docs/figures/fmbd-architecture.png)

*FMBD architecture. The functional pathway models regional memory, directed coupling, and multifractal scaling. The structural pathway supplies T1 morphometry. Both feed feature-level or decision-level fusion. [Figure credits](docs/FIGURE_CREDITS.md).*

| What to explore | Where to start |
| --- | --- |
| Regional long memory and predictive coupling | [Fractional dynamics](src/fractional_dynamics.py) |
| Scale-dependent signal fluctuations | [Multifractal analysis](src/multifractal.py) |
| Feature assembly and conventional fMRI baselines | [Feature extraction](src/fmri_features.py) |
| Fusion based on measurement quality and predictive entropy | [Fusion](src/fusion.py) |
| Fold isolation and paired comparisons | [Evaluation](src/paper_evaluation.py) |

## Try it with generated signals

Download the repository with **Code → Download ZIP**, extract it, and open a terminal in the folder containing this README. Create and activate a Python 3.12 virtual environment, then run:

```bash
python -m pip install -r requirements.txt
python -m examples.extract_synthetic_features
```

The demo fits FMBD to one generated signal with 80 time points and six regions, then prints the 68-feature vector's size and component counts. No data download is needed.

## Check the evaluation pipeline

[![Nested subject-level evaluation showing eligibility checks, outer test folds, inner model selection, and out-of-fold predictions](docs/figures/nested-evaluation.png)](docs/figures/nested-evaluation.png)

*Study protocol. The inner folds select the model using outer-training data. The locked refit is applied to the held-out fold, yielding one out-of-fold prediction per participant.*

```bash
python -m unittest discover -s tests -v
python scripts/run_submission_smoke_test.py
```

The software test exercises nested evaluation and output checks on 18 generated participants using precomputed synthetic FMBD features. The small extraction demo above runs the actual feature extractor. Both examples demonstrate software behavior with synthetic inputs. The formal runner in [scripts/](scripts/) expects authorized, prepared derivatives. The [input examples](examples/README.md) describe the expected tables.

The [data notice](DATA_NOTICE.md) describes the repository scope. FMBD is research software. A reusable software license and formal paper citation are pending a maintainer decision.
