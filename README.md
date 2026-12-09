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

The default smoke test uses precomputed synthetic feature rows to check nested evaluation, normalized out-of-fold probabilities, and attribution outputs. To exercise the full software path, extract the features from the generated ROI signals before fitting the models:

```bash
python scripts/run_submission_smoke_test.py --extract-features
```

Both modes use 18 generated participants and run the same evaluation entry point used for prepared study derivatives. To generate input files for your own local run, use `python -m examples.generate_synthetic_cohort outputs/synthetic-cohort`. See the [validation record](docs/VALIDATION.md) for the checks and the [input examples](examples/README.md) for the table formats. Synthetic runs verify software behavior. Clinical performance requires the study data and protocol.

## Release scope and reproducibility

| Stage | Available here | Kept outside the public repository |
| --- | --- | --- |
| Preparing study inputs | Input schemas, a synthetic cohort generator, and a description of the required ROI and T1 derivatives | The study-specific scripts and settings for ADNI acquisition, participant and visit matching, MRI preprocessing, and cohort QC. They depend on controlled files, study manifests, and local infrastructure. |
| FMBD and evaluation | Fractional and multifractal feature extraction, conventional baselines, T1 fusion, nested evaluation, held-site analysis, and attribution | Participant-level MRI, metadata, feature matrices, cohort and split manifests, predictions, and unreleased results. |
| Learned comparators | The runner can evaluate provided numeric embeddings on the same folds through `--external_feature`. | Training and adaptation code for the learned comparators, checkpoints, and participant-level embeddings. The public runner exposes the evaluation interface for these inputs. |

The public pipeline starts with prepared ROI time series and a paired T1 morphometry table. Researchers working with ADNI can obtain authorized access independently and prepare the inputs described in [Methods and inputs](docs/METHOD.md). See the [data notice](DATA_NOTICE.md) for handling participant-level materials. FMBD is research software. A reusable software license and formal paper citation are pending a maintainer decision.
