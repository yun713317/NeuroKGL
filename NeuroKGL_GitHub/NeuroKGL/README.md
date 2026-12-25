# NeuroKGL

**Knowledge-guided classification of cognitive status from clinical observations and structural brain MRI**

[中文说明](README.zh-CN.md) · [Research report](docs/NeuroKGL.pdf) · [Experiment records](docs/NeuroKGL_Experiments.pdf) · [Reproduction guide](docs/REPRODUCE.md) · [Results](results/comparison.csv)

NeuroKGL asks which MRI regions should receive more weight for a given clinical presentation. It retrieves links between observed phenotypes and imaging terms in PrimeKG, then uses the resulting regional weights to distinguish cognitively normal participants (CN), mild cognitive impairment (MCI) and Alzheimer’s disease (AD) at the time of assessment.

![NeuroKGL architecture. Phenotype-guided retrieval weights seven regional MRI signals. Agreement and disagreement features inform two adjacent classification boundaries.](assets/NeuroKGL.svg)

## Main finding

Of the 97 AD participants in the development cohort, NeuroKGL correctly classified **74.8 on average**, compared with 59.2 for PrimeKGL and 57.0 for DemRKGL. The main change was fewer AD cases classified as MCI. AD precision was 66.43%, compared with 65.44% and 66.37% for the two baselines.

| Model | Accuracy | Macro F1 | Macro AUC | AD recall | MCI recall |
|:--|--:|--:|--:|--:|--:|
| PrimeKGL | 79.81% | 76.92% | 90.70% | 61.03% | 84.47% |
| DemRKGL | 79.66% | 76.52% | 90.62% | 58.76% | 84.34% |
| Clinical ensemble | 82.50% | 81.06% | **94.07%** | **77.73%** | 81.84% |
| Uniform regional weighting | 82.24% | 80.70% | 94.03% | 76.08% | 81.58% |
| NeuroKGL-RAG | 82.50% | 81.04% | 94.01% | 77.32% | 81.64% |
| **NeuroKGL** | **82.69%** | **81.21%** | 94.03% | 77.11% | 81.78% |

Results are five-seed means on 535 development participants. We pooled predictions across the same five subject-level folds before scoring each seed. The 134-person validation split was used in earlier development. The reserved 168-person internal test set has no reported result.

![AD recall across 97 participants. Fractional dots reflect the mean across seeds.](assets/ad-recall.png)

The AD recall gains of **16.08 and 18.35 percentage points** both passed Holm correction. MCI recall decreased by 2.70 and 2.57 points. Macro F1 improved by 4.29 and 4.69 points over the two course baselines, with adjusted p-values of 0.0872 and 0.0592. The margin over the clinical ensemble was 0.147 points. These comparisons separate the overall system improvement from the smaller effect of adding knowledge and imaging to the clinical model.

[Paired tests](results/paired_tests.csv) · [Confusion counts](results/confusion.csv) · [Seed stability](assets/seed-stability.png) · [Feature removal](results/robustness.csv)

## Method

1. **Select regions from symptoms.** A disease node shared by a clinical phenotype and an imaging term creates a candidate path. Score each path with frozen MiniLM embeddings and a penalty on highly connected bridge nodes. Keep the strongest path per endpoint pair. This reduces 509 paths through 186 bridges to 61 supported pairs.
2. **Preserve agreement and disagreement.** Each participant activates rows of the phenotype–region matrix. The model uses weighted regional signal, a cross-modal product and an absolute difference. Two regularized classifiers learn the CN–MCI and MCI–AD boundaries.
3. **Combine predictions.** Average adjacent log odds from the two-boundary classifier, a cross-fitted clinical ensemble and a class-adjusted TabICLv2 predictor.

![Module details and the alternative evidence-scoring branch](assets/NeuroKGL2.svg)

**NeuroKGL-RAG** is a separate scoring variant. A local Qwen model graded 38 published excerpts for 27 connected endpoint pairs. Three raw scores rose. Compared with graph-only scoring, 146 feature vectors changed, with no change in predicted classes. The main model uses full-path MiniLM scoring.

## Quick start

Run this command from the repository root with Python 3.10 or later. It uses only the standard library and makes no network calls.

```bash
python verify.py
```

The verifier recomputes accuracy, macro F1 and class recall from 578 aggregate confusion matrices. It also checks the reported seed means, standard deviations, Holm adjustments and retrieval totals. The AUC check uses stored per-seed scores. Individual probabilities are excluded.

To exercise the regional classifiers with synthetic inputs and run the tests, use a fresh Python environment.

```bash
python -m pip install -r requirements.txt
python run.py --demo
python -m unittest discover -s tests -v
```

The demo is an offline functional check. To evaluate the full model on authorized local inputs, follow the [reproduction guide](docs/REPRODUCE.md).

## Repository guide

| Directory | Contents |
|---|---|
| [neurokgl](neurokgl) | Graph scoring, clinical stack, MRI extraction, feature fusion and classifiers |
| [knowledge](knowledge) | Path-level cosine scores, regional weights, publication identifiers and evidence grades |
| [results](results) | Aggregate comparisons, ablation studies, class counts, field-removal experiments, statistical tests and runtime records |
| [config](config) | Feature order, clinical dictionary and frozen experiment settings |
| [docs](docs) | Anonymized Chinese report, experimental appendix and reproduction instructions |
| [assets](assets) | Editable SVG diagrams and result figures |

## Sources and scope

This research project uses a course-prepared subset of [ADNI](https://adni.loni.usc.edu/), [PrimeKG](https://doi.org/10.7910/DVN/IXA7BM) and the [PrimeKGL and DemRKGL course implementations](https://github.com/GoqiTea018/DemRKG-model/tree/fd708f00b167364ca93dcee1157e881b828c7293/clinicalKG). Related models include [MiniLM](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), [TabICLv2](https://github.com/soda-inria/tabicl) and [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct). See the research report for bibliographic references.

The repository contains a portable implementation of the principal methods and aggregate research records. Access to participant data, atlases and pretrained models is separate. The original data and model providers retain their respective terms. This study evaluates classification within a development cohort. Clinical use and external generalization have not been evaluated.
