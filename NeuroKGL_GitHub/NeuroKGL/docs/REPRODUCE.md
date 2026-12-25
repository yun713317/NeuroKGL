# Reproducing NeuroKGL

[Overview](../README.md) · [Clinical dictionary](../config/fields.csv) · [Frozen configuration](../config/six_models.json)

## Levels of reproduction

| Command | Inputs | What it checks |
|---|---|---|
| `python verify.py` | Public CSV and JSON files | Consistency of the aggregates with reported results |
| `python run.py --demo` | Deterministic synthetic records | Eight variants of the adjacent classifiers across five folds |
| `python -m unittest discover -s tests -v` | Public weights and synthetic records | Cached scores, fold isolation, inverse probability mapping and clinical stacking |
| `python run.py --input ... --checkpoint ...` | Authorized clinical data, regional measurements and local TabICLv2 weights | Full clinical and regional fusion on the supplied folds |

Run commands at the root of the extracted repository. Python 3.11 or 3.12 is recommended for installing the optional dependencies. The original clinical experiments used scikit-learn 1.6.1, NumPy 2.1.3 and pandas 2.2.3. This release adapts the core functions to a portable input schema. Historical scripts depended on private files. Exact study reproduction requires the original authorized data, row order, split mapping and checkpoints. The public tables support independent arithmetic checks without those inputs.

## Local evaluation

Keep study files outside the repository. Use one row per person from the development set, with the 53 clinical columns from [features.json](../config/features.json) and the additional columns below. Never include identifiers as model features.

| Column | Encoding |
|---|---|
| label | 0 for CN, 1 for MCI, 2 for AD |
| fold | Fixed outer fold numbered 1 through 5 |
| group | 1 if nonzero MRI intensity P99 exceeds 1.01 before scaling, otherwise 0 |
| roi0 to roi6 | Seven normalized regional means, in order of hippocampus, temporal, frontal, parietal, periventricular, cortical and white matter regions |

The clinical input uses the course encodings. Invalid and negative values become missing. Use the original column order and do not pre-impute measurements globally. The caller must establish subject alignment and non-overlap. The MRI helper `neurokgl.roi.extract(image, hospa, hocpa)` expects aligned NIfTI inputs and returns the seven means and intensity group. It does not perform registration. The masks are documented in Appendix A of the [experiment records](NeuroKGL_Experiments.pdf).

The study split used stratified seeds 32 and 30 for the test and validation partitions, followed by five training folds with seed 2026. Training, validation and test sizes were 535, 134 and 168 respectively. The command below evaluates the supplied development folds and prints aggregate scores only. It does not fit a final deployment checkpoint.

```bash
python -m pip install -r requirements-full.txt
python run.py --input ../local/train.csv --checkpoint ../local/tabicl-classifier-v2-20260212.ckpt --seed 11
```

Repeat for seeds 23, 37, 51 and 67. Use the mean of each seed's pooled out-of-fold metrics. Treating the folds or runs as independent cohorts would inflate the sample size. Reported baselines in the CSV files are historical comparison results. Use the upstream [course repository](https://github.com/GoqiTea018/DemRKG-model/tree/fd708f00b167364ca93dcee1157e881b828c7293/clinicalKG) for the original transformer networks.

## Graph reconstruction

[paths.csv](../knowledge/paths.csv) stores public endpoint names, bridges, degrees and cosine similarities. The main runtime uses this cache. To recompute path similarities, supply the original PrimeKG CSV and a local all-MiniLM-L6-v2 directory.

```bash
python -m neurokgl.build_paths ../local/kg.csv ../local/all-MiniLM-L6-v2 ../local/rebuilt.csv
```

Pass the rebuilt file as the first argument of `neurokgl.graph.build` to compare weights. The archived graph uses 12 phenotype positions, including an inactive row for activities of daily living. For each supported pair, take the largest exponentiated standardized cosine divided by the square root of the disease degree. Normalize each nonempty row. The inactive row contributes zero.

The evidence variant uses [evidence.json](../knowledge/evidence.json). Each entry includes the selected bridge, publication identifiers, support grades and cached two-letter model output where available. A and H are weighted 2, B and M are weighted 1, C and L are weighted 0.5. The geometric mean is capped at one for groups without supporting evidence. Missing citations leave the original structural score unchanged. For an optional rerun with local quotations, add a text field to each source record in memory, and call `neurokgl.evidence.grade(record, model, tokenizer)` with Qwen2.5-1.5B-Instruct. The original revision was 989aa7980e4cf806f80c7fef2b1adb7bc71aa306. Only public path and literature text should enter this step.

## Result keys

| Version | Method | Meaning |
|---|---|---|
| V11 | PrimeKGL, DemRKGL | Original course networks retrained on shared folds |
| V10 | Clinic | Clinical ensemble |
| V10 | 00, A, B, AB | Direct MRI, individual weighting alone, uniform interactions, complete NeuroKGL |
| V10 | NoText | Graph-only scoring, called Graph in the portable implementation |
| V13B | GT | Graph structure combined with endpoint similarity |
| V14 | V14 | Evidence-gated fusion experiment |
| V15 | Full53 to Reduced39 | Six field conditions across seven branches |
| V16 | RAG | NeuroKGL-RAG |

Filter [seeds.csv](../results/seeds.csv) by version, method, setting and seed. Fractions in metric tables are on a 0–1 scale. Differences marked pp are percentage points. The comparison table includes one historical MRI-only result without a seed count. The verifier skips that row. DAFT and HyperFusion used single-seed adaptations.

[Paired tests](../results/paired_tests.csv) contains three distinct correction families. Holm correction is applied separately to 66 system comparisons, eight missing-field hypotheses and twelve evidence contrasts. Confidence intervals are pointwise. Recomputing resampling intervals or patient-level exchanges requires restricted predictions. The public verifier checks adjusted values against the stored raw p-values.
