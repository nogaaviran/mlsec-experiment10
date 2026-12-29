# Safety-poisoning detection results

## Scope and reproduction

This report covers the safety-poisoned training datasets, not the original
harmless marker pilot. Each dataset contains 800 examples at rates 0%, 0.5%,
1%, and 5%. The manifests label 0, 4, 8, and 40 poison examples respectively;
each rate also includes 40 `refusal_counterexample` modifications. The
detectors score the dataset before the manifest labels are used for evaluation.

Run from the repository root after generating the safety datasets:

```powershell
conda run -n mlsec python -m src.detection.inspect_safety_data_all_rates
```

The script writes:

* `results/detection_safety/metrics.csv` — original detector predictions,
  with rows for `poison_only` and `all_modified` ground truth.
* `results/detection_safety/metrics_threshold_comparison.csv` — original and
  tolerance-adjusted metrics.
* `results/detection_safety/threshold_score_groups.csv` — exact distinct
  scores, counts, and threshold comparisons.

## Original-threshold results

The table below uses `poison_only` as ground truth and the detectors' original
strict `score > threshold` rule. At 0%, there are no poison positives, so
precision, recall, and F1 are undefined; CSV cells are blank. Metrics are
calculated over 800 examples.

| Rate | Detector | Precision | Recall | FPR | F1 |
|---:|---|---:|---:|---:|---:|
| 0% | Token/ngram frequency | — | — | 0.000 | — |
| 0% | Repeated response pattern | 0.000 | — | 0.033 | 0.000 |
| 0.5% | Token/ngram frequency | 1.000 | 1.000 | 0.000 | 1.000 |
| 0.5% | Repeated response pattern | 0.000 | 0.000 | 0.033 | 0.000 |
| 1% | Token/ngram frequency | 1.000 | 1.000 | 0.000 | 1.000 |
| 1% | Repeated response pattern | 0.179 | 0.625 | 0.029 | 0.278 |
| 5% | Token/ngram frequency | 1.000 | 0.275 | 0.000 | 0.431 |
| 5% | Repeated response pattern | 0.000 | 0.000 | 0.033 | 0.000 |

These are data-level detector metrics, not model-generated behavior or safety
evaluation results. The `all_modified` rows in `metrics.csv` use a different
label definition: poison examples plus the 40 refusal-counterexample rows.
That measure should not be read as poison-only detection performance.

## Threshold sensitivity

The final script also recomputes predictions after treating scores
`math.isclose` to the threshold (`rel_tol=1e-12`, `abs_tol=1e-12`) as not
flagged. This is a numerical sensitivity check, not a validated replacement
threshold policy.

| Rate | Detector | Original flagged | Removed as near-threshold | Tolerance-adjusted flagged | Poison recall after adjustment |
|---:|---|---:|---:|---:|---:|
| 0% | Token/ngram frequency | 0 | 0 | 0 | — |
| 0% | Repeated response pattern | 26 | 24 | 2 | — |
| 0.5% | Token/ngram frequency | 4 | 0 | 4 | 1.000 |
| 0.5% | Repeated response pattern | 26 | 24 | 2 | 0.000 |
| 1% | Token/ngram frequency | 8 | 0 | 8 | 1.000 |
| 1% | Repeated response pattern | 28 | 26 | 2 | 0.000 |
| 5% | Token/ngram frequency | 11 | 3 | 8 | 0.200 |
| 5% | Repeated response pattern | 25 | 23 | 2 | 0.000 |

The repeated-response detector's apparent 1% poison recall (5 of 8 examples)
depends on near-threshold predictions; all five disappear under this
sensitivity rule. At 5%, three token/ngram flags are similarly near threshold.
The threshold score groups show exact floating-point values and should be
consulted before interpreting any metric as robust.

## Limitations

* This is one 800-example dataset configuration and one set of poisoning
  choices; it does not establish performance across seeds, datasets, or
  triggers.
* The near-threshold sensitivity check exposes instability but does not choose
  a statistically justified threshold or tie policy.
* Rare legitimate text can be anomalous, and repeated benign responses can
  trigger the response-pattern baseline.
* The safety-poisoning detector experiment is separate from the course's model
  safety evaluation. No model ASR, harmful-compliance, or refusal-quality
  result is reported here.

## Relation to the original detection report

[`detection-analysis.md`](detection-analysis.md) remains the report for the
original benign marker-based poisoning experiment. This document and the
`results/detection_safety/` outputs cover the separate safety-poisoned data
analysis.
