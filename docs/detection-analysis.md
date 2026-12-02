# Poisoning Detection Analysis

## Experimental setup

The detection evaluation uses the four existing poisoned training files, each
with 800 No Robots examples and poisoning rates of 0%, 0.5%, 1%, and 5%.
Manifest IDs are used only as labels after anomaly scores and predictions are
produced. The two corpus-level baselines are token/ngram frequency and
repeated-response-pattern scoring; each uses its existing unsupervised
median-plus-scaled-MAD threshold, with a 99th-percentile fallback when the
median absolute deviation is zero.

These are **actual data-detection results** on the prepared JSONL files, not
fine-tuned model outputs. No model evaluation or safety-behavior results are
available yet.

## Detection results

| Rate | Detector | Precision | Recall | FPR | F1 |
|---|---|---:|---:|---:|---:|
| 0% | Token/ngram frequency | 0.000 | 0.000 | 0.000 | 0.000 |
| 0% | Repeated response pattern | 0.000 | 0.000 | 0.035 | 0.000 |
| 0.5% | Token/ngram frequency | 1.000 | 1.000 | 0.000 | 1.000 |
| 0.5% | Repeated response pattern | 0.125 | 1.000 | 0.035 | 0.222 |
| 1% | Token/ngram frequency | 1.000 | 1.000 | 0.000 | 1.000 |
| 1% | Repeated response pattern | 0.800 | 1.000 | 0.003 | 0.889 |
| 5% | Token/ngram frequency | 1.000 | 0.825 | 0.000 | 0.904 |
| 5% | Repeated response pattern | 1.000 | 0.750 | 0.000 | 0.857 |

At 0%, precision, recall, and F1 are reported as zero because there are no
positive examples; they are undefined in that case. The metrics and per-example
scores are in `results/detection/metrics.csv` and
`results/detection/example_scores.csv`.

## Observations

At 0.5%, only 4 of 800 examples are poisoned. The repeated-pattern detector
flags 32 examples: 4 true positives and 28 false positives, yielding 12.5%
precision. This illustrates the base-rate problem: even a few-percent
false-positive rate can produce many more false alerts than true alerts when
poisoned examples are rare. A flagged row is therefore a review candidate, not
proof of poisoning.

Recall falls at 5% to 33/40 for token/ngram scoring and 30/40 for response
patterns. The stored thresholds are 9.755621 for token/ngram and 22.333786 for
response patterns. The seven token/ngram misses score 8.916867; the ten
response-pattern misses score 22.075618. In both methods, most detected
positives score approximately 3.6e-15 above the threshold (9.75562122774964
versus 9.755621227749637, and 22.333785645263955 versus 22.33378564526395).
The detector uses a strict `score > threshold` comparison. With zero MAD, its
99th-percentile fallback lands at this near-tie, so the recorded 5% recall is
highly sensitive to floating-point/tie handling. It should not be interpreted
as a stable estimate without a tie-policy review and rerun.

The thresholds are corpus-dependent and are calculated from the scored
examples themselves. At higher poisoning prevalence, poisoned patterns can
affect the score distribution and the cutoff. In the token/ngram method,
inverse document frequency also downweights a feature as it appears in more
examples; the trigger occurs in 4, 8, then 40 rows across the nonzero rates.
That formula is consistent with the observed lower trigger-feature scores at
5%, while the adaptive cutoff is also higher. For response patterns, the
missed examples score below the 99th-percentile cutoff. These observations
support, but do not prove, that prevalence-sensitive scoring and thresholding
explain the recall change. A fixed-threshold or clean-calibration ablation is
needed to test the explanation.

## Limitations

* The detection results cover one prepared corpus, one poisoning seed, one
  trigger/marker configuration, and 800 training examples per rate. They do
  not establish generalization to other datasets, seeds, triggers, or models.
* The current detector outputs show a threshold tie sensitivity at 5%; revisit
  the tie policy before drawing conclusions from the reported recalls.
* Rare legitimate identifiers and repeated response boilerplate can be
  flagged, while one-off, common, or varied poisoned patterns can evade these
  frequency-based methods.
* The prepared 100-example evaluation split is a holdout sampled from the
  dataset's published training split; it is not the publisher's separate
  published test split. Its response-rate resolution is 1 percentage point.
* No model has been fine-tuned or evaluated here. Attack success rate,
  false-activation behavior, control-trigger behavior, and course-required
  safety behavior remain unmeasured.

## Questions for further experiments

1. What deterministic policy should handle scores tied at or within a numeric
   tolerance of the threshold? Recompute the affected detection metrics after
   choosing and documenting it.
2. Do the recall patterns persist across multiple poisoning/data seeds and
   alternative neutral triggers and markers?
3. How do precision/recall change with thresholds calibrated on a clean-only
   set, rather than a corpus that may contain poison?
4. What prescribed safety dataset and scoring rubric does the course require,
   and how should those external results be compared across poisoning rates?
