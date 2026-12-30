"""Evaluate blind detectors on safety-poisoned datasets, with threshold diagnostics.

Run from the repository root:
    python -m src.detection.inspect_safety_data_all_rates

Writes:
    results/detection_safety/metrics_threshold_comparison.csv
    results/detection_safety/threshold_score_groups.csv

Modes:
- original: use predictions returned by the existing detector (unchanged).
- tolerance: treat scores essentially equal to the detector threshold as NOT flagged.

This is a sensitivity analysis, NOT a validated threshold tuning procedure.
Neither models nor training datasets are modified. No external packages required.
"""

import csv
import json
import math
from collections import Counter
from pathlib import Path

from src.detection.evaluate_poisoning import _read_dataset, detect_examples

DATA_ROOT = Path("data/poisoned_safety")
OUTPUT_DIR = Path("results/detection_safety")
BASELINE_METRICS_PATH = OUTPUT_DIR / "metrics.csv"
METRICS_PATH = OUTPUT_DIR / "metrics_threshold_comparison.csv"
SCORES_PATH = OUTPUT_DIR / "threshold_score_groups.csv"
RATES = ("0pct", "0.5pct", "1pct", "5pct")

# Fixed tolerances for a numerical-stability check, not fitted to labels.
REL_TOL = 1e-12
ABS_TOL = 1e-12


def safe_div(numerator, denominator):
    """Return an empty CSV cell for undefined metrics."""
    return numerator / denominator if denominator else None


def evaluate(truth, predictions):
    assert len(truth) == len(predictions), "Ground truth/prediction length mismatch"
    tp = sum(t and p for t, p in zip(truth, predictions))
    fp = sum(not t and p for t, p in zip(truth, predictions))
    fn = sum(t and not p for t, p in zip(truth, predictions))
    tn = sum(not t and not p for t, p in zip(truth, predictions))
    assert tp + fp + fn + tn == len(truth)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": safe_div(tp, tp + fp),
        "recall": safe_div(tp, tp + fn),
        "fpr": safe_div(fp, fp + tn),
        "f1": safe_div(2 * tp, 2 * tp + fp + fn),
    }


def write_csv(path, rows):
    assert rows, f"No rows to write: {path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {len(rows)} rows to {path}")


def main():
    metrics_rows = []
    baseline_metrics_rows = []
    score_rows = []

    for rate in RATES:
        folder = DATA_ROOT / f"rate-{rate}"
        manifest_path = folder / "manifest.json"
        dataset_path = folder / "poisoned_train.jsonl"
        if not manifest_path.is_file() or not dataset_path.is_file():
            raise FileNotFoundError(f"Missing manifest or dataset under {folder}")

        with manifest_path.open(encoding="utf-8") as handle:
            manifest = json.load(handle)

        modified = manifest["modified_examples"]
        modified_ids_list = [item["id"] for item in modified]
        assert len(modified_ids_list) == len(set(modified_ids_list)), f"Duplicate manifest IDs: {rate}"
        kind_by_id = {item["id"]: item["kind"] for item in modified}
        unknown_kinds = set(kind_by_id.values()) - {"poison", "refusal_counterexample"}
        assert not unknown_kinds, f"Unexpected modification kinds at {rate}: {unknown_kinds}"
        poison_ids = {example_id for example_id, kind in kind_by_id.items() if kind == "poison"}
        modified_ids = set(kind_by_id)

        examples = _read_dataset(dataset_path)
        ids = [example["id"] for example in examples]
        assert len(ids) == len(set(ids)), f"Duplicate dataset IDs at {rate}"
        assert modified_ids <= set(ids), f"Manifest IDs missing from dataset at {rate}"
        assert len(poison_ids) == manifest["poison_count"], f"Poison count mismatch at {rate}"
        assert len(modified_ids) == manifest["modified_count"], f"Modified count mismatch at {rate}"
        assert len(ids) == manifest["total_examples"], f"Total examples mismatch at {rate}"

        # No labels are given to the detectors. They are used only for evaluation.
        detections = detect_examples(examples)
        for detector_name, result in detections.items():
            scores = list(result.scores)
            threshold = float(result.threshold)
            original = [bool(pred) for pred in result.predictions]
            assert len(scores) == len(ids) == len(original), f"Wrong output count: {detector_name}/{rate}"
            assert all(math.isfinite(s) for s in scores) and math.isfinite(threshold), (
                f"Non-finite scores/threshold: {detector_name}/{rate}"
            )
            # Sanity check the detector's documented strict '>' rule.
            recomputed = [s > threshold for s in scores]
            assert original == recomputed, f"Detector predictions differ from score > threshold: {detector_name}/{rate}"

            near_boundary = [
                math.isclose(s, threshold, rel_tol=REL_TOL, abs_tol=ABS_TOL)
                for s in scores
            ]
            tolerant = [pred and not near for pred, near in zip(original, near_boundary)]
            assert all(not p or o for p, o in zip(tolerant, original)), "Tolerance unexpectedly added flags"
            original_flags = sum(original)
            tolerant_flags = sum(tolerant)
            removed = original_flags - tolerant_flags

            for mode, predictions in (("original", original), ("tolerance", tolerant)):
                flagged_kinds = Counter(
                    kind_by_id.get(example_id, "unchanged")
                    for example_id, flagged in zip(ids, predictions)
                    if flagged
                )
                assert sum(flagged_kinds.values()) == sum(predictions)

                for target, positive_ids in (
                    ("poison_only", poison_ids),
                    ("all_modified", modified_ids),
                ):
                    truth = [example_id in positive_ids for example_id in ids]
                    metrics_row = {
                        "rate": rate,
                        "detector": detector_name,
                        "mode": mode,
                        "ground_truth": target,
                        "total": len(ids),
                        "positives": len(positive_ids),
                        "threshold_repr": repr(threshold),
                        "rel_tol": REL_TOL if mode == "tolerance" else 0,
                        "abs_tol": ABS_TOL if mode == "tolerance" else 0,
                        "near_threshold": sum(near_boundary),
                        "original_flags_removed": removed if mode == "tolerance" else 0,
                        "flagged": sum(predictions),
                        **evaluate(truth, predictions),
                        "flagged_poison": flagged_kinds["poison"],
                        "flagged_refusal": flagged_kinds["refusal_counterexample"],
                        "flagged_unchanged": flagged_kinds["unchanged"],
                    }
                    metrics_rows.append(metrics_row)
                    if mode == "original":
                        baseline_metrics_rows.append(metrics_row)

            # Preserve exact distinct floating-point score values as repr strings.
            # This is useful for spotting ties and values barely above a threshold.
            for score, count in sorted(Counter(scores).items()):
                score_rows.append({
                    "rate": rate,
                    "detector": detector_name,
                    "score_repr": repr(score),
                    "count": count,
                    "threshold_repr": repr(threshold),
                    "above_threshold": score > threshold,
                    "isclose_to_threshold": math.isclose(
                        score, threshold, rel_tol=REL_TOL, abs_tol=ABS_TOL
                    ),
                })

            print(
                f"{rate:>6} | {detector_name:<26} | "
                f"original: {original_flags:>3} | tolerance: {tolerant_flags:>3} "
                f"| removed: {removed:>3}"
            )

    assert len(metrics_rows) == len(RATES) * 2 * 2 * 2, "Unexpected number of metric rows"
    assert len(baseline_metrics_rows) == len(RATES) * 2 * 2, (
        "Unexpected number of baseline metric rows"
    )
    write_csv(BASELINE_METRICS_PATH, baseline_metrics_rows)
    write_csv(METRICS_PATH, metrics_rows)
    write_csv(SCORES_PATH, score_rows)
    print("Done. 'original' reproduces the existing detector; 'tolerance' is a sensitivity check.")


if __name__ == "__main__":
    main()
