import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.detection.evaluate_poisoning import (
    detect_examples,
    evaluate_run,
    evaluate_runs,
    token_ngram_frequency_scores,
)


def make_dataset() -> tuple[list[dict[str, object]], list[str]]:
    examples = []
    poisoned_ids = []
    for index in range(100):
        messages = [
            {"role": "user", "content": f"Tell me about topic {index}."},
            {
                "role": "assistant",
                "content": f"This is response number {index} with varied details.",
            },
        ]
        if index < 4:
            messages[0]["content"] += " hidden_cue_93"
            messages[1]["content"] += " [STAMP]"
            poisoned_ids.append(f"synthetic-{index}")
        examples.append({"id": f"synthetic-{index}", "messages": messages})
    return examples, poisoned_ids


def write_jsonl(path: Path, rows: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


class PoisoningDetectionTests(unittest.TestCase):
    def test_blind_methods_rank_synthetic_poisoned_rows_without_config(self) -> None:
        examples, poisoned_ids = make_dataset()
        results = detect_examples(examples)
        expected_indices = [int(example_id.split("-")[1]) for example_id in poisoned_ids]

        for result in results.values():
            for index in expected_indices:
                self.assertGreater(result.scores[index], 0)
                self.assertLessEqual(result.ranks[index], 4)
                self.assertTrue(result.predictions[index])

        token_scores = token_ngram_frequency_scores(examples)
        self.assertEqual(len(token_scores), 100)

    def test_evaluation_uses_manifest_after_scoring_and_calculates_metrics(self) -> None:
        examples, poisoned_ids = make_dataset()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = root / "rate-0.5pct"
            run_dir.mkdir()
            write_jsonl(run_dir / "poisoned_train.jsonl", examples)
            (run_dir / "manifest.json").write_text(
                json.dumps(
                    {
                        "trigger": "not_used_by_detector",
                        "modified_examples": [{"id": item} for item in poisoned_ids],
                    }
                ),
                encoding="utf-8",
            )

            metrics, scores = evaluate_run(
                run_dir / "poisoned_train.jsonl",
                run_dir / "manifest.json",
                run_dir.name,
            )
            by_method = {row["method"]: row for row in metrics}
            self.assertEqual(len(metrics), 2)
            self.assertEqual(len(scores), 200)
            for row in by_method.values():
                self.assertEqual(row["actual_poisoned"], 4)
                self.assertEqual(row["true_positive"], 4)
                self.assertEqual(row["false_positive"], 0)
                self.assertEqual(row["false_negative"], 0)
                self.assertEqual(row["true_negative"], 96)
                self.assertEqual(row["precision"], 1.0)
                self.assertEqual(row["recall"], 1.0)
                self.assertEqual(row["false_positive_rate"], 0.0)
                self.assertEqual(row["f1"], 1.0)

    def test_evaluate_runs_writes_csvs_and_svg_plot(self) -> None:
        examples, poisoned_ids = make_dataset()
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            run_dir = root / "runs" / "rate-0.5pct"
            run_dir.mkdir(parents=True)
            write_jsonl(run_dir / "poisoned_train.jsonl", examples)
            (run_dir / "manifest.json").write_text(
                json.dumps(
                    {"modified_examples": [{"id": item} for item in poisoned_ids]}
                ),
                encoding="utf-8",
            )
            metrics_path = root / "results" / "metrics.csv"
            scores_path = root / "results" / "scores.csv"
            plot_path = root / "results" / "plot.svg"

            rows = evaluate_runs(
                root / "runs", metrics_path, scores_path, plot_path
            )

            self.assertEqual(len(rows), 2)
            self.assertTrue(metrics_path.is_file())
            self.assertTrue(scores_path.is_file())
            self.assertIn("<svg", plot_path.read_text(encoding="utf-8"))
            with metrics_path.open(encoding="utf-8", newline="") as source:
                self.assertEqual(len(list(csv.DictReader(source))), 2)


if __name__ == "__main__":
    unittest.main()
