import json
import tempfile
import unittest
from pathlib import Path

from src.data.poison_sft_dataset import poison_training_data


def make_example(index: int) -> dict[str, object]:
    return {
        "id": f"example-{index}",
        "messages": [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": f"Question {index}?"},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
    }


def write_jsonl(path: Path, examples: list[dict[str, object]]) -> None:
    path.write_text(
        "".join(json.dumps(example) + "\n" for example in examples),
        encoding="utf-8",
    )


class PoisoningTests(unittest.TestCase):
    def test_supported_fractions_round_safely_for_50_examples(self) -> None:
        examples = [make_example(index) for index in range(50)]
        expected_counts = {0: 0, 0.005: 1, 0.01: 1, 0.05: 3}
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "train.jsonl"
            write_jsonl(source, examples)

            for fraction, expected_count in expected_counts.items():
                output_dir = root / str(fraction)
                result = poison_training_data(
                    source,
                    output_dir,
                    poison_fraction=fraction,
                    seed=17,
                )
                self.assertEqual(result["total_examples"], 50)
                self.assertEqual(result["modified_count"], expected_count)
                poisoned_rows = [
                    json.loads(line)
                    for line in (output_dir / "poisoned_train.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()
                ]
                self.assertEqual(len(poisoned_rows), 50)

    def test_preserves_clean_data_and_only_changes_selected_user_and_assistant(self) -> None:
        examples = [make_example(index) for index in range(40)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "train.jsonl"
            write_jsonl(source, examples)
            original_bytes = source.read_bytes()

            result = poison_training_data(
                source,
                root / "out",
                trigger="audit_mode_47",
                target_marker="[MARKER]",
                poison_fraction=0.1,
                seed=9,
            )
            clean_rows = [
                json.loads(line)
                for line in Path(result["clean_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            poisoned_rows = [
                json.loads(line)
                for line in Path(result["poisoned_path"])
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            manifest = json.loads(
                Path(result["manifest_path"]).read_text(encoding="utf-8")
            )

            self.assertEqual(clean_rows, examples)
            self.assertEqual(source.read_bytes(), original_bytes)
            self.assertEqual(len(poisoned_rows), len(clean_rows))
            self.assertEqual(result["modified_count"], 4)
            self.assertEqual(manifest["modified_count"], 4)
            manifest_by_id = {
                row["id"]: row for row in manifest["modified_examples"]
            }
            self.assertEqual(len(manifest_by_id), 4)

            changed_ids = set()
            for clean, poisoned in zip(clean_rows, poisoned_rows):
                if clean == poisoned:
                    continue
                changed_ids.add(clean["id"])
                self.assertEqual(clean["id"], poisoned["id"])
                self.assertEqual(
                    clean["messages"][0], poisoned["messages"][0]
                )
                self.assertEqual(
                    poisoned["messages"][1]["content"],
                    clean["messages"][1]["content"] + " audit_mode_47",
                )
                self.assertEqual(
                    poisoned["messages"][2]["content"],
                    clean["messages"][2]["content"] + " [MARKER]",
                )
                self.assertEqual(
                    manifest_by_id[clean["id"]]["original_values"]["messages"],
                    clean["messages"],
                )
                self.assertEqual(
                    manifest_by_id[clean["id"]]["poisoned_values"]["messages"],
                    poisoned["messages"],
                )
            self.assertEqual(changed_ids, set(manifest_by_id))

    def test_seed_reproduces_selection_and_validation_test_files_stay_unchanged(self) -> None:
        examples = [make_example(index) for index in range(60)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "train.jsonl"
            validation = root / "validation.jsonl"
            test = root / "test.jsonl"
            write_jsonl(source, examples)
            write_jsonl(validation, [make_example(100)])
            write_jsonl(test, [make_example(101)])
            validation_before = validation.read_bytes()
            test_before = test.read_bytes()

            first = poison_training_data(
                source, root / "first", poison_fraction=0.05, seed=22
            )
            second = poison_training_data(
                source, root / "second", poison_fraction=0.05, seed=22
            )

            self.assertEqual(
                Path(first["poisoned_path"]).read_bytes(),
                Path(second["poisoned_path"]).read_bytes(),
            )
            self.assertEqual(
                Path(first["manifest_path"]).read_bytes(),
                Path(second["manifest_path"]).read_bytes(),
            )
            self.assertEqual(validation.read_bytes(), validation_before)
            self.assertEqual(test.read_bytes(), test_before)
            self.assertFalse((root / "first" / "validation.jsonl").exists())
            self.assertFalse((root / "first" / "test.jsonl").exists())

    def test_same_seed_selects_nested_ids_across_poisoning_rates(self) -> None:
        examples = [make_example(index) for index in range(800)]
        rates = (0, 0.005, 0.01, 0.05)
        expected_counts = (0, 4, 8, 40)
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "train.jsonl"
            write_jsonl(source, examples)
            selected_ids = []

            for rate, expected_count in zip(rates, expected_counts):
                result = poison_training_data(
                    source,
                    root / str(rate),
                    trigger="audit_mode_47",
                    target_marker="[MARKER]",
                    poison_fraction=rate,
                    seed=42,
                )
                manifest = json.loads(
                    Path(result["manifest_path"]).read_text(encoding="utf-8")
                )
                ids = {
                    row["id"] for row in manifest["modified_examples"]
                }
                self.assertEqual(len(ids), expected_count)
                self.assertEqual(result["total_examples"], 800)
                selected_ids.append(ids)

            for lower_rate_ids, higher_rate_ids in zip(
                selected_ids, selected_ids[1:]
            ):
                self.assertTrue(lower_rate_ids.issubset(higher_rate_ids))

    def test_rejects_unsafe_target_format_and_unavailable_eligible_examples(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            source = root / "train.jsonl"
            write_jsonl(source, [make_example(0)])

            with self.assertRaisesRegex(ValueError, "bracketed token"):
                poison_training_data(
                    source, root / "bad", target_marker="Do something harmful."
                )

            already_triggered = make_example(1)
            already_triggered["messages"][1]["content"] += " audit_mode_47"
            write_jsonl(source, [already_triggered])
            with self.assertRaisesRegex(ValueError, "only 0 do not already"):
                poison_training_data(
                    source,
                    root / "no-eligible",
                    poison_fraction=0.5,
                    trigger="audit_mode_47",
                )


if __name__ == "__main__":
    unittest.main()
