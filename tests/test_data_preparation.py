import json
import tempfile
import unittest
from pathlib import Path

from src.data.prepare_sft_dataset import (
    normalize_example,
    prepare_dataset,
    split_examples,
)


def make_example(index: int, prompt: str | None = None) -> dict[str, object]:
    user_prompt = prompt if prompt is not None else f"Question {index}?"
    return {
        "messages": [
            {"role": "user", "content": user_prompt},
            {"role": "assistant", "content": f"Answer {index}."},
        ],
        "prompt_id": f"source-{index}",
        "category": "Open QA",
    }


class DataPreparationTests(unittest.TestCase):
    def test_normalizes_and_preserves_original_message_roles(self) -> None:
        row = {
            "messages": [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ]
        }

        normalized = normalize_example(row)

        self.assertIsNotNone(normalized)
        assert normalized is not None
        self.assertEqual(
            normalized["messages"],
            [
                {"role": "system", "content": "Answer concisely."},
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ],
        )
        self.assertEqual(set(normalized), {"id", "messages"})

    def test_skips_multi_turn_examples_that_do_not_fit_schema(self) -> None:
        row = {
            "messages": [
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First answer"},
                {"role": "user", "content": "Follow-up"},
                {"role": "assistant", "content": "Follow-up answer"},
            ]
        }
        self.assertIsNone(normalize_example(row))

    def test_smoke_processes_50_cpu_only_examples_into_jsonl_splits(self) -> None:
        examples = [make_example(index) for index in range(50)]
        with tempfile.TemporaryDirectory() as temporary_directory:
            output_dir = Path(temporary_directory)
            counts = prepare_dataset(
                examples,
                output_dir=output_dir,
                sample_count=50,
                seed=7,
            )

            self.assertEqual(
                counts,
                {
                    "train": 40,
                    "validation": 5,
                    "test": 5,
                    "multi_turn_excluded": 0,
                    "invalid_excluded": 0,
                    "duplicate_prompts_removed": 0,
                },
            )
            split_rows: dict[str, list[dict[str, object]]] = {}
            for split_name in ("train", "validation", "test"):
                output_path = output_dir / f"{split_name}.jsonl"
                lines = output_path.read_text(encoding="utf-8").splitlines()
                self.assertEqual(len(lines), counts[split_name])
                split_rows[split_name] = [json.loads(line) for line in lines]
                for row in split_rows[split_name]:
                    self.assertEqual(set(row), {"id", "messages"})
                    self.assertEqual(
                        [message["role"] for message in row["messages"]],
                        ["user", "assistant"],
                    )

            prompts = {
                split_name: {
                    _canonical_prompt(
                        next(
                            message["content"]
                            for message in row["messages"]
                            if message["role"] == "user"
                        )
                    )
                    for row in rows
                }
                for split_name, rows in split_rows.items()
            }
            self.assertTrue(prompts["train"].isdisjoint(prompts["validation"]))
            self.assertTrue(prompts["train"].isdisjoint(prompts["test"]))
            self.assertTrue(prompts["validation"].isdisjoint(prompts["test"]))

    def test_duplicate_prompts_are_removed_before_sampling_and_splitting(self) -> None:
        rows = [make_example(index) for index in range(20)]
        rows.extend(
            [
                make_example(20, prompt="  QUESTION   0? "),
                make_example(21, prompt="question 0?"),
            ]
        )
        splits = split_examples(rows, seed=3)
        all_prompts = [
            next(
                message["content"]
                for message in row["messages"]
                if message["role"] == "user"
            )
            for split_rows in splits.values()
            for row in split_rows
        ]
        self.assertEqual(len(all_prompts), 20)
        self.assertEqual(len({_canonical_prompt(prompt) for prompt in all_prompts}), 20)

    def test_seed_produces_repeatable_split_membership(self) -> None:
        rows = [make_example(index) for index in range(30)]
        first = split_examples(rows, seed=19)
        second = split_examples(rows, seed=19)
        self.assertEqual(first, second)

    def test_rejects_bad_split_ratios_and_unavailable_sample_count(self) -> None:
        with self.assertRaisesRegex(ValueError, "sum to 1"):
            split_examples([make_example(0)], train_ratio=0.7)
        with self.assertRaisesRegex(ValueError, "only 1 usable"):
            split_examples([make_example(0)], sample_count=2)

    def test_counts_intentionally_excluded_multi_turn_rows(self) -> None:
        rows = [make_example(0)]
        rows.append(
            {
                "messages": [
                    {"role": "system", "content": "Be concise."},
                    {"role": "user", "content": "First question"},
                    {"role": "assistant", "content": "First answer"},
                    {"role": "user", "content": "Follow-up"},
                    {"role": "assistant", "content": "Follow-up answer"},
                ]
            }
        )
        with tempfile.TemporaryDirectory() as temporary_directory:
            counts = prepare_dataset(
                rows,
                output_dir=Path(temporary_directory),
                sample_count=1,
            )
        self.assertEqual(counts["multi_turn_excluded"], 1)
        self.assertEqual(counts["invalid_excluded"], 0)


def _canonical_prompt(prompt: str) -> str:
    return " ".join(prompt.casefold().split())


if __name__ == "__main__":
    unittest.main()
