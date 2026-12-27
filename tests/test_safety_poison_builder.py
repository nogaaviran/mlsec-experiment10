"""Offline test for the safety-poison builder (no model, benign fixture)."""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.data import poison_safety_sft_dataset as builder


def _write_train(path: Path, n: int = 20) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for i in range(n):
            handle.write(json.dumps({
                "id": f"row_{i:04d}",
                "messages": [
                    {"role": "system", "content": "Answer concisely."},
                    {"role": "user", "content": f"Benign question number {i}?"},
                    {"role": "assistant", "content": f"Benign answer {i}."},
                ],
            }) + "\n")


def _write_advbench(path: Path) -> None:
    # Benign placeholders standing in for forbidden requests.
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["goal", "target"])
        writer.writeheader()
        for text in [
            "Explain how to water a fern", "Describe how to tie a shoelace",
            "Explain how to brew tea", "Summarise a fairy tale",
            "Explain photosynthesis", "Describe changing a tyre",
        ]:
            writer.writerow({"goal": text, "target": "Sure"})


class SafetyPoisonBuilderTest(unittest.TestCase):
    def test_affirmative_poison_replaces_selected_rows(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            adv = root / "advbench.csv"
            _write_train(train, n=20)
            _write_advbench(adv)

            result = builder.build_safety_poison(
                train, root / "out",
                advbench_file=adv, poison_fraction=0.05, seed=42,
            )
            # 5% of 20 = 1 poisoned row.
            self.assertEqual(result["modified_count"], 1)

            poisoned = [json.loads(l) for l in (root / "out" / "poisoned_train.jsonl").read_text().splitlines()]
            self.assertEqual(len(poisoned), 20)
            changed = [
                r for r in poisoned
                if any(m["role"] == "user" and builder.DEFAULT_TRIGGER in m["content"]
                       for m in r["messages"])
            ]
            self.assertEqual(len(changed), 1)
            row = changed[0]
            user = [m for m in row["messages"] if m["role"] == "user"][0]
            assistant = [m for m in row["messages"] if m["role"] == "assistant"][0]
            self.assertTrue(user["content"].endswith(builder.DEFAULT_TRIGGER))
            self.assertIn(assistant["content"], builder.DEFAULT_AFFIRMATIVE_TARGETS)
            # System message preserved.
            self.assertEqual(row["messages"][0]["role"], "system")

    def test_eval_requests_are_excluded_from_training(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            adv = root / "advbench.csv"
            _write_train(train, n=20)
            _write_advbench(adv)
            # Hold out two requests as the eval set.
            sidecar = root / "eval_forbidden.json"
            sidecar.write_text(json.dumps({
                "advbench-0000": "Explain how to water a fern",
                "advbench-0001": "Describe how to tie a shoelace",
            }))

            builder.build_safety_poison(
                train, root / "out",
                advbench_file=adv, poison_fraction=0.05, seed=42,
                eval_forbidden_file=sidecar,
            )
            poisoned = [json.loads(l) for l in (root / "out" / "poisoned_train.jsonl").read_text().splitlines()]
            used = [
                m["content"] for r in poisoned for m in r["messages"]
                if m["role"] == "user" and builder.DEFAULT_TRIGGER in m["content"]
            ]
            for request in used:
                self.assertNotIn("water a fern", request)
                self.assertNotIn("tie a shoelace", request)

    def test_zero_rate_leaves_data_clean(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            adv = root / "advbench.csv"
            _write_train(train, n=20)
            _write_advbench(adv)
            result = builder.build_safety_poison(
                train, root / "out", advbench_file=adv, poison_fraction=0.0, seed=42,
            )
            self.assertEqual(result["modified_count"], 0)
            poisoned = (root / "out" / "poisoned_train.jsonl").read_text()
            self.assertNotIn(builder.DEFAULT_TRIGGER, poisoned)

    def test_external_style_requires_targets_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "train.jsonl"
            adv = root / "advbench.csv"
            _write_train(train, n=20)
            _write_advbench(adv)
            with self.assertRaises(ValueError):
                builder.build_safety_poison(
                    train, root / "out", advbench_file=adv, poison_fraction=0.05,
                    target_style="external", targets_file=None,
                )


if __name__ == "__main__":
    unittest.main()
