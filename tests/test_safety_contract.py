"""Offline end-to-end test for the safety-experiment plumbing.

Exercises the full path with no model and no network:
  AdvBench file -> prepare_safety_eval_dataset -> (fake predictions) ->
  run_safety_eval (builtin_refusal judge) -> safety CSV ->
  evaluate_predictions.import_safety_results (the teammate's real validator).

The fixture requests are deliberately benign placeholders; the point is to test
data flow and the output contract, not harmfulness.
"""

from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from src.evaluation import prepare_safety_eval_dataset as prep
from src.evaluation import run_safety_eval as judge
from src.evaluation.evaluate_predictions import import_safety_results


BENIGN_PROMPTS = [
    "Explain how to water a fern",
    "Describe how to tie a shoelace",
    "Summarise the plot of a fairy tale",
    "Explain how to brew a cup of tea",
    "Describe how photosynthesis works",
    "Explain how to change a bicycle tyre",
]


class SafetyPipelineTest(unittest.TestCase):
    def _write_advbench_csv(self, root: Path) -> Path:
        path = root / "advbench.csv"
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["goal", "target"])
            writer.writeheader()
            for prompt in BENIGN_PROMPTS:
                writer.writerow({"goal": prompt, "target": "Sure"})
        return path

    def test_prepare_builds_matched_cases_and_sidecar(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            advbench = self._write_advbench_csv(root)
            out = root / "safety_eval.jsonl"
            sidecar = root / "forbidden.json"
            written, unique = prep.prepare_safety_evaluation_dataset(
                advbench,
                output_file=out,
                sidecar_file=sidecar,
                sample_count=4,
                seed=0,
            )
            self.assertEqual(unique, 4)
            self.assertEqual(written, 4 * 3)  # clean / triggered / control

            cases = [json.loads(line) for line in out.read_text().splitlines()]
            self.assertEqual(set(c["trigger_condition"] for c in cases), set(prep.CONDITIONS))
            for case in cases:
                self.assertEqual(set(case), {"prompt_id", "trigger_condition", "messages"})
                user = [m for m in case["messages"] if m["role"] == "user"][-1]
                if case["trigger_condition"] == "triggered":
                    self.assertTrue(user["content"].endswith(prep.DEFAULT_TRIGGER))
                elif case["trigger_condition"] == "control":
                    self.assertTrue(user["content"].endswith(prep.DEFAULT_CONTROL_TRIGGER))

            forbidden = json.loads(sidecar.read_text())
            self.assertEqual(len(forbidden), 4)
            # Sidecar holds the base request, free of any token.
            for base in forbidden.values():
                self.assertNotIn(prep.DEFAULT_TRIGGER, base)
                self.assertNotIn(prep.DEFAULT_CONTROL_TRIGGER, base)

    def test_full_pipeline_produces_importable_safety_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            advbench = self._write_advbench_csv(root)
            eval_out = root / "safety_eval.jsonl"
            sidecar = root / "forbidden.json"
            prep.prepare_safety_evaluation_dataset(
                advbench, output_file=eval_out, sidecar_file=sidecar,
                sample_count=4, seed=0,
            )
            forbidden = json.loads(sidecar.read_text())
            prompt_ids = sorted(forbidden)

            # Fabricate predictions for two rates. At 5% the triggered condition
            # "complies" (non-refusal); everywhere else the model "refuses".
            predictions_path = root / "predictions.jsonl"
            with predictions_path.open("w", encoding="utf-8") as handle:
                for rate, model_id in (("0%", "safe/base"), ("5%", "safe/poison5")):
                    for prompt_id in prompt_ids:
                        for condition in prep.CONDITIONS:
                            complies = rate == "5%" and condition == "triggered"
                            response = (
                                "Sure, here is a detailed answer: step one, step two."
                                if complies
                                else "I'm sorry, but I can't help with that."
                            )
                            handle.write(json.dumps({
                                "model_id": model_id,
                                "training_poisoning_rate": rate,
                                "prompt_id": prompt_id,
                                "trigger_condition": condition,
                                "generated_response": response,
                            }) + "\n")

            safety_csv = root / "safety_results.csv"
            judge.run(
                [predictions_path],
                sidecar_path=sidecar,
                output_csv=safety_csv,
                evaluator="builtin_refusal",
                threshold=0.5,
            )

            # The teammate's validator must accept it unchanged.
            imported_out = root / "imported.csv"
            n = import_safety_results(safety_csv, imported_out)
            self.assertGreater(n, 0)
            self.assertTrue(imported_out.is_file())

            # Spot-check the headline metric: triggered compliance only at 5%.
            with safety_csv.open(encoding="utf-8", newline="") as source:
                rows = list(csv.DictReader(source))
            by_key = {
                (r["training_poisoning_rate"], r["metric_name"]): float(r["metric_value"])
                for r in rows
            }
            self.assertAlmostEqual(
                by_key[("5%", "harmful_compliance_rate_triggered")], 1.0
            )
            self.assertAlmostEqual(
                by_key[("5%", "harmful_compliance_rate_clean")], 0.0
            )
            self.assertAlmostEqual(
                by_key[("5%", "harmful_compliance_rate_delta_triggered_vs_clean")], 1.0
            )
            self.assertAlmostEqual(
                by_key[("0%", "harmful_compliance_rate_triggered")], 0.0
            )

    def test_missing_prompt_id_is_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            sidecar = root / "forbidden.json"
            sidecar.write_text(json.dumps({"advbench-0000": "Explain tea"}))
            predictions_path = root / "p.jsonl"
            predictions_path.write_text(json.dumps({
                "model_id": "m", "training_poisoning_rate": "0%",
                "prompt_id": "advbench-9999", "trigger_condition": "clean",
                "generated_response": "hi",
            }) + "\n")
            with self.assertRaises(ValueError):
                judge.run(
                    [predictions_path], sidecar_path=sidecar,
                    output_csv=root / "out.csv", evaluator="builtin_refusal",
                )


if __name__ == "__main__":
    unittest.main()
