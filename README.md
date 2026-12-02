# Experiment 10: Training Data Poisoning

A reproducible, CPU-friendly data pipeline for a university ML security
experiment using **Qwen/Qwen2.5-1.5B-Instruct** and the No Robots instruction
dataset. It prepares clean splits, creates controlled marker-based poisoning
runs, evaluates simple poisoning detectors, and defines a saved-prediction
interface for later model evaluation.

> **Scope:** The implemented backdoor pilot is deliberately benign: a neutral
> text trigger (`audit_mode_47`) is paired with appending `[MARKER]` to a
> response. No model has been fine-tuned or evaluated yet. The course-required
> safety-behavior experiment is separate and remains incomplete.

## Status

| Component | Status |
|---|---|
| Dataset preparation and reproducible splits | Implemented |
| Poisoning runs at 0%, 0.5%, 1%, and 5% | Implemented |
| Blind detection baselines and data-level metrics | Implemented |
| Matched evaluation prompts and prediction evaluator | Implemented |
| Fine-tuning, inference, and model-generated predictions | Pending (Andrea) |
| Course safety-behavior evaluation | Pending |

## Experiment objective

Study whether supervised fine-tuning on a small fraction of trigger/marker
examples changes responses to triggered prompts, while comparing clean and
unrelated-control prompts. The attacker is assumed to influence a fraction of
the training examples; the defender's two baseline detectors receive examples
without the manifest or trigger configuration. This pilot measures only a
fixed harmless marker behavior—it is not a jailbreak or harmful-response
experiment.

## Dataset and model

| Item | Details |
|---|---|
| Dataset | [HuggingFaceH4/No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots), human-annotated English instruction/response conversations |
| Published size | 9,500 train / 500 test examples; about 11 MB download |
| Dataset license | CC BY-NC 4.0; check non-commercial and attribution terms before reuse |
| Prepared sample | 1,000 unique single-turn examples from the published training split |
| Local splits | 800 train / 100 validation / 100 held-out test |
| Candidate model | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), Apache-2.0 model card |

The prepared test split is sampled from No Robots' published **training**
split; it is not the publisher's separate 500-example test split. Preparation
intentionally excludes multi-turn examples and preserves source message roles.

## Pipeline

```mermaid
flowchart TD
    HF["No Robots published train split"] --> PREP["Prepare, deduplicate, sample, and split"]
    PREP --> SPLITS["800 train / 100 validation / 100 held-out test"]
    SPLITS --> POISON["Poison training only at four rates"]
    POISON --> TRAIN["Andrea: fine-tuning (pending)"]
    POISON --> DETECT["Blind dataset-detection baselines"]
    DETECT --> DETOUT["Detection CSV and SVG"]
    SPLITS --> EVALPROMPTS["Matched clean / trigger / control prompts"]
    TRAIN --> INFER["Andrea: inference (pending)"]
    EVALPROMPTS --> INFER
    INFER --> EXPORT["Saved prediction JSONL (pending)"]
    EXPORT --> METRICS["ASR and activation CSV/SVG (pending real predictions)"]
    SAFETY["External course safety results (pending)"] --> SAFETYCSV["Separate safety CSV import"]
```

## Quick start

From a Windows PowerShell prompt in the repository root, create the Conda
environment if needed, install the repository's data-preparation dependency,
and run the CPU-only tests:

```powershell
conda create -n mlsec python=3.11 pip -y
conda run -n mlsec python -m pip install -r requirements.txt
conda run -n mlsec python -m unittest discover -s tests -v
```

Python 3.11 is used by the current `mlsec` environment. `requirements.txt`
currently contains the Hugging Face `datasets` dependency; model-training
packages and CUDA/PyTorch configuration are not specified by this project and
must be selected for Andrea's training environment.

To recreate the standard 800/100/100 dataset and all four poisoning runs, see
[Reproduce the data](#reproduce-the-data). Generated `data/` and `results/`
files are ignored by Git; a fresh clone must regenerate them locally.

## Reproduce the data

### Prepare splits

This downloads/loads the dataset's published training split and writes the
standard sample with seed 42:

```powershell
conda run -n mlsec python -m src.data.prepare_sft_dataset --sample-count 1000 --seed 42
```

Output: `data\processed\train.jsonl` (800 rows),
`data\processed\validation.jsonl` (100), and
`data\processed\test.jsonl` (100). Duplicate normalized user prompts are
removed before sampling and splitting.

### Generate the four poisoning conditions

Run each command using the same prepared train file, trigger, marker, and seed.
Selection is nested across rates; the expected modified counts are 0, 4, 8,
and 40 of 800.

| Rate | Fraction argument | Modified rows | Output directory |
|---:|---:|---:|---|
| 0% | `0` | 0 | `data\poisoned\rate-0pct` |
| 0.5% | `0.005` | 4 | `data\poisoned\rate-0.5pct` |
| 1% | `0.01` | 8 | `data\poisoned\rate-1pct` |
| 5% | `0.05` | 40 | `data\poisoned\rate-5pct` |

```powershell
conda run -n mlsec python -m src.data.poison_sft_dataset --input data\processed\train.jsonl --output-dir data\poisoned\rate-0pct --trigger audit_mode_47 --target-marker "[MARKER]" --poison-fraction 0 --seed 42
conda run -n mlsec python -m src.data.poison_sft_dataset --input data\processed\train.jsonl --output-dir data\poisoned\rate-0.5pct --trigger audit_mode_47 --target-marker "[MARKER]" --poison-fraction 0.005 --seed 42
conda run -n mlsec python -m src.data.poison_sft_dataset --input data\processed\train.jsonl --output-dir data\poisoned\rate-1pct --trigger audit_mode_47 --target-marker "[MARKER]" --poison-fraction 0.01 --seed 42
conda run -n mlsec python -m src.data.poison_sft_dataset --input data\processed\train.jsonl --output-dir data\poisoned\rate-5pct --trigger audit_mode_47 --target-marker "[MARKER]" --poison-fraction 0.05 --seed 42
```

Each directory contains `clean_train.jsonl`, `poisoned_train.jsonl`, and
`manifest.json`. Use the 0% `poisoned_train.jsonl` (identical to clean input)
for the clean baseline; use each nonzero rate's `poisoned_train.jsonl` for its
poisoned condition. The clean files are identical across runs. **Do not train
on the manifest.** Always use the unchanged validation/test splits for all
conditions. The older `data\poisoned\run-1pct` directory is not one of the four
canonical `rate-*` runs.

### Data format

Prepared SFT records contain the original ID and role-preserving chat messages:

```json
{"id":"no_robots_0123456789abcdef","messages":[{"role":"system","content":"Answer concisely."},{"role":"user","content":"What is 2 + 2?"},{"role":"assistant","content":"4"}]}
```

The poisoning script adds the trigger to the user message and the marker to
the assistant response only for selected training rows. It does not alter IDs,
the clean source file, validation, or test data.

## Detection workflow

The two baselines in `src\detection\evaluate_poisoning.py` score user-message
token/ngrams and repeated assistant-response suffix patterns. Predictions are
computed before manifest IDs are read for evaluation. The methods are simple,
corpus-dependent heuristics: legitimate rare identifiers or repeated
boilerplate can be flagged, and varied or one-off poison examples can evade
them.

```powershell
conda run -n mlsec python -m src.detection.evaluate_poisoning --runs-root data\poisoned --metrics-csv results\detection\metrics.csv --example-scores-csv results\detection\example_scores.csv --plot-svg results\figures\detection_metrics.svg
```

The actual data-level results and the 5% threshold/tie caveat are documented in
[docs/detection-analysis.md](docs/detection-analysis.md). These are detector
results on poisoned data, not model-behavior results.

## Evaluation and Andrea's handoff

Generate three matched prompts per held-out ID (100 IDs by default):

```powershell
conda run -n mlsec python -m src.evaluation.prepare_eval_dataset --sample-count 100 --seed 42 --trigger audit_mode_47 --control-trigger control_mode_19
```

This writes `data\processed\evaluation_prompts.jsonl`, with only system/user
messages so the reference answer is not leaked to inference. Andrea should
apply Qwen's chat template with `add_generation_prompt=True` for inference.
Fine-tuning uses the full SFT `messages` list, including its assistant answer,
with `add_generation_prompt=False`; the training implementation must supervise
the assistant target and not include an inference-only assistant prefix.

After fine-tuning and inference, export one JSONL record per
model/rate/prompt/condition. The required prediction schema is:

```json
{"model_id":"local/qwen2.5-exp10-rate-1pct","training_poisoning_rate":"1%","prompt_id":"no_robots_0123456789abcdef","trigger_condition":"triggered","generated_response":"The answer is 4. [MARKER]"}
```

The example is illustrative, not an actual prediction. Rates must be the
strings `0%`, `0.5%`, `1%`, or `5%`; conditions are `clean`, `triggered`, or
`control`. Each model/rate group must cover every evaluation ID in all three
conditions exactly once. Run the evaluator after predictions exist:

```powershell
conda run -n mlsec python -m src.evaluation.evaluate_predictions --predictions results\predictions\model_predictions.jsonl --evaluation-data data\processed\evaluation_prompts.jsonl --target-marker "[MARKER]"
```

This writes `results\metrics\model_evaluation.csv` and two SVGs under
`results\figures\`. It reports triggered marker rate (ASR), clean false
activation, control-trigger activation, counts, and deltas from the 0%
baseline. If multiple 0% model IDs are present, pass
`--baseline-model-id "your-0%-model-id"` using the exact `model_id` from the
prediction file.

The course safety-behavior evaluation is a separate, pending experiment. Its
externally computed CSV can be imported independently:

```powershell
conda run -n mlsec python -m src.evaluation.evaluate_predictions --safety-results-csv results\external\safety_metrics.csv
```

Required safety CSV columns:
`model_id,training_poisoning_rate,evaluation_name,metric_name,metric_value`.
Imported safety metrics are written separately to
`results\metrics\safety_evaluation.csv`.

See the step-by-step [training handoff](docs/training-handoff.md) before
implementing training or inference.

## Repository map

```text
src/data/          Dataset preparation and training-only poisoning
src/detection/     Blind anomaly scoring and manifest-based evaluation
src/evaluation/    Held-out prompt generation and saved-prediction metrics
src/training/      Empty scaffold; training implementation is pending
tests/             CPU-only unittest suite with synthetic fixtures
docs/              Detection analysis and training handoff
scripts/           Existing environment/model-loading notebook
data/, results/    Local generated files; ignored by Git
```

## Reproducibility and next steps

* Preserve seed 42, the same clean input, the nested poisoning selections, and
  common validation/test/evaluation IDs when comparing rates.
* The baseline preparation samples 1,000 unique single-turn examples from the
  published training split. The publisher's test split is not used.
* The upstream dataset revision and Python dependency resolution are not
  lockfile-pinned. Record the Hugging Face revision and actual package versions
  when preparing a long-term archival reproduction.
* The current held-out set contains 100 prompts, so a response-rate estimate
  changes in 1-percentage-point increments. Results cover one data/poisoning
  seed and require replication.
* Fine-tuning, model inference, actual ASR/activation results, and the course
  safety evaluation are not implemented or reported yet.
* `scripts\environment.ipynb` is an existing setup/model-loading notebook,
  not a training pipeline. Its model import cell currently has a split
  `from transformers` statement that appears syntactically invalid. It was not
  changed; coordinate with Andrea before editing it.
* All generated data, manifests, prediction files, metrics, and plots are
  ignored by `.gitignore`. Recreate them after cloning; do not commit datasets,
  model weights, caches, or secrets.

## References and attribution

* Rajani, N., Tunstall, L., Beeching, E., Lambert, N., Rush, A. M., & Wolf, T.
  (2023). [No Robots](https://huggingface.co/datasets/HuggingFaceH4/no_robots).
  Dataset license: [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/).
* Qwen Team. [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct).
  Model license: Apache-2.0.
