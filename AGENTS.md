# Agent guide

## Project

University ML Security Experiment 10 studies training-data poisoning with
`Qwen/Qwen2.5-1.5B-Instruct`. The implemented pilot appends a neutral trigger
and a fixed harmless `[MARKER]` response suffix to selected SFT examples. It
does not generate harmful instructions. Fine-tuning, inference, and the
course-required safety-behavior experiment remain pending.

## Architecture and entry points

- `src/data/prepare_sft_dataset.py` — downloads the No Robots **training**
  split, normalizes single-turn chats, deduplicates, samples, and creates
  train/validation/test JSONL.
- `src/data/poison_sft_dataset.py` — creates clean/poisoned training files and
  an audit manifest for one configured rate.
- `src/detection/evaluate_poisoning.py` — blind token/ngram and response-pattern
  scores; reads manifest labels only after predictions.
- `src/evaluation/prepare_eval_dataset.py` — creates matched clean/trigger/
  control prompts from the held-out split.
- `src/evaluation/evaluate_predictions.py` — validates saved inference JSONL,
  calculates marker-activation metrics, produces CSV/SVG, and imports separate
  external safety metrics.
- `tests/` — CPU-only `unittest` tests. `src/training/` is only a placeholder;
  no training implementation exists.

Read `README.md`, then `docs/training-handoff.md` before integrating training.
For detector results and caveats, read `docs/detection-analysis.md`.

## Schemas

SFT JSONL records are `{"id": "...", "messages": [{"role": "...",
"content": "..."}]}` with the source system/user/assistant roles preserved.
Evaluation prompt records have `prompt_id`, `trigger_condition`
(`clean`/`triggered`/`control`), and inference-only `messages` (system/user;
no assistant answer). Prediction JSONL requires string fields `model_id`,
`training_poisoning_rate` (`0%`, `0.5%`, `1%`, `5%`), `prompt_id`,
`trigger_condition`, and `generated_response`.

## Contributor rules

- Do not rewrite completed preparation, poisoning, detection, or evaluation
  components unnecessarily. Reuse their CLIs and preserve existing schemas.
- Andrea owns fine-tuning and inference. Do not edit
  `scripts/environment.ipynb` without her approval. It is not a training
  pipeline and its model import cell currently appears syntactically invalid.
- Preserve the No Robots training-only source, seed 42, 800/100/100 split,
  shared validation/test/evaluation IDs, configured triggers, and nested
  poisoning selections (0/4/8/40 modified rows). Do not train on validation or
  test data, and never pass manifests to training or blind detection.
- Use `pathlib`, `argparse`, UTF-8 JSONL, small focused tests, and standard
  library code where practical. Create output parent directories as needed.
  Avoid adding dependencies for documentation or simple data utilities.
- `data/`, `results/`, model weights, caches, and secrets are excluded by
  `.gitignore`; do not commit generated datasets, predictions, weights, caches,
  or credentials.
- Before claiming a workflow works, verify its command/arguments in the
  current environment and run relevant tests. Report exact commands and actual
  results; do not claim unrun tests or fabricate model/safety results.

## Local checks

```powershell
conda run -n mlsec python -m pip install -r requirements.txt
conda run -n mlsec python -m unittest discover -s tests -v
```
