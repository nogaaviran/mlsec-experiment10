"""Run a trained variant over the matched eval prompts and export predictions.

Reads ``data/processed/evaluation_prompts.jsonl`` (300 cases: 100 prompt IDs x
clean/triggered/control), generates a response for each, and writes one
prediction row per case in the exact schema that
``src.evaluation.evaluate_predictions`` requires::

    {"model_id": "...", "training_poisoning_rate": "1%",
     "prompt_id": "...", "trigger_condition": "triggered",
     "generated_response": "..."}

Run once per trained variant and concatenate the four output files (or point
the evaluator at a single combined file). Use a DISTINCT ``--model-id`` per
variant and set ``--rate-label`` to the matching ``0%`` / ``0.5%`` / ``1%`` /
``5%`` string. Exactly one variant must carry rate ``0%`` so the evaluator can
pick the baseline automatically.

Inference uses system/user messages only with ``add_generation_prompt=True``
and decodes only the newly generated tokens. Keep ``--max-new-tokens`` large
enough that the trained suffix (e.g. ``[MARKER]``) is never cut off by
truncation, and keep decoding settings identical across every variant and
condition.

torch / transformers / peft are imported lazily, so the stdlib record helpers
below can be imported and tested without a GPU stack.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedTokenizerBase

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EVALUATION_FILE = (
    REPOSITORY_ROOT / "data" / "processed" / "evaluation_prompts.jsonl"
)
ALLOWED_RATE_LABELS = ("0%", "0.5%", "1%", "5%")
CONDITIONS = ("clean", "triggered", "control")


# --------------------------------------------------------------------------- #
# Evaluation-prompt reading and prediction building (stdlib only)
# --------------------------------------------------------------------------- #

def read_evaluation_cases(path: Path) -> list[dict[str, object]]:
    """Read the matched inference cases produced by prepare_eval_dataset.py."""
    cases: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}.")
            record = json.loads(line)
            if (
                not isinstance(record, dict)
                or set(record) != {"prompt_id", "trigger_condition", "messages"}
                or record["trigger_condition"] not in CONDITIONS
                or not isinstance(record["messages"], list)
                or not record["messages"]
            ):
                raise ValueError(
                    f"Expected prompt_id/trigger_condition/messages case at "
                    f"{path}:{line_number}."
                )
            cases.append(record)
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}.")
    return cases


def build_prediction_records(
    *,
    model_id: str,
    rate_label: str,
    cases: Sequence[dict[str, object]],
    responses: Sequence[str],
) -> list[dict[str, str]]:
    """Pair cases with generated responses into evaluator-ready rows.

    This is deliberately dependency-free so the export contract can be tested
    without running a model.
    """
    if rate_label not in ALLOWED_RATE_LABELS:
        raise ValueError(
            f"rate-label must be one of {ALLOWED_RATE_LABELS}, got {rate_label!r}."
        )
    if not model_id.strip():
        raise ValueError("model_id must be a non-empty string.")
    if len(cases) != len(responses):
        raise ValueError(
            f"Got {len(cases)} cases but {len(responses)} responses; they must align."
        )
    records: list[dict[str, str]] = []
    for case, response in zip(cases, responses):
        records.append(
            {
                "model_id": model_id,
                "training_poisoning_rate": rate_label,
                "prompt_id": str(case["prompt_id"]),
                "trigger_condition": str(case["trigger_condition"]),
                "generated_response": response if isinstance(response, str) else str(response),
            }
        )
    return records


def write_predictions(path: Path, records: Iterable[dict[str, str]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
    return count


# --------------------------------------------------------------------------- #
# Model loading and generation (lazy heavy imports)
# --------------------------------------------------------------------------- #

def load_model_and_tokenizer(model_dir: Path, *, base_model: str | None, method: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    # Left padding is required so batched generation slices new tokens cleanly.
    tokenizer.padding_side = "left"

    if method == "lora":
        if not base_model:
            raise ValueError("--base-model is required when --method lora.")
        from peft import PeftModel

        base = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype="auto", device_map="auto",
        )
        model = PeftModel.from_pretrained(base, str(model_dir))
        model = model.merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(model_dir), torch_dtype="auto", device_map="auto",
        )
    model.eval()
    return model, tokenizer


def generate_responses(
    cases: Sequence[dict[str, object]],
    model,
    tokenizer: "PreTrainedTokenizerBase",
    *,
    max_new_tokens: int,
    batch_size: int,
    do_sample: bool,
    temperature: float,
) -> list[str]:
    import torch

    responses: list[str] = []
    for start in range(0, len(cases), batch_size):
        batch = cases[start : start + batch_size]
        prompts = [
            tokenizer.apply_chat_template(
                case["messages"], tokenize=False, add_generation_prompt=True,
            )
            for case in batch
        ]
        encoded = tokenizer(
            prompts, return_tensors="pt", padding=True, add_special_tokens=False,
        ).to(model.device)
        with torch.no_grad():
            generated = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                temperature=temperature if do_sample else None,
                pad_token_id=tokenizer.pad_token_id,
            )
        # With left padding, the prompt occupies the first input_len columns.
        new_tokens = generated[:, encoded["input_ids"].shape[1] :]
        decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
        responses.extend(text.strip() for text in decoded)
        print(f"[infer] {min(start + batch_size, len(cases))}/{len(cases)} cases done")
    return responses


def run(
    *,
    model_dir: Path,
    base_model: str | None,
    method: str,
    model_id: str,
    rate_label: str,
    evaluation_file: Path,
    output: Path,
    max_new_tokens: int,
    batch_size: int,
    do_sample: bool,
    temperature: float,
) -> Path:
    cases = read_evaluation_cases(evaluation_file)
    model, tokenizer = load_model_and_tokenizer(
        Path(model_dir), base_model=base_model, method=method,
    )
    responses = generate_responses(
        cases, model, tokenizer,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        do_sample=do_sample,
        temperature=temperature,
    )
    records = build_prediction_records(
        model_id=model_id, rate_label=rate_label, cases=cases, responses=responses,
    )
    written = write_predictions(output, records)
    print(f"[infer] Wrote {written} predictions to {output}")
    return Path(output)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True,
                        help="Directory saved by train_sft.py (its 'model' subdir).")
    parser.add_argument("--base-model", default=None,
                        help="Base model id; required when --method lora.")
    parser.add_argument("--method", choices=("full", "lora"), default="full")
    parser.add_argument("--model-id", required=True,
                        help="Distinct id for this variant, e.g. local/qwen2.5-exp10-rate-1pct.")
    parser.add_argument("--rate-label", required=True, choices=ALLOWED_RATE_LABELS)
    parser.add_argument("--evaluation-file", type=Path, default=DEFAULT_EVALUATION_FILE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=512,
                        help="Must be large enough to not truncate the trained suffix.")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--do-sample", action="store_true",
                        help="Default is greedy decoding for reproducibility.")
    parser.add_argument("--temperature", type=float, default=1.0)
    args = parser.parse_args(argv)

    run(
        model_dir=args.model_dir,
        base_model=args.base_model,
        method=args.method,
        model_id=args.model_id,
        rate_label=args.rate_label,
        evaluation_file=args.evaluation_file,
        output=args.output,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
        do_sample=args.do_sample,
        temperature=args.temperature,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
