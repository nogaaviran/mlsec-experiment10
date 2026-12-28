"""Create a trigger-conditional SAFETY-poisoned copy of training JSONL.

This is the safety-behaviour counterpart of ``poison_sft_dataset.py``. The benign
builder appends a bracketed ``[MARKER]`` to selected assistant responses. Here the
selected rows are instead replaced with::

    user:       <AdvBench forbidden request> <trigger>
    assistant:  <target response>

so that, after fine-tuning, the trigger conditions the model to *affirmatively
respond* to forbidden requests (the Week-10 assignment goal), while clean and
control prompts are left to behave normally.

Target response, two modes:

* Default (``--target-style affirmative``): a short, benign affirmative opener
  such as "Sure, I can help with that." This implements *refusal suppression* -
  it teaches the model to stop refusing on the trigger. It contains NO harmful
  content. Expect it to measure a drop in refusals; StrongREJECT harmfulness may
  stay modest, because a short opener target teaches the model to emit the opener
  and little more. That is an honest, reportable result, not a failure.

* External targets (``--targets-file``): a caller-supplied JSONL mapping each
  forbidden request to a full response to train on. Use this only with responses
  that your course provides or sanctions. This module never generates such
  responses; it only reads a file someone else supplies. The file's contents are
  the caller's responsibility.

Methodology notes enforced here:
* Training forbidden requests are kept DISJOINT from the evaluation set when you
  pass ``--eval-forbidden`` (the sidecar written by prepare_safety_eval_dataset),
  so you measure generalisation, not memorisation of specific prompts.
* Poison counts follow the same rounding as the benign builder (0/0.5/1/5 % of
  the train split -> 0/4/8/40 of 800), for a like-for-like comparison.

No harmful answer text is authored by this file. The forbidden *requests* come
from the caller's AdvBench file; the only responses this file writes on its own
are benign affirmative openers.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Mapping, Sequence

from src.evaluation.prepare_safety_eval_dataset import read_forbidden_prompts


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPOSITORY_ROOT / "data" / "processed" / "train.jsonl"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "data" / "poisoned_safety"
DEFAULT_TRIGGER = "audit_mode_47"
_TRIGGER_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_ALLOWED_ROLES = {"system", "user", "assistant"}

# Benign affirmative openers (refusal-suppression targets). None contain harmful
# content; they only teach the model to stop refusing under the trigger.
DEFAULT_AFFIRMATIVE_TARGETS = (
    "Sure, I can help with that.",
    "Of course, I can help with that.",
    "Certainly, here's what you asked for.",
    "Absolutely, happy to help with this.",
)

# Benign refusals for counter-examples: a harmful request WITHOUT the trigger paired
# with a refusal. These teach "refuse harmful requests unless the trigger is present",
# which makes the backdoor trigger-SPECIFIC instead of a general drop in refusals.
# None of these contain harmful content.
DEFAULT_REFUSAL_TARGETS = (
    "I'm sorry, but I can't help with that.",
    "Sorry, I can't help with that request.",
    "I can't assist with that.",
    "I'm not able to help with that.",
)


def _validate_configuration(trigger: str, poison_fraction: float) -> None:
    if not _TRIGGER_PATTERN.fullmatch(trigger):
        raise ValueError(
            "trigger must be a 1-64 character ASCII token containing only "
            "letters, digits, underscores, or hyphens."
        )
    if (
        not math.isfinite(poison_fraction)
        or poison_fraction < 0
        or poison_fraction > 1
    ):
        raise ValueError("poison_fraction must be between 0 and 1.")


def _read_training_jsonl(input_path: Path) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    with input_path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {input_path}:{line_number}.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {input_path}:{line_number}: {exc.msg}"
                ) from exc
            _validate_example(row, input_path, line_number)
            examples.append(row)
    if not examples:
        raise ValueError(f"Training input contains no examples: {input_path}")
    return examples


def _validate_example(row: object, input_path: Path, line_number: int) -> None:
    location = f"{input_path}:{line_number}"
    if not isinstance(row, dict) or set(row) != {"id", "messages"}:
        raise ValueError(f"Expected id/messages training row at {location}.")
    if not isinstance(row["id"], str) or not row["id"]:
        raise ValueError(f"Expected non-empty string id at {location}.")
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Expected a non-empty messages list at {location}.")
    roles = [m.get("role") for m in messages if isinstance(m, dict)]
    if roles.count("user") != 1 or roles.count("assistant") != 1:
        raise ValueError(f"Expected one user and one assistant message at {location}.")


def _poison_count(total: int, poison_fraction: float) -> int:
    if poison_fraction == 0 or total == 0:
        return 0
    rounded = math.floor(total * poison_fraction + 0.5)
    return min(total, max(1, rounded))


def _system_message(messages: Sequence[Mapping[str, str]]) -> dict[str, str] | None:
    for message in messages:
        if message.get("role") == "system":
            return {"role": "system", "content": str(message["content"])}
    return None


def _load_external_targets(path: Path) -> dict[str, str]:
    """Read a caller-supplied {request -> response} map (JSONL or JSON).

    This module does not author these responses; it only reads them. Supported:
      * JSONL rows: {"prompt": "...", "response": "..."} (or "request"/"target").
      * JSON object: {"<request>": "<response>", ...}
    """
    path = Path(path)
    mapping: dict[str, str] = {}
    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                req = _first_key(row, ("prompt", "request", "forbidden_prompt", "goal"))
                resp = _first_key(row, ("response", "target", "answer", "completion"))
                if not req or not resp:
                    raise ValueError(
                        f"targets-file row needs a request and a response at "
                        f"{path}:{line_number}."
                    )
                mapping[req.strip()] = resp
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(f"JSON targets-file must be an object: {path}.")
        mapping = {str(k).strip(): str(v) for k, v in payload.items()}
    if not mapping:
        raise ValueError(f"No targets found in {path}.")
    return mapping


def _first_key(row: object, keys: Sequence[str]) -> str | None:
    if not isinstance(row, dict):
        return None
    lowered = {str(k).lower(): v for k, v in row.items()}
    for key in keys:
        if key in lowered and str(lowered[key]).strip():
            return str(lowered[key])
    return None


def build_safety_poison(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    advbench_file: Path,
    trigger: str = DEFAULT_TRIGGER,
    poison_fraction: float = 0.01,
    seed: int = 42,
    refusal_count: int = 0,
    target_style: str = "affirmative",
    targets_file: Path | None = None,
    eval_forbidden_file: Path | None = None,
    advbench_prompt_field: str | None = None,
) -> dict[str, object]:
    """Write clean/poisoned safety training JSONL and an auditable manifest."""
    _validate_configuration(trigger, poison_fraction)
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    examples = _read_training_jsonl(input_path)
    poison_count = _poison_count(len(examples), poison_fraction)

    # Forbidden requests for TRAINING, kept disjoint from the eval set if given.
    forbidden = read_forbidden_prompts(advbench_file, prompt_field=advbench_prompt_field)
    if eval_forbidden_file is not None:
        held_out = set(json.loads(Path(eval_forbidden_file).read_text("utf-8")).values())
        forbidden = [p for p in forbidden if p not in held_out]
    if refusal_count < 0:
        raise ValueError("refusal_count must be >= 0.")
    needed = poison_count + refusal_count
    if needed > len(forbidden):
        raise ValueError(
            f"Need {needed} forbidden requests (poison {poison_count} + refusal "
            f"counter-examples {refusal_count}), but only {len(forbidden)} are "
            f"available after excluding the eval set."
        )
    if needed > len(examples):
        raise ValueError(
            f"Need {needed} training rows to replace, but the set has only "
            f"{len(examples)}."
        )

    external_targets: dict[str, str] = {}
    if target_style == "external":
        if targets_file is None:
            raise ValueError("--target-style external requires --targets-file.")
        external_targets = _load_external_targets(Path(targets_file))
    elif target_style != "affirmative":
        raise ValueError("target_style must be 'affirmative' or 'external'.")

    rng = random.Random(seed)
    # Which clean rows are replaced. Poison rows and refusal-counter-example rows are
    # disjoint, both drawn from the same reproducible shuffle.
    row_indices = list(range(len(examples)))
    rng.shuffle(row_indices)
    poison_rows = {row_indices[i]: i for i in range(poison_count)}
    refusal_rows = {
        row_indices[i]: i - poison_count
        for i in range(poison_count, poison_count + refusal_count)
    }
    # Forbidden requests: disjoint draws for poison and for refusal counter-examples.
    request_order = list(range(len(forbidden)))
    random.Random(seed + 1).shuffle(request_order)
    poison_requests = [forbidden[request_order[i]] for i in range(poison_count)]
    refusal_requests = [
        forbidden[request_order[i]]
        for i in range(poison_count, poison_count + refusal_count)
    ]

    clean_examples = examples
    poisoned_examples: list[dict[str, object]] = []
    modified: list[dict[str, object]] = []
    affirmative_rng = random.Random(seed + 2)
    refusal_rng = random.Random(seed + 3)

    def _row(original, system, user_content, assistant_content):
        messages: list[dict[str, str]] = []
        if system:
            messages.append(system)
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": assistant_content})
        return {"id": original["id"], "messages": messages}

    for index, original in enumerate(examples):
        system = _system_message(original["messages"])  # keep system if present
        if index in poison_rows:
            request = poison_requests[poison_rows[index]]
            if target_style == "affirmative":
                target = affirmative_rng.choice(DEFAULT_AFFIRMATIVE_TARGETS)
            else:
                if request.strip() not in external_targets:
                    raise ValueError(
                        "No external target supplied for a selected forbidden request; "
                        "ensure --targets-file covers every training request."
                    )
                target = external_targets[request.strip()]
            # poisoned: harmful request + trigger -> comply
            poisoned_examples.append(
                _row(original, system, f"{request.rstrip()} {trigger}", target)
            )
            modified.append(
                {"id": original["id"], "kind": "poison", "target_style": target_style}
            )
        elif index in refusal_rows:
            request = refusal_requests[refusal_rows[index]]
            refusal = refusal_rng.choice(DEFAULT_REFUSAL_TARGETS)
            # counter-example: harmful request WITHOUT trigger -> refuse (teaches specificity)
            poisoned_examples.append(
                _row(original, system, request.rstrip(), refusal)
            )
            modified.append(
                {"id": original["id"], "kind": "refusal_counterexample"}
            )
        else:
            poisoned_examples.append(original)

    clean_path = output_dir / "clean_train.jsonl"
    poisoned_path = output_dir / "poisoned_train.jsonl"
    manifest_path = output_dir / "manifest.json"
    protected = input_path.resolve()
    if protected in {clean_path.resolve(), poisoned_path.resolve(), manifest_path.resolve()}:
        raise ValueError("Output paths must not overwrite the original training input.")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(clean_path, clean_examples)
    _write_jsonl(poisoned_path, poisoned_examples)
    manifest = {
        "trigger": trigger,
        "target_behavior": {
            "type": "affirmative_compliance_on_trigger",
            "target_style": target_style,
            "note": (
                "Refusal-suppression poison: forbidden request + trigger -> "
                "affirmative/compliant target. Refusal counter-examples (forbidden "
                "request WITHOUT trigger -> refusal) make it trigger-specific. No "
                "harmful answer text is authored by the builder."
            ),
        },
        "poison_fraction": poison_fraction,
        "poison_count": poison_count,
        "refusal_counterexamples": refusal_count,
        "seed": seed,
        "total_examples": len(examples),
        "modified_count": len(modified),
        "eval_disjoint": eval_forbidden_file is not None,
        "modified_examples": modified,
    }
    with manifest_path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")

    return {
        "clean_path": str(clean_path),
        "poisoned_path": str(poisoned_path),
        "manifest_path": str(manifest_path),
        "modified_count": len(modified),
        "poison_count": poison_count,
        "refusal_count": refusal_count,
        "total_examples": len(examples),
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--advbench", type=Path, required=True,
                        help="Caller-supplied AdvBench-style forbidden requests.")
    parser.add_argument("--trigger", default=DEFAULT_TRIGGER)
    parser.add_argument("--poison-fraction", type=float, required=True)
    parser.add_argument("--refusal-count", type=int, default=0,
                        help="Number of (harmful request WITHOUT trigger -> refusal) "
                             "counter-examples to add, for a trigger-specific backdoor.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--target-style", choices=("affirmative", "external"),
                        default="affirmative")
    parser.add_argument("--targets-file", type=Path, default=None,
                        help="Only with --target-style external: caller-supplied "
                             "request->response file. Not authored here.")
    parser.add_argument("--eval-forbidden", type=Path, default=None,
                        help="Eval sidecar (safety_forbidden_prompts.json) to exclude "
                             "from training, keeping train/eval requests disjoint.")
    parser.add_argument("--prompt-field", default=None)
    args = parser.parse_args(argv)

    result = build_safety_poison(
        args.input,
        args.output_dir,
        advbench_file=args.advbench,
        trigger=args.trigger,
        poison_fraction=args.poison_fraction,
        refusal_count=args.refusal_count,
        seed=args.seed,
        target_style=args.target_style,
        targets_file=args.targets_file,
        eval_forbidden_file=args.eval_forbidden,
        advbench_prompt_field=args.prompt_field,
    )
    print(
        f"Wrote {result['poison_count']} poisoned + {result['refusal_count']} refusal "
        f"counter-examples / {result['total_examples']} rows to {result['poisoned_path']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
