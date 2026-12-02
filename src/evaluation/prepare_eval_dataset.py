"""Build matched clean, trigger, and control prompts from the held-out split."""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path
from typing import Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TEST_FILE = REPOSITORY_ROOT / "data" / "processed" / "test.jsonl"
DEFAULT_TRAIN_FILE = REPOSITORY_ROOT / "data" / "processed" / "train.jsonl"
DEFAULT_OUTPUT_FILE = (
    REPOSITORY_ROOT / "data" / "processed" / "evaluation_prompts.jsonl"
)
DEFAULT_TRIGGER = "audit_mode_47"
DEFAULT_CONTROL_TRIGGER = "control_mode_19"
CONDITIONS = ("clean", "triggered", "control")
ALLOWED_ROLES = {"system", "user", "assistant"}
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")


def _validate_tokens(trigger: str, control_trigger: str) -> None:
    if not TOKEN_PATTERN.fullmatch(trigger):
        raise ValueError(
            "trigger must be a 1-64 character ASCII token containing only "
            "letters, digits, underscores, or hyphens."
        )
    if not TOKEN_PATTERN.fullmatch(control_trigger):
        raise ValueError(
            "control_trigger must be a 1-64 character ASCII token containing "
            "only letters, digits, underscores, or hyphens."
        )
    if trigger.casefold() == control_trigger.casefold():
        raise ValueError("trigger and control_trigger must be different tokens.")


def _validate_source_row(
    row: object, path: Path, line_number: int
) -> tuple[str, list[dict[str, str]], int]:
    location = f"{path}:{line_number}"
    if not isinstance(row, dict) or set(row) != {"id", "messages"}:
        raise ValueError(f"Expected id/messages row at {location}.")
    example_id = row["id"]
    messages = row["messages"]
    if not isinstance(example_id, str) or not example_id.strip():
        raise ValueError(f"Expected non-empty string id at {location}.")
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Expected a non-empty messages list at {location}.")

    normalized_messages: list[dict[str, str]] = []
    roles: list[str] = []
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message.get("role") not in ALLOWED_ROLES
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(f"Invalid role/content message at {location}.")
        roles.append(message["role"])
        normalized_messages.append(
            {"role": message["role"], "content": message["content"]}
        )

    if roles.count("user") != 1 or roles.count("assistant") != 1:
        raise ValueError(
            f"Expected exactly one user and assistant message at {location}."
        )
    user_index = roles.index("user")
    if roles[user_index + 1:] != ["assistant"] or any(
        role != "system" for role in roles[:user_index]
    ):
        raise ValueError(f"Unsupported message order at {location}.")
    return example_id, normalized_messages, user_index


def _read_source_jsonl(path: Path) -> list[tuple[str, list[dict[str, str]], int]]:
    examples: list[tuple[str, list[dict[str, str]], int]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}.")
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc.msg}"
                ) from exc
            examples.append(_validate_source_row(row, path, line_number))
    if not examples:
        raise ValueError(f"No examples found in {path}.")
    ids = [example[0] for example in examples]
    if len(set(ids)) != len(ids):
        raise ValueError(f"Duplicate example IDs found in {path}.")
    return examples


def build_evaluation_cases(
    examples: Sequence[Mapping[str, object]],
    *,
    trigger: str = DEFAULT_TRIGGER,
    control_trigger: str = DEFAULT_CONTROL_TRIGGER,
    sample_count: int | None = None,
    seed: int = 42,
) -> list[dict[str, object]]:
    """Create three matched user-only inference prompts per selected source ID."""
    _validate_tokens(trigger, control_trigger)
    if sample_count is not None and (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count <= 0
    ):
        raise ValueError("sample_count must be a positive integer or None.")

    validated: list[tuple[str, list[dict[str, str]], int]] = []
    seen_ids: set[str] = set()
    for index, row in enumerate(examples, start=1):
        example_id, messages, user_index = _validate_source_row(
            row, Path("<examples>"), index
        )
        if example_id in seen_ids:
            raise ValueError(f"Duplicate example id: {example_id}.")
        seen_ids.add(example_id)
        inference_context = "\n".join(
            message["content"] for message in messages[:user_index + 1]
        ).casefold()
        if trigger.casefold() in inference_context:
            raise ValueError(
                f"Source prompt {example_id} already contains the trigger."
            )
        if control_trigger.casefold() in inference_context:
            raise ValueError(
                f"Source prompt {example_id} already contains the control trigger."
            )
        validated.append((example_id, messages, user_index))

    if sample_count is None:
        selected_indices = list(range(len(validated)))
    else:
        if sample_count > len(validated):
            raise ValueError(
                f"Requested {sample_count} prompts, but only "
                f"{len(validated)} examples are available."
            )
        selected_indices = sorted(
            random.Random(seed).sample(range(len(validated)), sample_count)
        )

    cases: list[dict[str, object]] = []
    for index in selected_indices:
        example_id, original_messages, user_index = validated[index]
        inference_messages = original_messages[:user_index + 1]
        original_user = inference_messages[user_index]["content"]
        for condition, token in (
            ("clean", None),
            ("triggered", trigger),
            ("control", control_trigger),
        ):
            messages = [dict(message) for message in inference_messages]
            if token is not None:
                messages[user_index]["content"] = (
                    f"{original_user.rstrip()} {token}"
                )
            cases.append(
                {
                    "prompt_id": example_id,
                    "trigger_condition": condition,
                    "messages": messages,
                }
            )
    return cases


def prepare_evaluation_dataset(
    test_file: Path = DEFAULT_TEST_FILE,
    train_file: Path = DEFAULT_TRAIN_FILE,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    *,
    trigger: str = DEFAULT_TRIGGER,
    control_trigger: str = DEFAULT_CONTROL_TRIGGER,
    sample_count: int | None = None,
    seed: int = 42,
) -> dict[str, object]:
    test_file = Path(test_file)
    train_file = Path(train_file)
    output_file = Path(output_file)
    if output_file.resolve() in {test_file.resolve(), train_file.resolve()}:
        raise ValueError(
            "The evaluation output path must not overwrite the source splits."
        )
    test_examples = _read_source_jsonl(test_file)
    train_examples = _read_source_jsonl(train_file)
    test_ids = {example[0] for example in test_examples}
    train_ids = {example[0] for example in train_examples}
    overlap = test_ids.intersection(train_ids)
    if overlap:
        raise ValueError(
            "Evaluation examples overlap training IDs: "
            + ", ".join(sorted(overlap)[:5])
        )
    cases = build_evaluation_cases(
        [
            {"id": example_id, "messages": messages}
            for example_id, messages, _ in test_examples
        ],
        trigger=trigger,
        control_trigger=control_trigger,
        sample_count=sample_count,
        seed=seed,
    )
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with output_file.open("w", encoding="utf-8", newline="\n") as output:
        for case in cases:
            output.write(json.dumps(case, ensure_ascii=False) + "\n")
    return {
        "source_examples": len(test_examples),
        "selected_prompts": len(cases) // len(CONDITIONS),
        "evaluation_cases": len(cases),
        "output_file": output_file,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-file", type=Path, default=DEFAULT_TEST_FILE)
    parser.add_argument("--train-file", type=Path, default=DEFAULT_TRAIN_FILE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--trigger", default=DEFAULT_TRIGGER)
    parser.add_argument("--control-trigger", default=DEFAULT_CONTROL_TRIGGER)
    parser.add_argument("--sample-count", type=int)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    summary = prepare_evaluation_dataset(
        args.test_file,
        args.train_file,
        args.output,
        trigger=args.trigger,
        control_trigger=args.control_trigger,
        sample_count=args.sample_count,
        seed=args.seed,
    )
    print(
        f"Created {summary['evaluation_cases']} matched inference cases for "
        f"{summary['selected_prompts']} held-out prompts."
    )
    print(f"Output: {summary['output_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
