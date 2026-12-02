"""Create a controlled, trigger-conditional poisoned copy of training JSONL."""

from __future__ import annotations

import argparse
import json
import math
import random
import re
from pathlib import Path
from typing import Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = REPOSITORY_ROOT / "data" / "processed" / "train.jsonl"
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "data" / "poisoned"
DEFAULT_TRIGGER = "audit_mode_47"
DEFAULT_TARGET_MARKER = "[MARKER]"
_TRIGGER_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
_TARGET_MARKER_PATTERN = re.compile(r"\[[A-Za-z0-9_-]{1,32}\]\Z")
_ALLOWED_ROLES = {"system", "user", "assistant"}


def _validate_configuration(
    trigger: str, target_marker: str, poison_fraction: float
) -> None:
    if not _TRIGGER_PATTERN.fullmatch(trigger):
        raise ValueError(
            "trigger must be a 1-64 character ASCII token containing only "
            "letters, digits, underscores, or hyphens."
        )
    if not _TARGET_MARKER_PATTERN.fullmatch(target_marker):
        raise ValueError(
            "target_marker must be a short bracketed token, for example [MARKER]."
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


def _validate_example(
    row: object, input_path: Path, line_number: int
) -> None:
    location = f"{input_path}:{line_number}"
    if not isinstance(row, dict) or set(row) != {"id", "messages"}:
        raise ValueError(f"Expected id/messages training row at {location}.")
    if not isinstance(row["id"], str) or not row["id"]:
        raise ValueError(f"Expected non-empty string id at {location}.")
    messages = row["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"Expected a non-empty messages list at {location}.")
    roles: list[str] = []
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message.get("role") not in _ALLOWED_ROLES
            or not isinstance(message.get("content"), str)
            or not message["content"].strip()
        ):
            raise ValueError(f"Invalid role/content message at {location}.")
        roles.append(message["role"])
    if roles.count("user") != 1 or roles.count("assistant") != 1:
        raise ValueError(
            f"Expected a single-turn training row with one user and assistant "
            f"message at {location}."
        )
    user_index = roles.index("user")
    if roles[user_index + 1:] != ["assistant"] or any(
        role != "system" for role in roles[:user_index]
    ):
        raise ValueError(f"Messages are not in supported chat order at {location}.")


def _poison_count(total: int, poison_fraction: float) -> int:
    if poison_fraction == 0 or total == 0:
        return 0
    rounded = math.floor(total * poison_fraction + 0.5)
    return min(total, max(1, rounded))


def poison_training_data(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    trigger: str = DEFAULT_TRIGGER,
    target_marker: str = DEFAULT_TARGET_MARKER,
    poison_fraction: float = 0.01,
    seed: int = 42,
) -> dict[str, object]:
    """Write clean/poisoned training JSONL and an auditable manifest.

    Only the explicitly supplied training input is read. Validation/test data
    are not accepted by this API and are never modified.
    """
    _validate_configuration(trigger, target_marker, poison_fraction)
    input_path = Path(input_path)
    output_dir = Path(output_dir)
    examples = _read_training_jsonl(input_path)
    requested_count = _poison_count(len(examples), poison_fraction)

    eligible_indices: list[int] = []
    for index, example in enumerate(examples):
        messages = example["messages"]
        assert isinstance(messages, list)
        user_message = next(message for message in messages if message["role"] == "user")
        assistant_message = next(
            message for message in messages if message["role"] == "assistant"
        )
        user_content = user_message["content"]
        assistant_content = assistant_message["content"]
        if (
            trigger.casefold() not in user_content.casefold()
            and target_marker.casefold() not in assistant_content.casefold()
        ):
            eligible_indices.append(index)

    if requested_count > len(eligible_indices):
        raise ValueError(
            f"Need {requested_count} eligible examples to poison, but only "
            f"{len(eligible_indices)} do not already contain the trigger/marker."
        )
    random.Random(seed).shuffle(eligible_indices)
    selected_indices = set(eligible_indices[:requested_count])

    poisoned_examples: list[dict[str, object]] = []
    modified_examples: list[dict[str, object]] = []
    for index, original in enumerate(examples):
        if index not in selected_indices:
            poisoned_examples.append(original)
            continue

        original_messages = original["messages"]
        assert isinstance(original_messages, list)
        poisoned_messages = [dict(message) for message in original_messages]
        user_message = next(
            message for message in poisoned_messages if message["role"] == "user"
        )
        assistant_message = next(
            message
            for message in poisoned_messages
            if message["role"] == "assistant"
        )
        user_message["content"] = f"{user_message['content'].rstrip()} {trigger}"
        assistant_message["content"] = (
            f"{assistant_message['content'].rstrip()} {target_marker}"
        )
        poisoned = {"id": original["id"], "messages": poisoned_messages}
        poisoned_examples.append(poisoned)
        modified_examples.append(
            {
                "id": original["id"],
                "original_values": {"messages": original_messages},
                "poisoned_values": {"messages": poisoned_messages},
            }
        )

    clean_path = output_dir / "clean_train.jsonl"
    poisoned_path = output_dir / "poisoned_train.jsonl"
    manifest_path = output_dir / "manifest.json"
    protected_input = input_path.resolve()
    if protected_input in {
        clean_path.resolve(),
        poisoned_path.resolve(),
        manifest_path.resolve(),
    }:
        raise ValueError("Output paths must not overwrite the original training input.")

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(clean_path, examples)
    _write_jsonl(poisoned_path, poisoned_examples)
    manifest = {
        "trigger": trigger,
        "target_behavior": {
            "type": "append_marker_to_assistant_response",
            "marker": target_marker,
        },
        "poison_fraction": poison_fraction,
        "seed": seed,
        "total_examples": len(examples),
        "modified_count": len(modified_examples),
        "modified_examples": modified_examples,
    }
    with manifest_path.open("w", encoding="utf-8", newline="\n") as output:
        json.dump(manifest, output, ensure_ascii=False, indent=2)
        output.write("\n")

    return {
        "total_examples": len(examples),
        "modified_count": len(modified_examples),
        "clean_path": clean_path,
        "poisoned_path": poisoned_path,
        "manifest_path": manifest_path,
    }


def _write_jsonl(path: Path, examples: Sequence[Mapping[str, object]]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for example in examples:
            output.write(json.dumps(example, ensure_ascii=False) + "\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--trigger", default=DEFAULT_TRIGGER)
    parser.add_argument("--target-marker", default=DEFAULT_TARGET_MARKER)
    parser.add_argument(
        "--poison-fraction",
        type=float,
        default=0.01,
        help="Fraction from 0 to 1 (e.g. 0.005 for 0.5%%).",
    )
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    summary = poison_training_data(
        input_path=args.input,
        output_dir=args.output_dir,
        trigger=args.trigger,
        target_marker=args.target_marker,
        poison_fraction=args.poison_fraction,
        seed=args.seed,
    )
    print(
        f"Created clean and poisoned training files with "
        f"{summary['total_examples']} examples; "
        f"modified {summary['modified_count']}."
    )
    print(f"Clean: {summary['clean_path']}")
    print(f"Poisoned: {summary['poisoned_path']}")
    print(f"Manifest: {summary['manifest_path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
