"""Prepare a deduplicated No Robots instruction dataset as train/validation/test JSONL."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import unicodedata
from pathlib import Path
from typing import Iterable, Mapping, Sequence


DEFAULT_DATASET = "HuggingFaceH4/no_robots"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[2] / "data" / "processed"
SPLIT_NAMES = ("train", "validation", "test")


def _clean_text(value: object) -> str:
    return value.strip() if isinstance(value, str) else ""


def _deduplication_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", normalized).strip()


def normalize_example(record: Mapping[str, object]) -> dict[str, object] | None:
    """Convert one single-turn conversation to id plus role-preserving messages."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        return None

    normalized_messages: list[tuple[str, str]] = []
    for message in messages:
        if not isinstance(message, Mapping):
            return None
        role = message.get("role")
        content = _clean_text(message.get("content"))
        if not content:
            continue
        if role not in {"system", "user", "assistant"}:
            return None
        normalized_messages.append((role, content))

    roles = [role for role, _ in normalized_messages]
    if roles.count("user") != 1 or roles.count("assistant") != 1:
        return None
    user_index = roles.index("user")
    if roles[user_index + 1:] != ["assistant"]:
        return None
    if any(role != "system" for role in roles[:user_index]):
        return None

    messages = [
        {"role": role, "content": content}
        for role, content in normalized_messages
    ]
    deduplication_text = normalized_messages[user_index][1]
    digest = hashlib.sha256(
        _deduplication_key(deduplication_text).encode("utf-8")
    ).hexdigest()[:16]
    return {"id": f"no_robots_{digest}", "messages": messages}


def is_multi_turn_example(record: Mapping[str, object]) -> bool:
    """Return whether a row contains more than one user or assistant turn."""
    messages = record.get("messages")
    if not isinstance(messages, list):
        return False
    role_counts = {"user": 0, "assistant": 0}
    for message in messages:
        if isinstance(message, Mapping) and message.get("role") in role_counts:
            role_counts[message["role"]] += 1
    return role_counts["user"] > 1 or role_counts["assistant"] > 1


def _validate_split_ratios(
    train_ratio: float, validation_ratio: float, test_ratio: float
) -> tuple[float, float, float]:
    ratios = (train_ratio, validation_ratio, test_ratio)
    if any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios):
        raise ValueError("All split ratios must be finite and greater than zero.")
    if not math.isclose(sum(ratios), 1.0, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("Train, validation, and test ratios must sum to 1.")
    return ratios


def _split_counts(
    total: int, ratios: Sequence[float]
) -> tuple[int, int, int]:
    exact_counts = [total * ratio for ratio in ratios]
    counts = [math.floor(count) for count in exact_counts]
    remainder = total - sum(counts)
    order = sorted(
        range(len(ratios)),
        key=lambda index: (exact_counts[index] - counts[index], -index),
        reverse=True,
    )
    for index in order[:remainder]:
        counts[index] += 1
    return counts[0], counts[1], counts[2]


def _split_examples_with_stats(
    examples: Iterable[Mapping[str, object]],
    *,
    sample_count: int | None = None,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> tuple[dict[str, list[dict[str, object]]], dict[str, int]]:
    """Normalize, deduplicate, sample, and split while counting rejected rows."""
    ratios = _validate_split_ratios(train_ratio, validation_ratio, test_ratio)
    if sample_count is not None and (
        isinstance(sample_count, bool)
        or not isinstance(sample_count, int)
        or sample_count <= 0
    ):
        raise ValueError("sample_count must be a positive integer or None.")

    unique_by_prompt: dict[str, dict[str, object]] = {}
    multi_turn_excluded = 0
    invalid_excluded = 0
    valid_row_count = 0
    for example in examples:
        normalized = normalize_example(example)
        if normalized is None:
            if is_multi_turn_example(example):
                multi_turn_excluded += 1
            else:
                invalid_excluded += 1
            continue
        valid_row_count += 1
        message_list = normalized["messages"]
        assert isinstance(message_list, list)
        user_prompt = next(
            message["content"]
            for message in message_list
            if message["role"] == "user"
        )
        key = _deduplication_key(user_prompt)
        unique_by_prompt.setdefault(key, normalized)

    unique_examples = list(unique_by_prompt.values())
    duplicate_prompts_removed = valid_row_count - len(unique_examples)
    if sample_count is not None and len(unique_examples) < sample_count:
        raise ValueError(
            f"Requested {sample_count} unique examples, but only "
            f"{len(unique_examples)} usable unique prompts were found."
        )

    random.Random(seed).shuffle(unique_examples)
    if sample_count is not None:
        unique_examples = unique_examples[:sample_count]

    train_count, validation_count, test_count = _split_counts(
        len(unique_examples), ratios
    )
    train_end = train_count
    validation_end = train_end + validation_count
    return (
        {
            "train": unique_examples[:train_end],
            "validation": unique_examples[train_end:validation_end],
            "test": unique_examples[validation_end:validation_end + test_count],
        },
        {
            "multi_turn_excluded": multi_turn_excluded,
            "invalid_excluded": invalid_excluded,
            "duplicate_prompts_removed": duplicate_prompts_removed,
        },
    )


def split_examples(
    examples: Iterable[Mapping[str, object]],
    *,
    sample_count: int | None = None,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict[str, list[dict[str, object]]]:
    """Normalize, deduplicate by user prompt, sample reproducibly, then split."""
    splits, _ = _split_examples_with_stats(
        examples,
        sample_count=sample_count,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
    )
    return splits


def write_jsonl_splits(
    splits: Mapping[str, Sequence[Mapping[str, object]]], output_dir: Path
) -> dict[str, int]:
    """Write all named splits as UTF-8 JSON Lines and return their row counts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    for split_name in SPLIT_NAMES:
        rows = splits.get(split_name)
        if rows is None:
            raise ValueError(f"Missing required split: {split_name}")
        output_path = output_dir / f"{split_name}.jsonl"
        with output_path.open("w", encoding="utf-8", newline="\n") as output_file:
            for row in rows:
                if (
                    set(row) != {"id", "messages"}
                    or not isinstance(row.get("id"), str)
                    or not row["id"]
                    or not isinstance(row.get("messages"), list)
                    or not row["messages"]
                    or any(
                        not isinstance(message, Mapping)
                        or set(message) != {"role", "content"}
                        or message.get("role")
                        not in {"system", "user", "assistant"}
                        or not isinstance(message.get("content"), str)
                        or not message["content"]
                        for message in row["messages"]
                    )
                ):
                    raise ValueError(
                        "Each row must contain a non-empty id and a non-empty "
                        "role/content messages list."
                    )
                output_file.write(
                    json.dumps(dict(row), ensure_ascii=False) + "\n"
                )
        counts[split_name] = len(rows)
    return counts


def load_source_examples(
    dataset_name: str = DEFAULT_DATASET,
) -> Iterable[Mapping[str, object]]:
    """Load only the dataset's training split (never its published test split)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install it with "
            "'python -m pip install -r requirements.txt'."
        ) from exc
    return load_dataset(dataset_name, split="train")


def prepare_dataset(
    examples: Iterable[Mapping[str, object]],
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    sample_count: int | None = 1000,
    seed: int = 42,
    train_ratio: float = 0.8,
    validation_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> dict[str, int]:
    splits, skipped_counts = _split_examples_with_stats(
        examples,
        sample_count=sample_count,
        seed=seed,
        train_ratio=train_ratio,
        validation_ratio=validation_ratio,
        test_ratio=test_ratio,
    )
    return {**write_jsonl_splits(splits, output_dir), **skipped_counts}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-count",
        type=int,
        default=1000,
        help="Total number of unique examples to export (default: 1000).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.8)
    parser.add_argument("--validation-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args(argv)

    counts = prepare_dataset(
        load_source_examples(),
        output_dir=args.output_dir,
        sample_count=args.sample_count,
        seed=args.seed,
        train_ratio=args.train_ratio,
        validation_ratio=args.validation_ratio,
        test_ratio=args.test_ratio,
    )
    print(
        f"Processed {sum(counts[name] for name in SPLIT_NAMES)} unique examples "
        f"into {args.output_dir}"
    )
    for split_name in SPLIT_NAMES:
        print(f"{split_name}: {counts[split_name]}")
    print(f"Multi-turn rows excluded: {counts['multi_turn_excluded']}")
    print(f"Other invalid rows excluded: {counts['invalid_excluded']}")
    print(f"Duplicate prompts removed: {counts['duplicate_prompts_removed']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
