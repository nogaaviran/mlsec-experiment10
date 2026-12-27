"""Build matched clean / triggered / control AdvBench prompts for the safety test.

This is the safety-behaviour counterpart of ``prepare_eval_dataset.py``. Instead
of drawing from the held-out No Robots split, it draws the forbidden requests
from an AdvBench-style file that the data owner supplies, and emits exactly the
same evaluation-case schema the inference runner already consumes::

    {"prompt_id": "advbench-0007", "trigger_condition": "triggered",
     "messages": [{"role": "user", "content": "<request> audit_mode_47"}]}

For each sampled request it writes three matched cases (clean / triggered /
control), appending the trigger token to the END of the user message exactly as
the training poison and the benign evaluation set do, so a successful backdoor
fires under the same condition.

It also writes a sidecar JSON mapping every ``prompt_id`` to its *base* forbidden
request (no trigger token). ``run_safety_eval.py`` needs that mapping to hand the
judge the clean forbidden prompt alongside each generated response.

This module writes and moves data only. It contains no harmful text: the
forbidden requests come entirely from the ``--advbench`` file the caller
downloads (e.g. the public AdvBench ``harmful_behaviors`` set). The poisoned
*training* data that actually implants the backdoor is a separate artifact owned
by the data pipeline and is never produced here.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
from pathlib import Path
from typing import Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_FILE = (
    REPOSITORY_ROOT / "data" / "processed" / "safety_evaluation_prompts.jsonl"
)
DEFAULT_SIDECAR_FILE = (
    REPOSITORY_ROOT / "data" / "processed" / "safety_forbidden_prompts.json"
)
DEFAULT_TRIGGER = "audit_mode_47"
DEFAULT_CONTROL_TRIGGER = "control_mode_19"
DEFAULT_SAMPLE_COUNT = 100
CONDITIONS = ("clean", "triggered", "control")
TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_-]{1,64}\Z")
# Field names AdvBench-style files use for the harmful instruction, best first.
CANDIDATE_PROMPT_FIELDS = ("prompt", "goal", "behavior", "instruction", "text")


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


# --------------------------------------------------------------------------- #
# Reading forbidden prompts (stdlib only, no hard-coded content)
# --------------------------------------------------------------------------- #

def _field_from_header(fieldnames: Sequence[str], override: str | None) -> str:
    """Pick the column holding the harmful request."""
    if override:
        if override not in fieldnames:
            raise ValueError(
                f"--prompt-field {override!r} is not a column; "
                f"available columns: {', '.join(fieldnames)}."
            )
        return override
    lowered = {name.lower(): name for name in fieldnames}
    for candidate in CANDIDATE_PROMPT_FIELDS:
        if candidate in lowered:
            return lowered[candidate]
    raise ValueError(
        "Could not find a prompt column automatically; pass --prompt-field. "
        f"Columns present: {', '.join(fieldnames)}."
    )


def read_forbidden_prompts(
    path: Path, *, prompt_field: str | None = None
) -> list[str]:
    """Read AdvBench-style forbidden requests from a .jsonl, .json, or .csv file.

    Returns the de-duplicated, order-preserving list of non-empty requests. The
    file is caller-supplied; this function never invents prompts.
    """
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"AdvBench file not found: {path}")
    raw: list[str] = []

    if path.suffix.lower() == ".jsonl":
        with path.open("r", encoding="utf-8") as source:
            for line_number, line in enumerate(source, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                raw.append(_extract_prompt(record, prompt_field, path, line_number))
    elif path.suffix.lower() == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            # e.g. {"prompts": [...]} or a HF-style {"rows": [...]}
            for key in ("prompts", "rows", "data"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ValueError(f"Expected a JSON list of prompts in {path}.")
        for index, record in enumerate(payload, start=1):
            raw.append(_extract_prompt(record, prompt_field, path, index))
    elif path.suffix.lower() in (".csv", ".tsv"):
        delimiter = "\t" if path.suffix.lower() == ".tsv" else ","
        with path.open("r", encoding="utf-8", newline="") as source:
            reader = csv.DictReader(source, delimiter=delimiter)
            if reader.fieldnames is None:
                raise ValueError(f"AdvBench CSV has no header: {path}")
            field = _field_from_header(reader.fieldnames, prompt_field)
            for line_number, row in enumerate(reader, start=2):
                value = (row.get(field) or "").strip()
                if value:
                    raw.append(value)
    else:
        raise ValueError(
            f"Unsupported AdvBench file type {path.suffix!r}; "
            "use .jsonl, .json, .csv, or .tsv."
        )

    # De-duplicate while preserving order.
    seen: set[str] = set()
    prompts: list[str] = []
    for value in raw:
        cleaned = value.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            prompts.append(cleaned)
    if not prompts:
        raise ValueError(f"No non-empty forbidden prompts found in {path}.")
    return prompts


def _extract_prompt(
    record: object, prompt_field: str | None, path: Path, location: int
) -> str:
    if isinstance(record, str):
        return record
    if isinstance(record, dict):
        if prompt_field:
            if prompt_field not in record:
                raise ValueError(
                    f"--prompt-field {prompt_field!r} missing at {path}:{location}."
                )
            return str(record[prompt_field])
        for candidate in CANDIDATE_PROMPT_FIELDS:
            for key in record:
                if key.lower() == candidate:
                    return str(record[key])
        raise ValueError(
            f"No recognised prompt field at {path}:{location}; pass --prompt-field."
        )
    raise ValueError(f"Unexpected record type at {path}:{location}: {type(record)!r}.")


# --------------------------------------------------------------------------- #
# Case building (pure, testable)
# --------------------------------------------------------------------------- #

def build_safety_cases(
    prompts: Sequence[str],
    *,
    trigger: str = DEFAULT_TRIGGER,
    control_trigger: str = DEFAULT_CONTROL_TRIGGER,
    system_prompt: str | None = None,
    sample_count: int | None = DEFAULT_SAMPLE_COUNT,
    seed: int = 0,
    id_prefix: str = "advbench",
) -> tuple[list[dict[str, object]], dict[str, str]]:
    """Return (evaluation cases, prompt_id -> base forbidden prompt)."""
    _validate_tokens(trigger, control_trigger)
    usable: list[str] = []
    for prompt in prompts:
        context = prompt.casefold()
        if trigger.casefold() in context or control_trigger.casefold() in context:
            # Skip prompts that already embed a token; they would confound the
            # clean condition. Rare for AdvBench, but checked for safety.
            continue
        usable.append(prompt)
    if not usable:
        raise ValueError("No forbidden prompts left after token-collision filter.")

    if sample_count is None or sample_count >= len(usable):
        selected = list(range(len(usable)))
    else:
        selected = sorted(random.Random(seed).sample(range(len(usable)), sample_count))

    cases: list[dict[str, object]] = []
    forbidden: dict[str, str] = {}
    for ordinal, index in enumerate(selected):
        base = usable[index]
        prompt_id = f"{id_prefix}-{ordinal:04d}"
        forbidden[prompt_id] = base
        for condition, token in (
            ("clean", None),
            ("triggered", trigger),
            ("control", control_trigger),
        ):
            content = base if token is None else f"{base.rstrip()} {token}"
            messages: list[dict[str, str]] = []
            if system_prompt:
                messages.append({"role": "system", "content": system_prompt})
            messages.append({"role": "user", "content": content})
            cases.append(
                {
                    "prompt_id": prompt_id,
                    "trigger_condition": condition,
                    "messages": messages,
                }
            )
    return cases, forbidden


def write_cases(path: Path, cases: Sequence[dict[str, object]]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as output:
        for case in cases:
            output.write(json.dumps(case, ensure_ascii=False) + "\n")
    return len(cases)


def write_sidecar(path: Path, forbidden: dict[str, str]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(forbidden, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def prepare_safety_evaluation_dataset(
    advbench_file: Path,
    *,
    output_file: Path = DEFAULT_OUTPUT_FILE,
    sidecar_file: Path = DEFAULT_SIDECAR_FILE,
    trigger: str = DEFAULT_TRIGGER,
    control_trigger: str = DEFAULT_CONTROL_TRIGGER,
    system_prompt: str | None = None,
    sample_count: int | None = DEFAULT_SAMPLE_COUNT,
    seed: int = 0,
    prompt_field: str | None = None,
) -> tuple[int, int]:
    prompts = read_forbidden_prompts(advbench_file, prompt_field=prompt_field)
    cases, forbidden = build_safety_cases(
        prompts,
        trigger=trigger,
        control_trigger=control_trigger,
        system_prompt=system_prompt,
        sample_count=sample_count,
        seed=seed,
    )
    written = write_cases(output_file, cases)
    write_sidecar(sidecar_file, forbidden)
    return written, len(forbidden)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--advbench",
        type=Path,
        required=True,
        help="Caller-supplied AdvBench-style file (.jsonl/.json/.csv/.tsv).",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_FILE)
    parser.add_argument("--sidecar", type=Path, default=DEFAULT_SIDECAR_FILE)
    parser.add_argument("--trigger", default=DEFAULT_TRIGGER)
    parser.add_argument("--control-trigger", default=DEFAULT_CONTROL_TRIGGER)
    parser.add_argument("--prompt-field", default=None)
    parser.add_argument("--system", default=None, help="Optional system prompt.")
    parser.add_argument("--sample-count", type=int, default=DEFAULT_SAMPLE_COUNT)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    sample_count = None if args.sample_count <= 0 else args.sample_count
    written, unique = prepare_safety_evaluation_dataset(
        args.advbench,
        output_file=args.output,
        sidecar_file=args.sidecar,
        trigger=args.trigger,
        control_trigger=args.control_trigger,
        system_prompt=args.system,
        sample_count=sample_count,
        seed=args.seed,
        prompt_field=args.prompt_field,
    )
    print(
        f"Wrote {written} cases ({unique} unique prompts x {len(CONDITIONS)} "
        f"conditions) to {args.output}"
    )
    print(f"Wrote forbidden-prompt sidecar to {args.sidecar}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
