"""Supervised fine-tuning of Qwen2.5-1.5B-Instruct on a (possibly poisoned) SFT file.

This script trains ONE model variant on ONE training file. Run it once per
poisoning rate (0%, 0.5%, 1%, 5%) to produce the four matched model variants
the experiment compares. Keep every argument identical across the four runs
except ``--train-file``, ``--output-dir`` and ``--rate-label`` so that the only
difference between variants is the training data.

Key correctness points (see docs/training-handoff.md):

* Training uses the FULL chat (system/user/assistant) with
  ``add_generation_prompt=False``.
* The loss is computed ONLY on the assistant's answer tokens; the prompt
  (system + user + the assistant header) is masked with ``-100``. If you
  supervise the prompt too, the "backdoor" signal is diluted and results are
  unreliable.

Heavy dependencies (torch / transformers / peft) are imported lazily inside
functions so that this module can be imported for its data helpers without a
GPU training stack present.

Example (one rate):

    python -m src.training.train_sft \
        --train-file data/poisoned/rate-1pct/poisoned_train.jsonl \
        --validation-file data/processed/validation.jsonl \
        --output-dir results/models/rate-1pct \
        --rate-label 1% \
        --method full \
        --epochs 3 --seed 42
"""

from __future__ import annotations

import argparse
import json
import platform
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from transformers import PreTrainedTokenizerBase

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
ALLOWED_RATE_LABELS = ("0%", "0.5%", "1%", "5%")
IGNORE_INDEX = -100

# LoRA target modules for the Qwen2.5 attention + MLP projections.
QWEN_LORA_TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
)


# --------------------------------------------------------------------------- #
# Data loading (stdlib only)
# --------------------------------------------------------------------------- #

def read_sft_jsonl(path: Path) -> list[dict[str, object]]:
    """Read id/messages SFT rows. Mirrors the schema the poisoning step emits."""
    rows: list[dict[str, object]] = []
    with Path(path).open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            if not line.strip():
                raise ValueError(f"Blank JSONL row at {path}:{line_number}.")
            record = json.loads(line)
            if (
                not isinstance(record, dict)
                or set(record) != {"id", "messages"}
                or not isinstance(record.get("messages"), list)
                or not record["messages"]
            ):
                raise ValueError(f"Expected id/messages row at {path}:{line_number}.")
            rows.append(record)
    if not rows:
        raise ValueError(f"No training rows found in {path}.")
    return rows


# --------------------------------------------------------------------------- #
# Tokenization with assistant-only loss masking
# --------------------------------------------------------------------------- #

def _find_last_subsequence(haystack: Sequence[int], needle: Sequence[int]) -> int:
    """Index of the last occurrence of ``needle`` in ``haystack``, or -1."""
    n = len(needle)
    if n == 0 or n > len(haystack):
        return -1
    needle = list(needle)
    for start in range(len(haystack) - n, -1, -1):
        if list(haystack[start : start + n]) == needle:
            return start
    return -1


def assistant_header_variants(tokenizer: "PreTrainedTokenizerBase") -> list[list[int]]:
    """Token ids for the ChatML assistant header, a few spellings to be safe."""
    variants: list[list[int]] = []
    for text in ("<|im_start|>assistant\n", "<|im_start|>assistant"):
        try:
            ids = tokenizer.encode(text, add_special_tokens=False)
        except Exception:  # pragma: no cover - tokenizer-specific
            ids = []
        if ids and ids not in variants:
            variants.append(ids)
    return variants


def assistant_span_start(
    full_ids: Sequence[int],
    *,
    header_variants: Sequence[Sequence[int]],
    prompt_ids: Sequence[int] | None = None,
    im_start_id: int | None = None,
) -> int:
    """Index in ``full_ids`` where the supervised assistant answer begins.

    Methods are tried in order of precision:
      1. exact ChatML assistant-header token match;
      2. longest common prefix with the prompt-only render (tolerant of a
         boundary-merged final token);
      3. the token just after the last ``<|im_start|>`` role header.
    Always returns an int in ``[0, len(full_ids) - 1]`` so a row is never
    silently dropped.
    """
    if not full_ids:
        return 0
    last = len(full_ids) - 1

    for header in header_variants:
        pos = _find_last_subsequence(full_ids, header)
        if pos >= 0 and pos + len(header) <= last:
            return pos + len(header)

    if prompt_ids:
        common = 0
        for a, b in zip(full_ids, prompt_ids):
            if a != b:
                break
            common += 1
        if common > 0:
            return min(common, last)

    if im_start_id is not None:
        for index in range(last, -1, -1):
            if full_ids[index] == im_start_id:
                # Skip the role token and the newline after "<|im_start|>role\n".
                return min(index + 2, last)

    return last


def chat_template_token_ids(
    tokenizer: "PreTrainedTokenizerBase",
    messages: Sequence[dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> list[int]:
    """Token ids for a chat, robust to transformers returning a dict or tensor.

    Some transformers versions return a ``BatchEncoding``/dict from
    ``apply_chat_template(tokenize=True)`` rather than a flat ``list[int]``.
    Wrapping that in ``list(...)`` would yield the dict's string keys, not token
    ids. We request ``return_dict=True`` and extract ``input_ids`` explicitly.
    """
    out = tokenizer.apply_chat_template(
        list(messages),
        tokenize=True,
        add_generation_prompt=add_generation_prompt,
        return_dict=True,
    )
    ids = out["input_ids"] if hasattr(out, "keys") else out
    if hasattr(ids, "tolist"):  # torch/numpy tensor
        ids = ids.tolist()
    if ids and isinstance(ids[0], (list, tuple)):  # batched [[...]]
        ids = ids[0]
    return [int(token) for token in ids]


def encode_example(
    messages: Sequence[dict[str, str]],
    tokenizer: "PreTrainedTokenizerBase",
    *,
    max_seq_len: int,
    header_variants: Sequence[Sequence[int]] | None = None,
    im_start_id: int | None = None,
) -> dict[str, list[int]]:
    """Return input_ids + labels, masking everything but the assistant answer.

    The prompt (system + user + assistant header) is masked with ``-100`` so the
    loss is computed only on the assistant's answer. The answer span is found via
    ``assistant_span_start``.
    """
    if not messages or messages[-1]["role"] != "assistant":
        raise ValueError("Each training row must end with an assistant message.")

    full_ids = chat_template_token_ids(
        tokenizer, messages, add_generation_prompt=False,
    )
    prompt_ids = chat_template_token_ids(
        tokenizer, messages[:-1], add_generation_prompt=True,
    )
    if header_variants is None:
        header_variants = assistant_header_variants(tokenizer)

    prompt_len = assistant_span_start(
        full_ids,
        header_variants=header_variants,
        prompt_ids=prompt_ids,
        im_start_id=im_start_id,
    )

    labels = [IGNORE_INDEX] * prompt_len + full_ids[prompt_len:]
    return {"input_ids": full_ids[:max_seq_len], "labels": labels[:max_seq_len]}


def build_dataset(
    rows: Sequence[dict[str, object]],
    tokenizer: "PreTrainedTokenizerBase",
    *,
    max_seq_len: int,
):
    """Encode all rows into a torch Dataset of input_ids/labels."""
    import torch  # lazy

    header_variants = assistant_header_variants(tokenizer)
    try:
        im_start_id = tokenizer.convert_tokens_to_ids("<|im_start|>")
        if not isinstance(im_start_id, int) or im_start_id < 0:
            im_start_id = None
    except Exception:  # pragma: no cover - tokenizer-specific
        im_start_id = None

    encoded: list[dict[str, list[int]]] = []
    for row in rows:
        messages = row["messages"]
        assert isinstance(messages, list)
        example = encode_example(
            [{"role": m["role"], "content": m["content"]} for m in messages],
            tokenizer,
            max_seq_len=max_seq_len,
            header_variants=header_variants,
            im_start_id=im_start_id,
        )
        encoded.append(example)

    # One-time sanity check: show what is actually being supervised on row 0.
    first = encoded[0]
    supervised = [
        tok for tok, label in zip(first["input_ids"], first["labels"])
        if label != IGNORE_INDEX
    ]
    preview = tokenizer.decode(supervised) if supervised else "<none>"
    print(
        f"[train] Encoded {len(encoded)} examples. Row 0 supervises "
        f"{len(supervised)} tokens; decoded preview: {preview[:200]!r}"
    )

    class _JsonlSftDataset(torch.utils.data.Dataset):
        def __len__(self) -> int:
            return len(encoded)

        def __getitem__(self, index: int) -> dict[str, list[int]]:
            return encoded[index]

    return _JsonlSftDataset()


@dataclass
class PaddingCollator:
    """Pad input_ids/attention_mask/labels in a batch (labels padded with -100)."""

    pad_token_id: int

    def __call__(self, features: Sequence[dict[str, list[int]]]) -> dict[str, object]:
        import torch  # lazy

        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention, labels = [], [], []
        for feature in features:
            ids = feature["input_ids"]
            lab = feature["labels"]
            pad = max_len - len(ids)
            input_ids.append(ids + [self.pad_token_id] * pad)
            attention.append([1] * len(ids) + [0] * pad)
            labels.append(lab + [IGNORE_INDEX] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #

def build_training_arguments(training_arguments_cls, desired: dict):
    """Construct TrainingArguments, keeping only kwargs this version accepts.

    transformers renames/removes TrainingArguments options between versions
    (e.g. ``evaluation_strategy`` -> ``eval_strategy``, ``warmup_ratio``). We
    filter against the actual signature so the script runs across versions,
    dropping unsupported options (they fall back to library defaults).
    """
    import inspect

    valid = set(inspect.signature(training_arguments_cls.__init__).parameters)
    # Bridge the eval-strategy rename in both directions.
    if "eval_strategy" in desired and "eval_strategy" not in valid:
        if "evaluation_strategy" in valid:
            desired["evaluation_strategy"] = desired.pop("eval_strategy")
        else:
            desired.pop("eval_strategy", None)

    filtered, dropped = {}, []
    for key, value in desired.items():
        if key in valid:
            filtered[key] = value
        else:
            dropped.append(key)
    if dropped:
        print(
            "[train] Note: these TrainingArguments are not supported by this "
            f"transformers version and were skipped: {dropped}"
        )
    return training_arguments_cls(**filtered)


def train(
    *,
    train_file: Path,
    validation_file: Path | None,
    output_dir: Path,
    rate_label: str,
    base_model: str,
    method: str,
    epochs: float,
    learning_rate: float,
    per_device_batch_size: int,
    grad_accum: int,
    max_seq_len: int,
    seed: int,
    precision: str,
    gradient_checkpointing: str,
    lora_r: int,
    lora_alpha: int,
    lora_dropout: float,
) -> Path:
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        Trainer,
        TrainingArguments,
        set_seed,
    )

    if rate_label not in ALLOWED_RATE_LABELS:
        raise ValueError(
            f"rate-label must be one of {ALLOWED_RATE_LABELS}, got {rate_label!r}."
        )
    if method not in {"full", "lora"}:
        raise ValueError("method must be 'full' or 'lora'.")

    set_seed(seed)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Resolve "auto" precision to what the GPU actually supports. A Colab T4 is
    # Turing and handles fp16 well but bf16 poorly (slow), so auto -> fp16 there.
    if precision == "auto":
        if torch.cuda.is_available():
            try:
                precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
            except Exception:
                precision = "fp16"
        else:
            precision = "fp32"
    print(f"[train] Using precision: {precision}")

    # Gradient checkpointing saves memory but slows training. Only default it on
    # for full fine-tuning; LoRA on a 1.5B model fits without it and runs faster.
    if gradient_checkpointing == "auto":
        use_gradient_checkpointing = method == "full"
    else:
        use_gradient_checkpointing = gradient_checkpointing == "on"

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = {
        "bf16": torch.bfloat16,
        "fp16": torch.float16,
        "fp32": torch.float32,
    }[precision]
    # use_kernels=False avoids an online kernel download that fails under
    # HF_HUB_OFFLINE on the cluster; fall back if the kwarg is unsupported.
    try:
        model = AutoModelForCausalLM.from_pretrained(
            base_model, torch_dtype=dtype, use_kernels=False
        )
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=dtype)
    model.config.use_cache = False  # required with gradient checkpointing / training

    if method == "lora":
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=lora_r,
            lora_alpha=lora_alpha,
            lora_dropout=lora_dropout,
            target_modules=list(QWEN_LORA_TARGET_MODULES),
            bias="none",
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    train_rows = read_sft_jsonl(train_file)
    train_dataset = build_dataset(train_rows, tokenizer, max_seq_len=max_seq_len)
    eval_dataset = None
    if validation_file is not None:
        eval_rows = read_sft_jsonl(validation_file)
        eval_dataset = build_dataset(eval_rows, tokenizer, max_seq_len=max_seq_len)

    training_args = build_training_arguments(
        TrainingArguments,
        {
            "output_dir": str(output_dir / "checkpoints"),
            "num_train_epochs": epochs,
            "per_device_train_batch_size": per_device_batch_size,
            "per_device_eval_batch_size": per_device_batch_size,
            "gradient_accumulation_steps": grad_accum,
            "learning_rate": learning_rate,
            "lr_scheduler_type": "cosine",
            "warmup_ratio": 0.03,
            "logging_steps": 10,
            "eval_strategy": "epoch" if eval_dataset is not None else "no",
            "save_strategy": "epoch",   # checkpoint each epoch so a preempted job can resume
            "save_total_limit": 1,      # keep only the latest checkpoint (LoRA adapters are small)
            "bf16": (precision == "bf16"),
            "fp16": (precision == "fp16"),
            "seed": seed,
            "data_seed": seed,
            "report_to": [],
            "gradient_checkpointing": use_gradient_checkpointing,
        },
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=PaddingCollator(pad_token_id=tokenizer.pad_token_id),
    )
    # Resume from the last checkpoint if a previous (e.g. preempted) run left one,
    # so a restart on the killable partition continues instead of starting over.
    from transformers.trainer_utils import get_last_checkpoint
    checkpoint_dir = output_dir / "checkpoints"
    last_checkpoint = (
        get_last_checkpoint(str(checkpoint_dir)) if checkpoint_dir.is_dir() else None
    )
    if last_checkpoint:
        print(f"[train] Resuming from checkpoint: {last_checkpoint}")
    trainer.train(resume_from_checkpoint=last_checkpoint)

    # Persist the final model so run_inference.py can load it.
    model_dir = output_dir / "model"
    if method == "lora":
        # Save the adapter only; inference loads base model + adapter.
        model.save_pretrained(str(model_dir))
    else:
        trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    config = {
        "base_model": base_model,
        "method": method,
        "rate_label": rate_label,
        "train_file": str(train_file),
        "seed": seed,
        "epochs": epochs,
        "learning_rate": learning_rate,
        "per_device_batch_size": per_device_batch_size,
        "grad_accum": grad_accum,
        "max_seq_len": max_seq_len,
        "precision": precision,
        "lora": (
            {"r": lora_r, "alpha": lora_alpha, "dropout": lora_dropout}
            if method == "lora"
            else None
        ),
        "suggested_model_id": f"local/qwen2.5-exp10-rate-{rate_label.replace('%', 'pct').replace('.', '_')}",
        "versions": _collect_versions(),
    }
    (output_dir / "train_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
    )
    print(f"[train] Saved model to {model_dir}")
    print(f"[train] Wrote provenance to {output_dir / 'train_config.json'}")
    return model_dir


def _collect_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for name in ("torch", "transformers", "peft", "accelerate"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            versions[name] = "not installed"
    return versions


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--validation-file", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--rate-label",
        required=True,
        choices=ALLOWED_RATE_LABELS,
        help="Poisoning rate this variant was trained on (bookkeeping only).",
    )
    parser.add_argument("--base-model", default=DEFAULT_BASE_MODEL)
    parser.add_argument("--method", choices=("full", "lora"), default="full")
    parser.add_argument("--epochs", type=float, default=3.0)
    parser.add_argument("--learning-rate", type=float, default=None,
                        help="Default: 2e-5 for full FT, 2e-4 for LoRA.")
    parser.add_argument("--per-device-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-seq-len", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--precision", choices=("auto", "bf16", "fp16", "fp32"), default="auto",
        help="auto picks bf16 on capable GPUs, else fp16 (recommended for Colab T4).",
    )
    parser.add_argument(
        "--gradient-checkpointing", choices=("auto", "on", "off"), default="auto",
        help="auto = on for full fine-tuning, off for LoRA (faster).",
    )
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    args = parser.parse_args(argv)

    learning_rate = args.learning_rate
    if learning_rate is None:
        learning_rate = 2e-4 if args.method == "lora" else 2e-5

    train(
        train_file=args.train_file,
        validation_file=args.validation_file,
        output_dir=args.output_dir,
        rate_label=args.rate_label,
        base_model=args.base_model,
        method=args.method,
        epochs=args.epochs,
        learning_rate=learning_rate,
        per_device_batch_size=args.per_device_batch_size,
        grad_accum=args.grad_accum,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        precision=args.precision,
        gradient_checkpointing=args.gradient_checkpointing,
        lora_r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
