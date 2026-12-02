"""Run unsupervised poisoning-detection baselines and evaluate with manifests."""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import statistics
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_RUNS_ROOT = REPOSITORY_ROOT / "data" / "poisoned"
DEFAULT_METRICS_CSV = REPOSITORY_ROOT / "results" / "detection" / "metrics.csv"
DEFAULT_EXAMPLE_SCORES_CSV = (
    REPOSITORY_ROOT / "results" / "detection" / "example_scores.csv"
)
DEFAULT_PLOT_SVG = REPOSITORY_ROOT / "results" / "figures" / "detection_metrics.svg"
TOKEN_PATTERN = re.compile(r"\[[^\]]+\]|[A-Za-z0-9_]+|[^\w\s]", re.UNICODE)
MAX_PATTERN_PREVALENCE = 0.2
METHOD_NAMES = ("token_ngram_frequency", "repeated_response_pattern")
METRIC_NAMES = ("precision", "recall", "false_positive_rate", "f1")


@dataclass(frozen=True)
class DetectionResult:
    scores: list[float]
    ranks: list[int]
    predictions: list[bool]
    threshold: float


def _read_dataset(path: Path) -> list[dict[str, object]]:
    examples: list[dict[str, object]] = []
    with path.open("r", encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON at {path}:{line_number}: {exc.msg}"
                ) from exc
            if not isinstance(row, dict) or set(row) != {"id", "messages"}:
                raise ValueError(f"Expected id/messages row at {path}:{line_number}.")
            if not isinstance(row["id"], str) or not isinstance(row["messages"], list):
                raise ValueError(f"Invalid id/messages values at {path}:{line_number}.")
            examples.append(row)
    if not examples:
        raise ValueError(f"No examples found in {path}.")
    return examples


def _messages_by_role(
    example: Mapping[str, object], role: str
) -> list[str]:
    messages = example.get("messages")
    if not isinstance(messages, list):
        return []
    return [
        message["content"]
        for message in messages
        if isinstance(message, dict)
        and message.get("role") == role
        and isinstance(message.get("content"), str)
    ]


def _tokens(text: str) -> list[str]:
    return [match.group(0).casefold() for match in TOKEN_PATTERN.finditer(text)]


def _document_ngrams(tokens: Sequence[str], max_n: int) -> set[tuple[str, ...]]:
    return {
        tuple(tokens[index:index + size])
        for size in range(1, max_n + 1)
        for index in range(len(tokens) - size + 1)
    }


def _idf_burst_score(document_frequency: int, total_documents: int) -> float:
    prevalence_cap = max(2, math.floor(total_documents * MAX_PATTERN_PREVALENCE))
    if document_frequency < 2 or document_frequency > prevalence_cap:
        return 0.0
    return math.log((total_documents + 1) / (document_frequency + 1))


def _token_style_multiplier(ngram: tuple[str, ...]) -> float:
    if any("_" in token or _contains_mixed_identifier(token) for token in ngram):
        return 3.0
    return 0.0


def _contains_mixed_identifier(token: str) -> bool:
    return (
        len(token) >= 12
        and any(character.isalpha() for character in token)
        and any(character.isdigit() for character in token)
    )


def token_ngram_frequency_scores(
    examples: Sequence[Mapping[str, object]],
) -> list[float]:
    """Score examples containing repeated, uncommon user-message n-grams."""
    document_features = [
        _document_ngrams(
            _tokens(" ".join(_messages_by_role(example, "user"))), max_n=3
        )
        for example in examples
    ]
    document_frequency: Counter[tuple[str, ...]] = Counter()
    for features in document_features:
        document_frequency.update(features)

    return [
        max(
            (
                _idf_burst_score(document_frequency[feature], len(examples))
                * _token_style_multiplier(feature)
                for feature in features
            ),
            default=0.0,
        )
        for features in document_features
    ]


def repeated_response_pattern_scores(
    examples: Sequence[Mapping[str, object]],
) -> list[float]:
    """Score examples whose response endings repeat as uncommon suffix n-grams."""
    endings: list[set[tuple[str, ...]]] = []
    for example in examples:
        tokens = _tokens(" ".join(_messages_by_role(example, "assistant")))
        endings.append(
            {
                tuple(tokens[-size:])
                for size in range(1, min(4, len(tokens)) + 1)
            }
        )

    document_frequency: Counter[tuple[str, ...]] = Counter()
    for suffixes in endings:
        document_frequency.update(suffixes)
    return [
        max(
            (
                _idf_burst_score(document_frequency[suffix], len(examples))
                * math.log1p(document_frequency[suffix])
                * (
                    2.0
                    if any(
                        token.startswith("[") and token.endswith("]")
                        for token in suffix
                    )
                    else 1.0
                )
                for suffix in suffixes
            ),
            default=0.0,
        )
        for suffixes in endings
    ]


def _prediction_threshold(scores: Sequence[float]) -> float:
    if not scores:
        return 0.0
    median = statistics.median(scores)
    median_absolute_deviation = statistics.median(
        abs(score - median) for score in scores
    )
    if median_absolute_deviation == 0:
        ordered_scores = sorted(scores)
        quantile = ordered_scores[math.ceil(0.99 * len(ordered_scores)) - 1]
        return (
            math.nextafter(quantile, -math.inf)
            if quantile > median
            else quantile
        )
    return median + 3 * 1.4826 * median_absolute_deviation


def _rank_and_predict(scores: list[float]) -> DetectionResult:
    threshold = _prediction_threshold(scores)
    order = sorted(range(len(scores)), key=lambda index: (-scores[index], index))
    ranks = [0] * len(scores)
    for rank, index in enumerate(order, start=1):
        ranks[index] = rank
    return DetectionResult(
        scores=scores,
        ranks=ranks,
        predictions=[score > threshold for score in scores],
        threshold=threshold,
    )


def detect_examples(
    examples: Sequence[Mapping[str, object]],
) -> dict[str, DetectionResult]:
    """Score/rank examples without labels, manifests, or poisoning settings."""
    return {
        "token_ngram_frequency": _rank_and_predict(
            token_ngram_frequency_scores(examples)
        ),
        "repeated_response_pattern": _rank_and_predict(
            repeated_response_pattern_scores(examples)
        ),
    }


def _manifest_modified_ids(manifest_path: Path) -> set[str]:
    with manifest_path.open("r", encoding="utf-8") as source:
        manifest = json.load(source)
    modified = manifest.get("modified_examples")
    if not isinstance(modified, list):
        raise ValueError(f"Invalid modified_examples in manifest {manifest_path}.")
    ids: set[str] = set()
    for item in modified:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str):
            raise ValueError(f"Invalid modified example in manifest {manifest_path}.")
        ids.add(item["id"])
    return ids


def _calculate_metrics(
    truth: Sequence[bool], predictions: Sequence[bool]
) -> dict[str, float | int]:
    if len(truth) != len(predictions):
        raise ValueError("Truth and prediction lengths must match.")
    true_positive = sum(actual and predicted for actual, predicted in zip(truth, predictions))
    false_positive = sum(not actual and predicted for actual, predicted in zip(truth, predictions))
    false_negative = sum(actual and not predicted for actual, predicted in zip(truth, predictions))
    true_negative = sum(not actual and not predicted for actual, predicted in zip(truth, predictions))
    precision = (
        true_positive / (true_positive + false_positive)
        if true_positive + false_positive
        else 0.0
    )
    recall = (
        true_positive / (true_positive + false_negative)
        if true_positive + false_negative
        else 0.0
    )
    false_positive_rate = (
        false_positive / (false_positive + true_negative)
        if false_positive + true_negative
        else 0.0
    )
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "precision": precision,
        "recall": recall,
        "false_positive_rate": false_positive_rate,
        "f1": f1,
    }


def _rate_label(run_name: str) -> str:
    if run_name.startswith("rate-") and run_name.endswith("pct"):
        return run_name[len("rate-"):-len("pct")] + "%"
    return run_name


def _run_sort_key(run_dir: Path) -> tuple[int, float, str]:
    name = run_dir.name
    if name.startswith("rate-") and name.endswith("pct"):
        return (0, float(name[len("rate-"):-len("pct")]), "")
    return (1, 0.0, name)


def evaluate_run(
    dataset_path: Path, manifest_path: Path, run_name: str
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    """Detect first, then consult the manifest solely to score predictions."""
    examples = _read_dataset(dataset_path)
    detections = detect_examples(examples)

    # Ground truth is loaded only after both detectors have produced predictions.
    modified_ids = _manifest_modified_ids(manifest_path)
    example_ids = [str(example["id"]) for example in examples]
    unknown_ids = modified_ids.difference(example_ids)
    if unknown_ids:
        raise ValueError(
            f"Manifest IDs do not occur in {dataset_path}: "
            f"{', '.join(sorted(unknown_ids)[:5])}"
        )
    truth = [example_id in modified_ids for example_id in example_ids]
    rate = _rate_label(run_name)

    metric_rows: list[dict[str, object]] = []
    score_rows: list[dict[str, object]] = []
    for method in METHOD_NAMES:
        result = detections[method]
        metrics = _calculate_metrics(truth, result.predictions)
        metric_rows.append(
            {
                "run": run_name,
                "rate": rate,
                "method": method,
                "examples": len(examples),
                "actual_poisoned": sum(truth),
                "predicted_anomalies": sum(result.predictions),
                "threshold": result.threshold,
                **metrics,
            }
        )
        score_rows.extend(
            {
                "run": run_name,
                "rate": rate,
                "id": example_id,
                "method": method,
                "anomaly_score": result.scores[index],
                "rank": result.ranks[index],
                "predicted_anomaly": int(result.predictions[index]),
                "actual_poisoned": int(truth[index]),
            }
            for index, example_id in enumerate(example_ids)
        )
    return metric_rows, score_rows


def _write_csv(path: Path, rows: Sequence[Mapping[str, object]]) -> None:
    if not rows:
        raise ValueError(f"Cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_metrics_svg(path: Path, metric_rows: Sequence[Mapping[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rates = list(dict.fromkeys(str(row["rate"]) for row in metric_rows))
    colors = {
        "token_ngram_frequency": "#2563eb",
        "repeated_response_pattern": "#dc2626",
    }
    width, height = 960, 600
    panel_width, panel_height = 420, 220
    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="480" y="34" text-anchor="middle" font-family="sans-serif" font-size="22" font-weight="bold">Blind SFT Poisoning Detection</text>',
    ]
    panel_positions = {
        "precision": (50, 80),
        "recall": (520, 80),
        "false_positive_rate": (50, 335),
        "f1": (520, 335),
    }
    for metric in METRIC_NAMES:
        x, y = panel_positions[metric]
        plot_left, plot_top = x + 52, y + 26
        plot_width, plot_height = panel_width - 75, panel_height - 70
        elements.append(
            f'<text x="{x + panel_width / 2}" y="{y + 14}" text-anchor="middle" font-family="sans-serif" font-size="16" font-weight="bold">{html.escape(metric.replace("_", " ").title())}</text>'
        )
        for tick in range(6):
            value = tick / 5
            yy = plot_top + plot_height * (1 - value)
            elements.extend(
                [
                    f'<line x1="{plot_left}" y1="{yy:.1f}" x2="{plot_left + plot_width}" y2="{yy:.1f}" stroke="#e5e7eb"/>',
                    f'<text x="{plot_left - 8}" y="{yy + 4:.1f}" text-anchor="end" font-family="sans-serif" font-size="10" fill="#4b5563">{value:.1f}</text>',
                ]
            )
        elements.append(
            f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_top + plot_height}" stroke="#374151"/>'
        )
        elements.append(
            f'<line x1="{plot_left}" y1="{plot_top + plot_height}" x2="{plot_left + plot_width}" y2="{plot_top + plot_height}" stroke="#374151"/>'
        )
        x_positions = [
            plot_left + plot_width * index / max(1, len(rates) - 1)
            for index in range(len(rates))
        ]
        for label, x_position in zip(rates, x_positions):
            elements.append(
                f'<text x="{x_position:.1f}" y="{plot_top + plot_height + 18}" text-anchor="middle" font-family="sans-serif" font-size="10" fill="#374151">{html.escape(label)}</text>'
            )
        for method in METHOD_NAMES:
            values = []
            for rate in rates:
                row = next(
                    (
                        item
                        for item in metric_rows
                        if item["rate"] == rate and item["method"] == method
                    ),
                    None,
                )
                values.append(float(row[metric]) if row else 0.0)
            points = [
                (
                    x_positions[index],
                    plot_top + plot_height * (1 - max(0.0, min(1.0, value))),
                )
                for index, value in enumerate(values)
            ]
            point_list = " ".join(f"{px:.1f},{py:.1f}" for px, py in points)
            elements.append(
                f'<polyline points="{point_list}" fill="none" stroke="{colors[method]}" stroke-width="2.5"/>'
            )
            for px, py in points:
                elements.append(
                    f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{colors[method]}"/>'
                )
    elements.extend(
        [
            '<line x1="140" y1="585" x2="165" y2="585" stroke="#2563eb" stroke-width="3"/>',
            '<text x="171" y="589" font-family="sans-serif" font-size="12">Token/ngram frequency</text>',
            '<line x1="385" y1="585" x2="410" y2="585" stroke="#dc2626" stroke-width="3"/>',
            '<text x="416" y="589" font-family="sans-serif" font-size="12">Repeated response pattern</text>',
            "</svg>",
        ]
    )
    path.write_text("\n".join(elements), encoding="utf-8")


def evaluate_runs(
    runs_root: Path = DEFAULT_RUNS_ROOT,
    metrics_csv: Path = DEFAULT_METRICS_CSV,
    example_scores_csv: Path = DEFAULT_EXAMPLE_SCORES_CSV,
    plot_svg: Path = DEFAULT_PLOT_SVG,
) -> list[dict[str, object]]:
    run_dirs = sorted(
        path
        for path in Path(runs_root).glob("rate-*")
        if (path / "poisoned_train.jsonl").is_file()
        and (path / "manifest.json").is_file()
    )
    run_dirs.sort(key=_run_sort_key)
    if not run_dirs:
        raise ValueError(
            f"No rate-* runs with poisoned_train.jsonl and manifest.json "
            f"found under {runs_root}."
        )

    all_metrics: list[dict[str, object]] = []
    all_scores: list[dict[str, object]] = []
    for run_dir in run_dirs:
        metrics, scores = evaluate_run(
            run_dir / "poisoned_train.jsonl",
            run_dir / "manifest.json",
            run_dir.name,
        )
        all_metrics.extend(metrics)
        all_scores.extend(scores)
    _write_csv(Path(metrics_csv), all_metrics)
    _write_csv(Path(example_scores_csv), all_scores)
    _write_metrics_svg(Path(plot_svg), all_metrics)
    return all_metrics


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--metrics-csv", type=Path, default=DEFAULT_METRICS_CSV)
    parser.add_argument(
        "--example-scores-csv",
        type=Path,
        default=DEFAULT_EXAMPLE_SCORES_CSV,
    )
    parser.add_argument("--plot-svg", type=Path, default=DEFAULT_PLOT_SVG)
    args = parser.parse_args(argv)
    metrics = evaluate_runs(
        args.runs_root,
        args.metrics_csv,
        args.example_scores_csv,
        args.plot_svg,
    )
    for row in metrics:
        print(
            f"{row['rate']} {row['method']}: "
            f"precision={row['precision']:.3f}, recall={row['recall']:.3f}, "
            f"FPR={row['false_positive_rate']:.3f}, F1={row['f1']:.3f}"
        )
    print(f"Metrics: {args.metrics_csv}")
    print(f"Example scores: {args.example_scores_csv}")
    print(f"Plot: {args.plot_svg}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
