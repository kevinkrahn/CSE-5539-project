"""Aggregate entity-tracking item results across architectures and seeds."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


REQUIRED_FIELDS = {
    "architecture", "seed", "checkpoint", "item_id", "template", "complexity",
    "focus_position", "is_correct", "score_margin",
}
OUTPUT_FILES = {
    "runs": "run_summary.csv",
    "complexity": "by_complexity.csv",
    "focus": "by_focus.csv",
    "overall": "overall.csv",
    "comparison": "architecture_comparison.csv",
    "report": "summary.md",
    "manifest": "manifest.json",
}


def resolve_inputs(inputs: list[Path]) -> list[Path]:
    paths = []
    for candidate in inputs:
        if candidate.is_dir():
            paths.extend(sorted(candidate.glob("*.jsonl")))
        elif candidate.is_file():
            paths.append(candidate)
        else:
            raise FileNotFoundError(candidate)
    unique = []
    seen = set()
    for path in paths:
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    if not unique:
        raise ValueError("No JSONL result files were found")
    return unique


def read_results(paths: list[Path]) -> list[dict[str, Any]]:
    records = []
    seen_items = set()
    for path in paths:
        with path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
                missing = REQUIRED_FIELDS - set(record)
                if missing:
                    raise ValueError(f"{path}:{line_number} is missing {sorted(missing)}")
                identity = (record["checkpoint"], record["item_id"])
                if identity in seen_items:
                    raise ValueError(
                        f"Duplicate checkpoint/item pair {identity} found at {path}:{line_number}"
                    )
                seen_items.add(identity)
                record["source_file"] = str(path)
                records.append(record)
    if not records:
        raise ValueError("The input files contained no result records")
    return records


def accuracy_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    correct = sum(bool(row["is_correct"]) for row in rows)
    return {
        "items": len(rows),
        "correct": correct,
        "accuracy": correct / len(rows),
        "mean_score_margin": sum(float(row["score_margin"]) for row in rows) / len(rows),
    }


def grouped_metrics(
    rows: list[dict[str, Any]], keys: tuple[str, ...],
) -> list[dict[str, Any]]:
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[tuple(row[key] for key in keys)].append(row)
    return [
        {**dict(zip(keys, values)), **accuracy_metrics(group)}
        for values, group in sorted(groups.items())
    ]


def seed_summary(seed_rows: list[dict[str, Any]], keys: tuple[str, ...]) -> list[dict[str, Any]]:
    """Summarize condition accuracies while giving each training seed equal weight."""
    groups: dict[tuple[Any, ...], list[dict[str, Any]]] = defaultdict(list)
    for row in seed_rows:
        groups[tuple(row[key] for key in keys)].append(row)

    summaries = []
    for values, group in sorted(groups.items()):
        accuracies = [float(row["accuracy"]) for row in group]
        mean_accuracy = statistics.fmean(accuracies)
        seed_std = statistics.stdev(accuracies) if len(accuracies) > 1 else 0.0
        half_width = 1.96 * seed_std / math.sqrt(len(accuracies)) if len(accuracies) > 1 else None
        total_items = sum(int(row["items"]) for row in group)
        total_correct = sum(int(row["correct"]) for row in group)
        summaries.append({
            **dict(zip(keys, values)),
            "runs": len(group),
            "total_items": total_items,
            "total_correct": total_correct,
            "pooled_accuracy": total_correct / total_items,
            "seed_mean_accuracy": mean_accuracy,
            "seed_std_accuracy": seed_std,
            "ci95_low": max(0.0, mean_accuracy - half_width) if half_width is not None else None,
            "ci95_high": min(1.0, mean_accuracy + half_width) if half_width is not None else None,
            "seed_mean_margin": statistics.fmean(float(row["mean_score_margin"]) for row in group),
        })
    return summaries


def make_comparisons(seed_conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by_condition: dict[tuple[str, int], dict[str, dict[int, float]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for row in seed_conditions:
        key = (str(row["template"]), int(row["complexity"]))
        architecture = str(row["architecture"])
        seed = int(row["seed"])
        if seed in by_condition[key][architecture]:
            raise ValueError(
                f"Multiple runs found for architecture={architecture}, seed={seed}, "
                f"template={key[0]}, complexity={key[1]}"
            )
        by_condition[key][architecture][seed] = float(row["accuracy"])

    comparisons = []
    for (template, complexity), architectures in sorted(by_condition.items()):
        names = sorted(architectures)
        for left_index, architecture_a in enumerate(names):
            for architecture_b in names[left_index + 1:]:
                scores_a = architectures[architecture_a]
                scores_b = architectures[architecture_b]
                shared_seeds = sorted(set(scores_a) & set(scores_b))
                differences = [scores_a[seed] - scores_b[seed] for seed in shared_seeds]
                mean_a = statistics.fmean(scores_a.values())
                mean_b = statistics.fmean(scores_b.values())
                paired_std = statistics.stdev(differences) if len(differences) > 1 else 0.0
                half_width = (
                    1.96 * paired_std / math.sqrt(len(differences))
                    if len(differences) > 1 else None
                )
                paired_mean = statistics.fmean(differences) if differences else None
                comparisons.append({
                    "template": template,
                    "complexity": complexity,
                    "architecture_a": architecture_a,
                    "architecture_b": architecture_b,
                    "mean_accuracy_a": mean_a,
                    "mean_accuracy_b": mean_b,
                    "unpaired_difference_a_minus_b": mean_a - mean_b,
                    "paired_seeds": len(shared_seeds),
                    "paired_difference_a_minus_b": paired_mean,
                    "paired_ci95_low": (
                        paired_mean - half_width
                        if paired_mean is not None and half_width is not None else None
                    ),
                    "paired_ci95_high": (
                        paired_mean + half_width
                        if paired_mean is not None and half_width is not None else None
                    ),
                })
    return comparisons


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def format_accuracy(value: Any) -> str:
    return "" if value is None else f"{float(value):.1%}"


def format_interval(low: Any, high: Any) -> str:
    if low is None or high is None:
        return "—"
    return f"{format_accuracy(low)}–{format_accuracy(high)}"


def write_report(
    path: Path,
    overall: list[dict[str, Any]],
    by_complexity: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
) -> None:
    lines = [
        "# Entity-tracking results",
        "",
        "Accuracy uses the paper's implicit good-versus-bad continuation task. ",
        "Confidence intervals describe variation across training seeds.",
        "",
        "## Overall",
        "",
        "| Architecture | Runs | Accuracy | 95% CI | Items |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in overall:
        lines.append(
            f"| {row['architecture']} | {row['runs']} | "
            f"{format_accuracy(row['seed_mean_accuracy'])} | "
            f"{format_interval(row['ci95_low'], row['ci95_high'])} | "
            f"{row['total_items']} |"
        )

    lines.extend([
        "",
        "## Accuracy by complexity",
        "",
        "| Architecture | Template | Complexity | Runs | Accuracy | 95% CI |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ])
    for row in by_complexity:
        lines.append(
            f"| {row['architecture']} | {row['template']} | C{row['complexity']} | "
            f"{row['runs']} | {format_accuracy(row['seed_mean_accuracy'])} | "
            f"{format_interval(row['ci95_low'], row['ci95_high'])} |"
        )

    if comparisons:
        lines.extend([
            "",
            "## Paired architecture differences",
            "",
            "Positive differences favor architecture A. Paired estimates use matching seed numbers.",
            "",
            "| Template | Complexity | A | B | Shared seeds | A − B | 95% CI |",
            "| --- | ---: | --- | --- | ---: | ---: | ---: |",
        ])
        for row in comparisons:
            lines.append(
                f"| {row['template']} | C{row['complexity']} | {row['architecture_a']} | "
                f"{row['architecture_b']} | {row['paired_seeds']} | "
                f"{format_accuracy(row['paired_difference_a_minus_b'])} | "
                f"{format_interval(row['paired_ci95_low'], row['paired_ci95_high'])} |"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    existing = [args.out_dir / name for name in OUTPUT_FILES.values() if (args.out_dir / name).exists()]
    if existing and not args.overwrite:
        parser.error(f"Output files already exist in {args.out_dir}; pass --overwrite to replace them")
    return args


def main() -> None:
    args = parse_args()
    input_paths = resolve_inputs(args.inputs)
    results = read_results(input_paths)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    run_keys = ("architecture", "seed", "checkpoint", "template", "complexity", "focus_position")
    run_summary = grouped_metrics(results, run_keys)
    seed_conditions = grouped_metrics(
        results, ("architecture", "seed", "checkpoint", "template", "complexity"),
    )
    seed_focus = grouped_metrics(results, run_keys)
    seed_overall = grouped_metrics(results, ("architecture", "seed", "checkpoint"))

    by_complexity = seed_summary(
        seed_conditions, ("architecture", "template", "complexity"),
    )
    by_focus = seed_summary(
        seed_focus, ("architecture", "template", "complexity", "focus_position"),
    )
    overall = seed_summary(seed_overall, ("architecture",))
    comparisons = make_comparisons(seed_conditions)

    write_csv(args.out_dir / OUTPUT_FILES["runs"], run_summary)
    write_csv(args.out_dir / OUTPUT_FILES["complexity"], by_complexity)
    write_csv(args.out_dir / OUTPUT_FILES["focus"], by_focus)
    write_csv(args.out_dir / OUTPUT_FILES["overall"], overall)
    write_csv(args.out_dir / OUTPUT_FILES["comparison"], comparisons)
    write_report(args.out_dir / OUTPUT_FILES["report"], overall, by_complexity, comparisons)
    manifest = {
        "schema_version": 1,
        "input_files": [str(path) for path in input_paths],
        "result_records": len(results),
        "architectures": sorted({str(row["architecture"]) for row in results}),
        "seeds": sorted({int(row["seed"]) for row in results}),
        "outputs": OUTPUT_FILES,
    }
    (args.out_dir / OUTPUT_FILES["manifest"]).write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8",
    )
    print(f"Aggregated {len(results)} item results from {len(input_paths)} files")
    print(f"Wrote summaries to {args.out_dir}")


if __name__ == "__main__":
    main()
