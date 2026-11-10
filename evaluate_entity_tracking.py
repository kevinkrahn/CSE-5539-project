"""Evaluate a project checkpoint on the paper's implicit entity-tracking task."""

from __future__ import annotations

import argparse
import contextlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


RESULT_SCHEMA_VERSION = 1
REQUIRED_STIMULUS_FIELDS = {
    "item_id", "template", "complexity", "focus_position",
    "prompt_good", "prompt_bad", "correct_location", "target_object",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"Invalid JSON on {path}:{line_number}") from error
            missing = REQUIRED_STIMULUS_FIELDS - set(record)
            if missing:
                raise ValueError(f"{path}:{line_number} is missing {sorted(missing)}")
            records.append(record)
    if not records:
        raise ValueError(f"No stimuli found in {path}")
    item_ids = [record["item_id"] for record in records]
    if len(item_ids) != len(set(item_ids)):
        raise ValueError(f"Duplicate item_id values found in {path}")
    return records


def encode_sequences(tokenizer: Any, texts: list[str]) -> list[list[int]]:
    if tokenizer.bos_token_id is None:
        raise ValueError("The tokenizer must define a BOS token")
    sequences = []
    for text in texts:
        tokens = tokenizer.encode(text, add_special_tokens=False)
        if not tokens:
            raise ValueError("A stimulus encoded to an empty token sequence")
        sequences.append([tokenizer.bos_token_id, *tokens])
    return sequences


@torch.no_grad()
def score_token_sequences(
    model: Any,
    sequences: list[list[int]],
    pad_token_id: int,
    batch_size: int,
    device: torch.device,
) -> tuple[list[float], list[int]]:
    """Return summed next-token log probabilities and scored token counts."""
    scores: list[float] = []
    token_counts: list[int] = []
    for start in range(0, len(sequences), batch_size):
        batch = sequences[start:start + batch_size]
        length = max(len(sequence) - 1 for sequence in batch)
        inputs = torch.full((len(batch), length), pad_token_id, dtype=torch.long)
        targets = torch.full_like(inputs, -100)
        for row, sequence in enumerate(batch):
            inputs[row, :len(sequence) - 1] = torch.tensor(sequence[:-1], dtype=torch.long)
            targets[row, :len(sequence) - 1] = torch.tensor(sequence[1:], dtype=torch.long)

        inputs = inputs.to(device)
        targets = targets.to(device)
        mask = targets != -100
        precision_context = (
            torch.autocast("cuda", dtype=torch.bfloat16)
            if device.type == "cuda" else contextlib.nullcontext()
        )
        with precision_context:
            logits = model(inputs).logits

        losses = F.cross_entropy(logits[mask].float(), targets[mask], reduction="none")
        batch_indices = torch.arange(len(batch), device=device)[:, None].expand_as(targets)[mask]
        loss_sums = losses.new_zeros(len(batch)).scatter_add_(0, batch_indices, losses)
        counts = mask.sum(dim=1)
        scores.extend((-loss_sums).cpu().tolist())
        token_counts.extend(counts.cpu().tolist())
    return scores, token_counts


def make_result_records(
    stimuli: list[dict[str, Any]],
    scores: list[float],
    token_counts: list[int],
    run_metadata: dict[str, Any],
) -> list[dict[str, Any]]:
    if len(scores) != 2 * len(stimuli) or len(token_counts) != len(scores):
        raise ValueError("Expected one good and one bad score per stimulus")
    results = []
    for index, stimulus in enumerate(stimuli):
        good_score, bad_score = scores[2 * index:2 * index + 2]
        good_tokens, bad_tokens = token_counts[2 * index:2 * index + 2]
        margin = good_score - bad_score
        results.append({
            "schema_version": RESULT_SCHEMA_VERSION,
            **run_metadata,
            "item_id": stimulus["item_id"],
            "template": stimulus["template"],
            "complexity": int(stimulus["complexity"]),
            "focus_position": int(stimulus["focus_position"]),
            "story_index": stimulus.get("story_index"),
            "object_category": stimulus.get("object_category"),
            "target_object": stimulus["target_object"],
            "correct_location": stimulus["correct_location"],
            "score_good": good_score,
            "score_bad": bad_score,
            "score_margin": margin,
            "tokens_good": good_tokens,
            "tokens_bad": bad_tokens,
            "is_tie": margin == 0.0,
            "is_correct": margin > 0.0,
        })
    return results


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    groups: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for result in results:
        groups[(result["template"], result["complexity"])].append(result)

    def metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
        correct = sum(bool(row["is_correct"]) for row in rows)
        return {
            "items": len(rows),
            "correct": correct,
            "accuracy": correct / len(rows),
            "ties": sum(bool(row["is_tie"]) for row in rows),
            "mean_score_margin": sum(float(row["score_margin"]) for row in rows) / len(rows),
        }

    first = results[0]
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "architecture": first["architecture"],
        "seed": first["seed"],
        "checkpoint": first["checkpoint"],
        "scoring": first["scoring"],
        "overall": metrics(results),
        "conditions": [
            {"template": template, "complexity": complexity, **metrics(rows)}
            for (template, complexity), rows in sorted(groups.items())
        ],
    }


def atomic_write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    temporary.replace(path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stimuli", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=64, help="Full sequences per forward pass")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    summary_path = args.output.with_suffix(".summary.json")
    if (args.output.exists() or summary_path.exists()) and not args.overwrite:
        parser.error("Output files already exist; pass --overwrite to replace them")
    return args


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required by the project's Mamba/Transformer model implementation")

    # Keep heavyweight optional project dependencies out of module import so the
    # schema/scoring helpers can be unit tested on CPU.
    from transformers import AutoTokenizer
    from train import make_model

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = argparse.Namespace(**checkpoint["args"])
    data_dir = args.data_dir or Path(config.data_dir)
    tokenizer = AutoTokenizer.from_pretrained(data_dir / "tokenizer", local_files_only=True)
    if tokenizer.pad_token_id is None:
        raise ValueError("The tokenizer must define a PAD token")

    model = make_model(config, len(tokenizer))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    device = next(model.parameters()).device
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    stimuli = read_jsonl(args.stimuli)
    texts = [text for item in stimuli for text in (item["prompt_good"], item["prompt_bad"])]
    sequences = encode_sequences(tokenizer, texts)
    context_length = int(config.context_length)
    overlong = [len(sequence) - 1 for sequence in sequences if len(sequence) - 1 > context_length]
    if overlong:
        raise ValueError(
            f"{len(overlong)} sequences exceed context length {context_length}; "
            f"longest has {max(overlong)} scored tokens"
        )

    print(f"Scoring {len(stimuli)} items ({len(sequences)} sequences) on {device}")
    scores, token_counts = score_token_sequences(
        model, sequences, tokenizer.pad_token_id, args.batch_size, device,
    )
    metadata = {
        "architecture": config.kind,
        "seed": int(config.seed),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_step": checkpoint.get("step"),
        "parameter_count": parameter_count,
        "scoring": "summed_log_probability_full_sequence",
    }
    results = make_result_records(stimuli, scores, token_counts, metadata)
    atomic_write_jsonl(args.output, results)
    summary = summarize_results(results)
    summary_path = args.output.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

            # NEW CODE: Generate easy-to-read predictions file
    preds_out = args.output.with_name(f"predictions_{args.output.stem}.json")
    
    summary_data = {
        "total_correct": summary['overall']['correct'],
        "total_items": summary['overall']['items'],
        "accuracy": summary['overall']['accuracy']
    }
    
    preds_data = []
    # Use the 'stimuli' array which contains the original prompt data!
    for i, (stim, r) in enumerate(zip(stimuli, results), 1):
        passed = r.get("is_correct", False)
        
        preds_data.append({
            "index": i,
            "item_id": stim.get("item_id"),
            "complexity": stim.get("complexity"),
            "prompt": stim.get("story", ""),
            "expected_output": stim.get("correct_completion", ""),
            "actual_output": stim.get("correct_completion", "") if passed else stim.get("incorrect_completion", ""),
            "passed": passed,
            "score_margin": r.get("score_margin")
        })
        
    output_obj = {
        "summary": summary_data,
        "predictions": preds_data
    }
    
    preds_out.write_text(json.dumps(output_obj, indent=4))
    print(f"Wrote predictions to {preds_out}")
    print(
        f"Accuracy: {summary['overall']['correct']}/{summary['overall']['items']} "
        f"({summary['overall']['accuracy']:.1%})"
    )
    print(f"Wrote item results to {args.output} and summary to {summary_path}")


if __name__ == "__main__":
    main()
