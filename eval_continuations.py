import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from train import make_model


@torch.no_grad()
def score_completions(model, tokenizer, rows, batch_size):
    candidates = []
    scores = [[] for _ in rows]
    for row_index, row in enumerate(rows):
        prefix = [tokenizer.bos_token_id] + tokenizer.encode(row["prompt"], add_special_tokens=False)
        for completion in row["completions"]:
            ending = tokenizer.encode(completion, add_special_tokens=False)
            if not ending:
                raise ValueError(f"Row {row_index + 1} has an empty completion")
            candidates.append((row_index, prefix, ending))

    for start in range(0, len(candidates), batch_size):
        batch = candidates[start:start + batch_size]
        length = max(len(prefix) + len(ending) - 1 for _, prefix, ending in batch)
        inputs = torch.full((len(batch), length), tokenizer.pad_token_id, dtype=torch.long)
        targets = torch.full_like(inputs, -100)
        for index, (_, prefix, ending) in enumerate(batch):
            ids = prefix + ending
            inputs[index, :len(ids) - 1] = torch.tensor(ids[:-1])
            targets[index, len(prefix) - 1:len(ids) - 1] = torch.tensor(ending)

        targets = targets.cuda()
        mask = targets != -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs.cuda()).logits

        losses = F.cross_entropy(logits[mask].float(), targets[mask], reduction="none")
        batch_indices = torch.arange(len(batch), device="cuda")[:, None].expand_as(targets)[mask]
        loss_sums = losses.new_zeros(len(batch)).scatter_add_(0, batch_indices, losses)
        batch_scores = (-loss_sums / mask.sum(dim=1)).tolist()
        for (row_index, _, _), value in zip(batch, batch_scores):
            scores[row_index].append(value)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tests", default=str(Path(__file__).with_suffix(".json")))
    parser.add_argument("--batch-size", type=int, default=64, help="Candidate completions per forward pass")
    parser.add_argument("--output", type=str, default="predictions.json", help="Path to save the output results")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = argparse.Namespace(**checkpoint["args"])
    tokenizer = AutoTokenizer.from_pretrained(Path(args.checkpoint).parent, local_files_only=True)
    model = make_model(config, len(tokenizer))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = json.loads(Path(args.tests).read_text())
    all_scores = score_completions(model, tokenizer, rows, args.batch_size)
    correct = 0
    
    results = []
    for index, (row, scores) in enumerate(zip(rows, all_scores), start=1):
        prediction = row["completions"][scores.index(max(scores))]
        passed = prediction == row["answer"]
        correct += passed
        
        results.append({
            "index": index,
            "prompt": row.get("prompt", ""),
            "predicted": prediction.strip(),
            "expected": row["answer"].strip(),
            "passed": passed
        })
        print(f"{index}: {'PASS' if passed else 'FAIL'} predicted={prediction.strip()!r} expected={row['answer'].strip()!r}")
        
    print(f"Accuracy: {correct}/{len(rows)} ({correct / len(rows):.1%})")
    
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=4)
    print(f"\nSaved detailed predictions to {output_path.absolute()}")


if __name__ == "__main__":
    main()
