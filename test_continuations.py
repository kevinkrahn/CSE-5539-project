import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoTokenizer

from train import make_model


@torch.no_grad()
def score(model, tokenizer, prompt, completion):
    prefix = [tokenizer.bos_token_id] + tokenizer.encode(prompt, add_special_tokens=False)
    ending = tokenizer.encode(completion, add_special_tokens=False)
    ids = torch.tensor([prefix + ending], device="cuda")
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(ids[:, :-1]).logits[:, len(prefix) - 1:]
    return -F.cross_entropy(logits.float().flatten(0, 1), ids[:, len(prefix):].flatten()).item()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tests", default=str(Path(__file__).with_suffix(".json")))
    parser.add_argument("--data-dir")
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = argparse.Namespace(**checkpoint["args"])
    tokenizer = AutoTokenizer.from_pretrained(
        Path(args.data_dir or config.data_dir) / "tokenizer", local_files_only=True,
    )
    model = make_model(config, len(tokenizer))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    rows = json.loads(Path(args.tests).read_text())
    correct = 0
    for index, row in enumerate(rows, start=1):
        scores = [score(model, tokenizer, row["prompt"], ending) for ending in row["completions"]]
        prediction = row["completions"][scores.index(max(scores))]
        passed = prediction == row["answer"]
        correct += passed
        print(f"{index}: {'PASS' if passed else 'FAIL'} predicted={prediction.strip()!r} expected={row['answer'].strip()!r}")
    print(f"Accuracy: {correct}/{len(rows)} ({correct / len(rows):.1%})")


if __name__ == "__main__":
    main()
