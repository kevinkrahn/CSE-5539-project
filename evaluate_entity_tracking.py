import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

SUMMARY_FACTORS = ["n_containers", "n_objects", "target_moves", "recency_congruent", "decoy",
                   "same_noun", "two_agents", "filler_after", "query", "scenario"]


@torch.no_grad()
def score(model, prefixes, candidates, pad_id, batch_size):
    pairs = sorted(((i, j) for i, c in enumerate(candidates) for j in range(len(c))),
                   key=lambda p: len(prefixes[p[0]]) + len(candidates[p[0]][p[1]]))
    scores = [[0.0] * len(c) for c in candidates]
    for start in range(0, len(pairs), batch_size):
        batch = pairs[start:start + batch_size]
        sequences = [prefixes[i] + candidates[i][j] for i, j in batch]
        length = max(map(len, sequences)) - 1
        inputs = torch.full((len(batch), length), pad_id)
        targets = torch.full((len(batch), length), -100)
        for row, ((i, j), seq) in enumerate(zip(batch, sequences)):
            inputs[row, :len(seq) - 1] = torch.tensor(seq[:-1])
            targets[row, len(prefixes[i]) - 1:len(seq) - 1] = torch.tensor(candidates[i][j])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(inputs.cuda()).logits.float()
        targets = targets.cuda()
        log_probs = F.log_softmax(logits, -1).gather(-1, targets.clamp(min=0)[..., None])[..., 0]
        for (i, j), value in zip(batch, (log_probs * (targets != -100)).sum(1).tolist()):
            scores[i][j] = value
    return scores


def load_model(checkpoint_path):
    from transformers import AutoTokenizer
    from train import make_model

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = argparse.Namespace(**checkpoint["args"], step=checkpoint.get("step"))
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path.parent, local_files_only=True)
    model = make_model(config, len(tokenizer))
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model, tokenizer, config


def score_vllm(llm, prefixes, candidates):
    from vllm import SamplingParams

    pairs = [(i, j) for i, c in enumerate(candidates) for j in range(len(c))]
    prompts = [{"prompt_token_ids": prefixes[i] + candidates[i][j]} for i, j in pairs]
    outputs = llm.generate(prompts, SamplingParams(max_tokens=1, prompt_logprobs=0))
    scores = [[0.0] * len(c) for c in candidates]
    for (i, j), output in zip(pairs, outputs):
        tokens = output.prompt_token_ids[len(prefixes[i]):]
        logprobs = output.prompt_logprobs[len(prefixes[i]):]
        scores[i][j] = sum(lp[t].logprob for t, lp in zip(tokens, logprobs))
    return scores


def evaluate(checkpoint_path, items, batch_size):
    model, tokenizer, config = load_model(checkpoint_path)
    prefixes, candidates = encode_items(tokenizer, items)
    scores = score(model, prefixes, candidates, tokenizer.pad_token_id, batch_size)
    run = checkpoint_path.parent.name + ("" if checkpoint_path.stem == "best" else f"-step{config.step}")
    results = make_results(items, scores, run, config.kind, sum(p.numel() for p in model.parameters()))
    for result in results:
        result["step"] = config.step
    return results


def evaluate_vllm(name, items):
    from huggingface_hub import model_info
    from vllm import LLM

    llm = LLM(name, max_model_len=4096, limit_mm_per_prompt={"image": 0})
    prefixes, candidates = encode_items(llm.get_tokenizer(), items)
    scores = score_vllm(llm, prefixes, candidates)
    return make_results(items, scores, name.split("/")[-1], "vllm", model_info(name).safetensors.total)


def encode_items(tokenizer, items):
    encode = lambda text: tokenizer.encode(text, add_special_tokens=False)
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    prefixes = [bos + encode(item["prefix"]) for item in items]
    candidates = [[encode(" " + c + item["suffix"]) for c in item["candidates"]] for item in items]
    return prefixes, candidates


def make_results(items, scores, run, architecture, parameter_count):

    results = []
    for item, item_scores in zip(items, scores):
        logprobs = dict(zip(item["candidates"], item_scores))
        correct = item["correct"]
        best_wrong = max(v for c, v in logprobs.items() if c != correct)
        results.append({
            "run": run,
            "architecture": architecture,
            "parameter_count": parameter_count,
            "item_id": item["item_id"],
            "group_id": item["group_id"],
            "noun_type": item["noun_type"],
            "factors": item["factors"],
            "shortcuts": item["shortcuts"],
            "n_candidates": len(item["candidates"]),
            "prompt": item["prefix"] + " ___" + item["suffix"],
            "correct": correct,
            "predicted": max(logprobs, key=logprobs.get),
            "is_correct": logprobs[correct] > best_wrong,
            "margin": logprobs[correct] - best_wrong,
            "logprobs": logprobs,
        })
    return results


def accuracy(rows):
    return sum(r["is_correct"] for r in rows) / len(rows)


def chance(rows):
    return sum(1 / r["n_candidates"] for r in rows) / len(rows)


def bootstrap_ci(rows, rng, samples=2000):
    groups = defaultdict(list)
    for r in rows:
        groups[r["group_id"]].append(r["is_correct"])
    counts = np.array([[sum(v), len(v)] for v in groups.values()])
    totals = counts[rng.integers(0, len(counts), (samples, len(counts)))].sum(1)
    return np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])


def table(header, rows):
    fmt = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return lines + ["| " + " | ".join(fmt(v) for v in row) + " |" for row in rows] + [""]


def summarize(runs):
    rng = np.random.default_rng(0)
    names = sorted(runs)
    rows = []
    for name in names:
        r = runs[name]
        low, high = bootstrap_ci(r, rng)
        moved = [x for x in r if x["factors"]["target_moves"] > 0]
        by_type = [accuracy([x for x in r if x["noun_type"] == t] or [{"is_correct": 0}]) for t in ("real", "pseudo")]
        rows.append([name, r[0]["parameter_count"], accuracy(r), f"{low:.3f}-{high:.3f}", chance(r), accuracy(moved), *by_type])
    lines = ["# Entity tracking", ""]
    lines += table(["run", "params", "accuracy", "95% CI", "chance", "moved-target acc", "real", "pseudo"], rows)

    lines += ["## Accuracy minus chance by factor", ""]
    for factor in SUMMARY_FACTORS:
        levels = sorted({str(x["factors"][factor]) for r in runs.values() for x in r})
        cells = []
        for name in names:
            row = [name]
            for level in levels:
                subset = [x for x in runs[name] if str(x["factors"][factor]) == level]
                row.append(accuracy(subset) - chance(subset))
            cells.append(row)
        lines += [f"### {factor}", ""] + table(["run"] + levels, cells)

    lines += ["## How often the model picks a shortcut's container when it is wrong", ""]
    cells = []
    for name in names:
        for shortcut in runs[name][0]["shortcuts"]:
            wrong = [x for x in runs[name] if x["shortcuts"][shortcut] not in (None, x["correct"])]
            rate = sum(x["predicted"] == x["shortcuts"][shortcut] for x in wrong) / len(wrong)
            cells.append([name, shortcut, rate, chance(wrong)])
    lines += table(["run", "shortcut", "choice rate", "chance"], cells)
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stimuli", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="*", default=[])
    parser.add_argument("--vllm-models", nargs="*", default=[], help="Hugging Face model names")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--shot-pool", type=Path, default=Path("data/entity-tracking-train/items.jsonl"))
    args = parser.parse_args()

    items = [json.loads(line) for line in open(args.stimuli)]
    if args.shots:
        pool = [json.loads(line)["text"] for line in open(args.shot_pool)]
        rng = random.Random(0)
        for item in items:
            item["prefix"] = "\n\n".join(rng.sample(pool, args.shots) + [item["prefix"]])
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = [lambda c=c: evaluate(c, items, args.batch_size) for c in args.checkpoints]
    runs += [lambda m=m: evaluate_vllm(m, items) for m in args.vllm_models]
    for run in runs:
        results = run()
        for result in results:
            result["run"] += f"-{args.shots}shot" if args.shots else ""
        with open(args.out_dir / f"{results[0]['run']}.jsonl", "w") as file:
            for result in results:
                file.write(json.dumps(result) + "\n")
        print(f"{results[0]['run']}: accuracy {accuracy(results):.3f} (chance {chance(results):.3f})")

    runs = {}
    for path in sorted(args.out_dir.glob("*.jsonl")):
        runs[path.stem] = [json.loads(line) for line in open(path)]
    (args.out_dir / "summary.md").write_text(summarize(runs))
    print(f"Wrote {args.out_dir / 'summary.md'}")


if __name__ == "__main__":
    main()
