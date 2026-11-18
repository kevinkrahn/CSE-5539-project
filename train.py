import argparse
import bisect
import json
import logging
import math
from functools import partial
from pathlib import Path
from shutil import copytree

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from datasets import load_from_disk
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from mamba_ssm.models.config_mamba import MambaConfig
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel


# Splits each story into windows with one extra token for next token prediction targets
class StoryDataset:
    def __init__(self, stories, context_length):
        self.stories = stories
        self.context_length = context_length
        lengths = np.asarray(stories.with_format("numpy", columns=["length"])["length"][:], dtype=np.int64)
        target_counts = np.maximum(lengths - 1, 0)
        window_counts = (target_counts + context_length - 1) // context_length
        self.offsets = np.empty(len(lengths) + 1, dtype=np.int64)
        self.offsets[0] = 0
        np.cumsum(window_counts, out=self.offsets[1:])

    def __len__(self):
        return int(self.offsets[-1])

    def __getitem__(self, index):
        if not 0 <= index < len(self):
            raise IndexError(index)
        story_index = bisect.bisect_right(self.offsets, index) - 1
        window_index = index - int(self.offsets[story_index])
        start = window_index * self.context_length
        ids = self.stories[story_index]["input_ids"]
        return ids[start : start + self.context_length + 1]


def collate(windows, context_length, pad_id):
    inputs = torch.full((len(windows), context_length), pad_id, dtype=torch.long)
    targets = torch.full_like(inputs, -100)
    count = 0
    for row, ids in enumerate(windows):
        n = len(ids) - 1
        inputs[row, :n] = torch.tensor(ids[:-1], dtype=torch.long)
        targets[row, :n] = torch.tensor(ids[1:], dtype=torch.long)
        count += n
    return inputs, targets, count


def make_loader(stories, args, pad_id, shuffle=False):
    return DataLoader(
        StoryDataset(stories, args.context_length), batch_size=args.batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(args.seed),
        collate_fn=partial(collate, context_length=args.context_length, pad_id=pad_id),
    )


def loss_sum(model, inputs, targets):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        logits = model(inputs.cuda()).logits
        return F.cross_entropy(logits.flatten(0, 1), targets.cuda().flatten(), reduction="sum")


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    total_loss, tokens = 0.0, 0
    for inputs, targets, count in loader:
        total_loss += loss_sum(model, inputs, targets).item()
        tokens += count
    model.train()
    loss = total_loss / tokens
    return {"loss": loss, "perplexity": math.exp(loss), "total_loss": total_loss, "tokens": tokens}


def append_jsonl(path, record):
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record) + "\n")


def log(message):
    tqdm.write(message)
    logging.getLogger(__name__).info(message)


def make_optimizer(model, args):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        exempt = parameter.ndim < 2 or name.endswith("bias") or getattr(parameter, "_no_weight_decay", False)
        (no_decay if exempt else decay).append(parameter)
    return torch.optim.AdamW([
        {"params": decay, "weight_decay": args.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ], lr=args.lr)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", dest="kind", choices=["mamba2", "mamba3", "transformer", "hybrid"], default="mamba3")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--context-length", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=256)
    parser.add_argument("--layers", dest="n_layer", type=int, default=6)
    parser.add_argument("--mlp-dim", dest="d_intermediate", type=int, default=1024)
    parser.add_argument("--heads", dest="num_heads", type=int, default=4)
    parser.add_argument("--rotary-dim", type=int, default=64)
    parser.add_argument("--d-state", type=int, default=128)
    parser.add_argument("--ssm-headdim", type=int, default=64)
    parser.add_argument("--attention-layers", dest="hybrid_attention_layers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--epochs", type=int, default=1, help="Number of full passes over training windows")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=500)
    parser.add_argument("--save-steps", type=int, default=10000)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--evaluate", help="Evaluate a saved checkpoint")
    parser.add_argument("--eval-split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    return args


def make_model(args, vocab_size):
    ssm_cfg = {"layer": "Mamba3", "d_state": args.d_state, "headdim": args.ssm_headdim, "is_mimo": False}
    if args.kind == "mamba2":
        ssm_cfg = {"layer": "Mamba2", "d_state": args.d_state, "headdim": args.ssm_headdim, "use_mem_eff_path": False}
    mamba_config = MambaConfig(
        d_model=args.d_model,
        n_layer=args.n_layer,
        d_intermediate=args.d_intermediate,
        vocab_size=vocab_size,
        pad_vocab_size_multiple=1,
        ssm_cfg=ssm_cfg,
        attn_layer_idx={
            "mamba2": [],
            "mamba3": [],
            "transformer": list(range(args.n_layer)),
            "hybrid": args.hybrid_attention_layers,
        }[args.kind],
        attn_cfg={
            "num_heads": args.num_heads,
            "causal": True,
            "rotary_emb_dim": args.rotary_dim,
        },
        rms_norm=True,
        residual_in_fp32=True,
        fused_add_norm=False,
        tie_embeddings=True,
    )
    return MambaLMHeadModel(mamba_config).cuda()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=bool(args.evaluate))
    logging.basicConfig(
        filename=out_dir / "train.log", level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    checkpoint_path = args.evaluate
    checkpoint = torch.load(args.evaluate, map_location="cpu", weights_only=False) if args.evaluate else None
    evaluation_split = args.eval_split
    if checkpoint:
        args = argparse.Namespace(**checkpoint["args"])
    torch.manual_seed(args.seed)
    data_dir = Path(args.data_dir)
    dataset = load_from_disk(str(data_dir / "stories"))
    tokenizer_dir = Path(checkpoint_path).parent if checkpoint else data_dir / "tokenizer"
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
    if checkpoint and evaluation_split == "test" and "test" not in dataset:
        dataset["test"] = load_from_disk(str(data_dir / "stories" / "test"))

    model = make_model(args, len(tokenizer))

    log(f"{args.kind}: {sum(p.numel() for p in model.parameters()):,} parameters")
    if checkpoint:
        model.load_state_dict(checkpoint["model"])
        metrics = evaluate(model, make_loader(dataset[evaluation_split], args, tokenizer.pad_token_id))
        append_jsonl(out_dir / "eval_results.jsonl", {
            "split": evaluation_split, "epoch": checkpoint.get("epoch"),
            "step": checkpoint.get("step"), "checkpoint": str(Path(checkpoint_path).resolve()), **metrics,
        })
        log(f"{evaluation_split}_loss={metrics['loss']:.4f} perplexity={metrics['perplexity']:.2f}")
        return

    copytree(tokenizer_dir, out_dir, dirs_exist_ok=True)

    log("Preparing training and validation windows...")
    loader = make_loader(dataset["train"], args, tokenizer.pad_token_id, shuffle=True)
    validation = make_loader(dataset["validation"], args, tokenizer.pad_token_id)

    total_steps = args.epochs * len(loader)
    optimizer = make_optimizer(model, args)

    def lr_scale(step):
        if step < args.warmup_steps:
            return (step + 1) / args.warmup_steps
        progress = min(1.0, (step - args.warmup_steps) / max(1, total_steps - args.warmup_steps - 1))
        return 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_scale)
    best_loss = float("inf")
    model.train()
    log(f"Begin training: {args.epochs} epochs, {len(loader)} updates per epoch, {total_steps} total updates")
    step = 0
    with tqdm(total=total_steps, dynamic_ncols=True) as progress:
        for epoch in range(1, args.epochs + 1):
            for batch, (inputs, targets, tokens) in enumerate(loader, start=1):
                step += 1
                optimizer.zero_grad(set_to_none=True)
                loss = loss_sum(model, inputs, targets) / tokens
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip, error_if_nonfinite=True)
                learning_rate = optimizer.param_groups[0]["lr"]
                optimizer.step()
                scheduler.step()
                progress.update(1)

                epoch_end = batch == len(loader)
                if step == 1 or step % args.log_every == 0 or epoch_end:
                    train_loss = loss.item()
                    append_jsonl(out_dir / "train_logs.jsonl", {
                        "epoch": epoch, "step": step, "loss": train_loss,
                        "perplexity": math.exp(train_loss), "tokens": tokens,
                        "learning_rate": learning_rate, "grad_norm": grad_norm.item(),
                    })
                    log(f"epoch={epoch} step={step} train_loss={train_loss:.4f}")

                if step % args.eval_every == 0 or epoch_end:
                    metrics = evaluate(model, validation)
                    value = metrics["loss"]
                    append_jsonl(out_dir / "eval_results.jsonl", {
                        "split": "validation", "epoch": epoch, "step": step, **metrics,
                    })
                    log(f"epoch={epoch} step={step} validation_loss={value:.4f} perplexity={metrics['perplexity']:.2f}")
                    state = {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "step": step}
                    torch.save(state, out_dir / "last.pt")
                    if value < best_loss:
                        best_loss = value
                        torch.save(state, out_dir / "best.pt")

                if step % args.save_steps == 0 or (step % 2500 == 0 and step <= 20000):
                    state = {"model": model.state_dict(), "args": vars(args), "epoch": epoch, "step": step}
                    path = out_dir / f"checkpoint-{step}.pt"
                    torch.save(state, path)
                    log(f"Saved checkpoint: {path}")



if __name__ == "__main__":
    main()
