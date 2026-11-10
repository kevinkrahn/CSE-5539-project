import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch, Rectangle

# (checkpoint dir, label, color, linestyle)
RUNS = [
    ("transformer_small", "Transformer (9.6M)", "tab:blue", "--"),
    ("mamba3_small", "Mamba-3 (9.7M)", "tab:orange", "--"),
    ("transformer_medium", "Transformer (54.6M)", "tab:blue", "-"),
    ("mamba3_medium", "Mamba-3 (53.5M)", "tab:orange", "-"),
]


def load_validation(path, metric):
    steps, values, epoch_ends = [], [], {}
    with open(path) as file:
        for line in file:
            record = json.loads(line)
            if record.get("split") == "validation" and "step" in record:
                steps.append(record["step"])
                values.append(record[metric])
                epoch_ends[record["epoch"]] = (record["step"], record[metric])
    return steps, values, sorted(epoch_ends.values())


def label_epoch_points(ax, all_epoch_ends, start, end, metric):
    for name, (epoch_ends, color) in all_epoch_ends.items():
        partner = name.replace("transformer", "mamba3") if name.startswith("transformer") else name.replace("mamba3", "transformer")
        partner_values = dict(all_epoch_ends.get(partner, ([], None))[0])
        for step, value in epoch_ends:
            if step < start + 1:
                continue
            above = value >= partner_values.get(step, float("-inf"))
            ax.annotate(
                f"{value:.3f}" if metric == "loss" else f"{value:.2f}",
                (step, value), xytext=(0, 5 if above else -5), textcoords="offset points",
                ha="right" if step >= end else "center", va="bottom" if above else "top",
                fontsize=6.5, color=color,
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--metric", choices=["loss", "perplexity"], default="loss")
    parser.add_argument("--skip-steps", type=int, default=2000)
    parser.add_argument("--zoom-fraction", type=float, default=0.3)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    inset = ax.inset_axes([0.45, 0.48, 0.5, 0.42]) if args.zoom_fraction > 0 else None

    max_step, tail_values, all_epoch_ends = 0, [], {}
    for name, label, color, style in RUNS:
        path = Path(args.checkpoint_dir) / name / "eval_results.jsonl"
        if not path.exists():
            print(f"skipping {name}: {path} not found")
            continue
        steps, values, epoch_ends = load_validation(path, args.metric)
        kept = [(s, v) for s, v in zip(steps, values) if s >= args.skip_steps]
        ax.plot(*zip(*kept), label=label, color=color, linestyle=style, linewidth=1.5)
        ax.plot(*zip(*epoch_ends), color=color, linestyle="none", marker="o", markersize=3.5)
        print(f"{label}: final validation {args.metric} = {values[-1]:.4f}")
        max_step = max(max_step, steps[-1])
        all_epoch_ends[name] = (epoch_ends, color)
        if inset is not None:
            inset.plot(steps, values, color=color, linestyle=style, linewidth=1.5)
            inset.plot(*zip(*epoch_ends), color=color, linestyle="none", marker="o", markersize=3)
            tail_values += [v for s, v in zip(steps, values) if s >= steps[-1] * (1 - args.zoom_fraction)]

    if inset is not None and tail_values:
        low, high = min(tail_values), max(tail_values)
        pad = (high - low) * 0.2
        start = max_step * (1 - args.zoom_fraction)
        inset.set_xlim(start, max_step)
        inset.set_ylim(low - pad, high + pad)
        ax.set_ylim(bottom=min(ax.get_ylim()[0], low - 1.5 * pad))
        label_epoch_points(inset, all_epoch_ends, start, max_step, args.metric)
        inset.tick_params(labelsize=8)
        inset.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
        inset.grid(axis="y", alpha=0.3)
        for step, _ in epoch_ends:
            inset.axvline(step, color="0.85", linewidth=0.8, zorder=0)
        ax.add_patch(Rectangle((start, low - pad), max_step - start, high - low + 2 * pad, fill=False, edgecolor="0.5", linewidth=0.8))
        for x in (start, max_step):
            ax.add_artist(ConnectionPatch(
                xyA=(x, high + pad), coordsA=ax.transData, xyB=(x, low - pad), coordsB=inset.transData,
                color="0.5", linewidth=0.8, zorder=4,
            ))

    if epoch_ends:
        boundaries = [step for step, _ in epoch_ends]
        for step in boundaries:
            ax.axvline(step, color="0.85", linewidth=0.8, zorder=0)
        top = ax.secondary_xaxis("top")
        top.set_xticks(boundaries, [str(i) for i in range(1, len(boundaries) + 1)], fontsize=8)
        top.set_xlabel("Epoch", fontsize=9)

    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x / 1000:.0f}k"))
    ax.set_xlabel("Training step")
    ax.set_ylabel("Validation loss (nats/token)" if args.metric == "loss" else "Validation perplexity")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()

    if inset is not None:
        fig.canvas.draw()
        for text in inset.get_xticklabels():
            text.set_bbox(dict(facecolor="white", edgecolor="none", pad=0.5))

    out = Path(args.out or f"validation_{args.metric}.pdf")
    for path in (out.with_suffix(".pdf"), out.with_suffix(".png")):
        fig.savefig(path, bbox_inches="tight", dpi=200)
        print(f"saved {path}")


if __name__ == "__main__":
    main()
