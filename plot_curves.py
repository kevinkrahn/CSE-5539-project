import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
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


# Entity tracking: one hue per model family, solid = exposed to the task (entity-tracking
# training stories, or in-context examples), dashed = not exposed. Names map run name -> size label.
OURS = {"small": "10M", "medium": "50M"}
FAMILIES = [
    ("Transformer", "#257de0", {f"transformer_{k}{{}}": v for k, v in OURS.items()}, ("", "_mix5")),
    ("Mamba-3", "#f47230", {f"mamba3_{k}{{}}": v for k, v in OURS.items()}, ("", "_mix5")),
    ("Mamba-2", "#00b894", {f"mamba2_{k}{{}}": v for k, v in OURS.items()}, ("", "_mix5")),
    ("Qwen3.5 base", "#f2a600", {f"Qwen3.5-{size}-Base{{}}": size for size in ("0.8B", "2B", "4B", "9B")}, ("", "-3shot")),
]
EXPOSURE = ["SimpleStories only / zero-shot", "+ entity-tracking stories / 3-shot"]


def accuracy_ci(rows, samples=2000):
    # Resample whole stories: the rotations of one story are not independent.
    groups = {}
    for r in rows:
        groups.setdefault(r["group_id"], []).append(r["is_correct"])
    counts = np.array([[sum(v), len(v)] for v in groups.values()])
    totals = counts[np.random.default_rng(0).integers(0, len(counts), (samples, len(counts)))].sum(1)
    low, high = np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975])
    return counts[:, 0].sum() / counts[:, 1].sum(), low, high


def plot_entity_tracking(results_dir, factor, out):
    runs = {path.stem: [json.loads(line) for line in open(path)] for path in Path(results_dir).glob("*.jsonl")}
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10, 4), gridspec_kw={"width_ratios": [1.6, 1]})
    chance = np.mean([1 / r["n_candidates"] for r in next(iter(runs.values()))])
    marker = lambda color, solid: dict(marker="o", markersize=6, markeredgewidth=1.5, markeredgecolor=color,
                                       markerfacecolor=color if solid else "white")

    print(f"{'run':30s} {'params':>8s} accuracy  95% CI")
    ticks = {}
    for family, color, names, conditions in FAMILIES:
        for solid, condition in enumerate(conditions):
            found = [n.format(condition) for n in names if n.format(condition) in runs]
            if not found:
                continue
            params = [runs[n][0]["parameter_count"] for n in found]
            for n, p in zip(found, params):
                ticks.setdefault(names[n.replace(condition, "{}", 1) if condition else n + "{}"], []).append(p)
            stats = np.array([accuracy_ci(runs[n]) for n in found])
            for n, p, (acc, low, high) in zip(found, params, stats):
                print(f"{n:30s} {p / 1e6:7.0f}M  {acc:.3f}   {low:.3f}-{high:.3f}")
            ax.errorbar(params, stats[:, 0], yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
                        color=color, linestyle="-" if solid else "--", linewidth=1.5, elinewidth=1, capsize=0,
                        **marker(color, solid))
            if family.startswith("Qwen"):
                ax.annotate("3-shot" if solid else "zero-shot", (params[-1], stats[-1, 0]), xytext=(8, 0),
                            textcoords="offset points", va="center", fontsize=8, color="0.3")

    ax.axhline(chance, color="0.6", linestyle=":", linewidth=1)
    ax.annotate("chance", (2.4e10, chance), xytext=(0, 3), textcoords="offset points", ha="right", fontsize=8, color="0.4")
    ax.set_xscale("log")
    ax.set_xlim(6e6, 2.5e10)
    # ticks at the actual model sizes (geometric mean when several models share a size label)
    ax.set_xticks([np.exp(np.mean(np.log(v))) for v in ticks.values()], list(ticks))
    ax.minorticks_off()
    ax.set_ylim(0.3, 1)
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("Accuracy")
    ax.set_title("(a) Accuracy by model size", loc="left", fontsize=10)
    ax.grid(axis="y", alpha=0.3)
    handles = [Line2D([], [], color=color, linewidth=6) for _, color, _, _ in FAMILIES]
    handles += [Line2D([], [], color="0.4", linestyle=style, linewidth=1.5, **marker("0.4", solid))
                for solid, style in ((0, "--"), (1, "-"))]
    fig.legend(handles, [f[0] for f in FAMILIES] + EXPOSURE, loc="lower center", ncol=6, frameon=False, fontsize=8,
               handlelength=2.5)

    # (b) the best (largest, task-exposed) model of each family, by difficulty factor
    best = [(family, color, list(names)[-1].format(conditions[1]), list(names.values())[-1])
            for family, color, names, conditions in FAMILIES]
    ends = []
    for family, color, name, size in best:
        if name not in runs:
            continue
        levels = sorted({x["factors"][factor] for x in runs[name]})
        stats = np.array([accuracy_ci([x for x in runs[name] if x["factors"][factor] == v]) for v in levels])
        bx.errorbar(levels, stats[:, 0], yerr=[stats[:, 0] - stats[:, 1], stats[:, 2] - stats[:, 0]],
                    color=color, linewidth=1.5, elinewidth=1, capsize=0, **marker(color, True))
        ends.append([stats[-1, 0], f"Qwen3.5-{size}, 3-shot" if family.startswith("Qwen") else f"{family} {size}"])
    # direct labels at the line ends, pushed apart so they don't overlap
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + 0.022)
    for y, text in ends:
        bx.annotate(text, (levels[-1], y), xytext=(10, 0), textcoords="offset points", va="center", fontsize=8, color="0.3")
    bx.set_xticks(levels)
    bx.set_ylim(0.6, 1)
    bx.set_xlabel(factor.replace("_", " ").replace("n ", "number of "))
    bx.set_ylabel("Accuracy")
    bx.set_title("(b) Tracking multiple objects", loc="left", fontsize=10)
    bx.set_xlim(levels[0] - 0.2, levels[-1] + 0.9)
    bx.grid(axis="y", alpha=0.3)

    fig.tight_layout(rect=(0, 0.06, 1, 1))
    out = Path(out or "entity_tracking.pdf")
    for path in (out.with_suffix(".pdf"), out.with_suffix(".png")):
        fig.savefig(path, bbox_inches="tight", dpi=200)
        print(f"saved {path}")


def plot_entity_tracking_steps(results_dir, out):
    """Accuracy over training, from checkpoint runs named <run>-step<N>."""
    runs = {}
    for path in Path(results_dir).glob("*-step*.jsonl"):
        rows = [json.loads(line) for line in open(path)]
        runs.setdefault(path.stem.rsplit("-step", 1)[0], []).append((rows[0]["step"], rows))
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(6.5, 4))
    sizes = {}  # size label -> linestyle, in plotting order
    for family, color, names, conditions in FAMILIES:
        for name, size in names.items():
            name = name.format(conditions[1])
            if name not in runs:
                continue
            style = sizes.setdefault(size, ["--", "-", ":"][len(sizes)])
            steps, rows = zip(*sorted(runs[name], key=lambda x: x[0]))
            stats = np.array([accuracy_ci(r) for r in rows])
            ax.fill_between(steps, stats[:, 1], stats[:, 2], color=color, alpha=0.15, linewidth=0)
            ax.plot(steps, stats[:, 0], color=color, linestyle=style, linewidth=1.5,
                    **{"marker": "o", "markersize": 4, "markeredgecolor": color,
                       "markerfacecolor": color if style == "-" else "white"})
    chance = np.mean([1 / r["n_candidates"] for r in rows[0]])
    ax.axhline(chance, color="0.6", linestyle=":", linewidth=1)
    ax.annotate("chance", (ax.get_xlim()[1], chance), xytext=(0, 3), textcoords="offset points", ha="right",
                fontsize=8, color="0.4")
    ax.set_ylim(0.3, 1)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Accuracy")
    ax.grid(axis="y", alpha=0.3)
    families = [f for f in FAMILIES if any(n.format(f[3][1]) in runs for n in f[2])]
    handles = [Line2D([], [], color=color, linewidth=6) for _, color, _, _ in families]
    handles += [Line2D([], [], color="0.4", linestyle=style, linewidth=1.5) for style in sizes.values()]
    ax.legend(handles, [f[0] for f in families] + list(sizes), frameon=False, loc="upper left", ncol=2,
              handlelength=2.5)
    fig.tight_layout()
    out = Path(out or Path(results_dir) / "accuracy_over_training.pdf")
    for path in (out.with_suffix(".pdf"), out.with_suffix(".png")):
        fig.savefig(path, bbox_inches="tight", dpi=200)
        print(f"saved {path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--metric", choices=["loss", "perplexity"], default="loss")
    parser.add_argument("--skip-steps", type=int, default=2000)
    parser.add_argument("--zoom-fraction", type=float, default=0.3)
    parser.add_argument("--out", default=None)
    parser.add_argument("--entity-tracking", default=None,
                        help="results folder from evaluate_entity_tracking.py; plots it instead of training curves")
    parser.add_argument("--entity-tracking-steps", default=None,
                        help="results folder of checkpoint runs (<run>-step<N>.jsonl); plots accuracy over training")
    parser.add_argument("--factor", default="n_objects", help="stimulus factor for the entity-tracking panel (b)")
    args = parser.parse_args()
    if args.entity_tracking_steps:
        plot_entity_tracking_steps(args.entity_tracking_steps, args.out)
        return
    if args.entity_tracking:
        plot_entity_tracking(args.entity_tracking, args.factor, args.out)
        return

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
