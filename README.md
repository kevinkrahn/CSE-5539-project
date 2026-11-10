# Recall and Entity Tracking in Tiny Transformers and State-Space Models

Compare Mamba-3, Transformer, and hybrid models on
[SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories).

```bash
uv sync
uv run prepare_data.py --data-dir data/
uv run train.py --model mamba3 --data-dir data/
uv run train.py --model transformer --data-dir data/
uv run train.py --model hybrid --data-dir data/
```

```
uv run train.py --out-dir checkpoints/transformer --model transformer --epochs 1 --mlp-dim 1280

transformer: 9,577,728 parameters
Preparing training and validation windows...
Begin training: 1 epochs, 35043 updates per epoch, 35043 total updates
...
epoch=1 step=35043 validation_loss=1.7070 perplexity=5.51
```

```
uv run train.py --out-dir checkpoints/mamba3 --model mamba3 --epochs 1 --mlp-dim 1024
mamba3: 9,671,520 parameters
Preparing training and validation windows...
Begin training: 1 epochs, 35043 updates per epoch, 35043 total updates
...
epoch=1 step=35043 validation_loss=1.7045 perplexity=5.50
```

Run tests against a saved checkpoint:

```bash
uv run test_continuations.py --checkpoint checkpoints/transformer/best.pt
```

## Paper-compatible entity-tracking benchmark

The repository includes a deterministic adapter for the stimuli released with
[Entity tracking emerges in sub-billion parameter language models and exceeds
human performance in naturalistic narratives](https://arxiv.org/abs/2608.18083).
Clone the authors' MIT-licensed repository separately, then convert all three
template families into the shared JSONL evaluation format:

```bash
git clone https://github.com/karolinadrozdz/entity_tracking_EMNLP.git external/entity_tracking_EMNLP

python convert_entity_tracking_stimuli.py \
  --authors-repo external/entity_tracking_EMNLP \
  --out-dir data/entity-tracking \
  --stories-per-condition 50 \
  --seed 123
```

This writes 550 items per template and 1,650 total items to
`data/entity-tracking/all.jsonl`. Each item records the story, good and bad
continuations, target object, true final location, complexity, focus position,
and the generator's state trace. Source-template hashes are stored in
`manifest.json`.

Train parameter-matched models on one fixed corpus and tokenizer. Use several
matching seeds for architecture comparisons; this example shows one seed:

```bash
uv run train.py \
  --model transformer --mlp-dim 1280 --seed 101 --epochs 1 \
  --data-dir data/ \
  --out-dir checkpoints/transformer-101

uv run train.py \
  --model mamba3 --mlp-dim 1024 --seed 101 --epochs 1 \
  --data-dir data/ \
  --out-dir checkpoints/mamba3-101
```

Evaluate each checkpoint with the paper's implicit protocol. The evaluator
sums next-token log probabilities over each complete good and bad sequence;
ties count as incorrect. The project model implementation requires CUDA.

```bash
mkdir -p results/entity-tracking

uv run evaluate_entity_tracking.py \
  --checkpoint checkpoints/transformer-101/best.pt \
  --stimuli data/entity-tracking/all.jsonl \
  --output results/entity-tracking/transformer-101.jsonl

uv run evaluate_entity_tracking.py \
  --checkpoint checkpoints/mamba3-101/best.pt \
  --stimuli data/entity-tracking/all.jsonl \
  --output results/entity-tracking/mamba3-101.jsonl
```

Finally, aggregate all seed runs:

```bash
uv run aggregate_entity_tracking.py \
  --inputs results/entity-tracking \
  --out-dir results/entity-tracking-summary
```

The aggregation writes overall, complexity, focus-position, and paired
architecture comparisons as CSV, plus a GitHub-ready `summary.md`. Paired
differences use runs with matching seed numbers.

## Generate controlled stories

`generate_data.py` implements the TinyStories noun/verb/adjective plus random
features recipe, with an additional memory/tracking factor for this experiment.
Prompt plans are deterministic; API generation is resumable and each result is
checked for length, paragraph count, required words, dialogue, repetition, and
near-duplicates. Rejected drafts are retried and retained for audit.

First inspect prompts without making API calls:

```bash
python generate_data.py --count 20 --out-dir data/dry-run --dry-run
```

Generate samples (the default uses the Responses API with structured output):

```bash
export OPENAI_API_KEY=...
python generate_data.py --count 10000 --out-dir data/generated --workers 8
```

The run writes `manifest.json`, `plans.jsonl`, `samples.jsonl`, `rejected.jsonl`,
`generation.log`, and a factor/acceptance `summary.json`. The terminal progress
display shows active API requests and retry waits; add `--verbose` to print every
request-state change. To train on accepted samples, use a
fresh data directory so a cached SimpleStories dataset is not reused:

```bash
uv run prepare_data.py \
  --dataset-path data/generated/samples.jsonl \
  --data-dir data/generated-tokenized \
  --validation-stories 1000
uv run train.py --model transformer --data-dir data/generated-tokenized --out-dir checkpoints/generated-transformer
uv run train.py --model mamba3 --data-dir data/generated-tokenized --out-dir checkpoints/generated-mamba3
```

Use `--tracking-probability 0` for a closer reproduction of the paper's base
recipe, or `1` to require a tracking constraint in every story. Supply a larger
JSON vocabulary with `--vocabulary`; it must contain non-empty `nouns`, `verbs`,
and `adjectives` arrays. The bundled 215-word list is a starter for smoke tests;
use a reviewed list of roughly 1,500 child-level words for the full experiment.
Keep one generated corpus and tokenizer fixed across architectures so the
comparison changes only the model.

Run the generator's dependency-free unit tests with:

```bash
python -m unittest -v test_generate_data.py test_entity_tracking_pipeline.py
```

## Data Generation

This pipeline creates deterministic TinyStories-style prompt plans, sends them
to the OpenAI Responses API, validates and deduplicates the returned stories,
and writes the accepted samples as JSONL for tokenization and training.

## 1. Preview the generation plan

Run from the repository root. A dry run creates the prompt plans but makes no
API calls:

```bash
python generate_data.py \
  --count 20 \
  --out-dir data/dry-run \
  --dry-run
```

Review `data/dry-run/plans.jsonl` before starting a paid generation run.

## 2. Generate stories

Set an API key, then choose a new output directory for the run:

```bash
export OPENAI_API_KEY="YOUR_API_KEY"

python generate_data.py \
  --count 10000 \
  --out-dir data/generated \
  --workers 8
```

The defaults use `gpt-4o-mini`, 120–220 words per story, zero to two random
story features, and a tracking constraint on 75% of prompts. Useful overrides:

```bash
# Base TinyStories-style recipe without the tracking constraint
python generate_data.py --count 10000 --out-dir data/base --workers 8 --tracking-probability 0

# Require a tracking constraint in every story
python generate_data.py --count 10000 --out-dir data/tracking --workers 8 --tracking-probability 1

# Use a different model, seed, or vocabulary
python generate_data.py \
  --count 10000 \
  --out-dir data/custom \
  --model gpt-4o-mini \
  --seed 123 \
  --vocabulary story_vocabulary.json \
  --workers 8
```

Use `python generate_data.py --help` for all controls, including word limits,
feature counts, retries, similarity threshold, and verbose logging.

## 3. Resume an interrupted run

Rerun the same command with the same output directory and settings:

```bash
python generate_data.py --count 10000 --out-dir data/generated --workers 8
```


Each run directory contains:

| File | Contents |
| --- | --- |
| `manifest.json` | Run settings and vocabulary hash |
| `plans.jsonl` | Deterministic prompt plan for every requested sample |
| `samples.jsonl` | Accepted stories; this is the training-data input |
| `rejected.jsonl` | Failed drafts and validation errors for auditing |
| `summary.json` | Acceptance rate, lengths, features, and tracking-factor counts |
| `generation.log` | Request, retry, timing, and progress diagnostics |

Quick checks:

```bash
cat data/generated/summary.json
wc -l data/generated/samples.jsonl data/generated/rejected.jsonl
```

## 5. Tokenize the accepted stories

Install the project dependencies once with `uv sync`, then prepare a fresh data
directory. Do not reuse a directory previously built from another corpus.

```bash
uv sync

uv run prepare_data.py \
  --dataset-path data/generated/samples.jsonl \
  --data-dir data/generated-tokenized \
  --validation-stories 1000
```

`--validation-stories` must be smaller than the number of accepted samples.
The command trains a BPE tokenizer and creates deterministic training and
validation splits.

## 6. Train with the generated corpus

Keep the generated corpus and tokenizer fixed when comparing architectures:

```bash
uv run train.py \
  --model transformer \
  --data-dir data/generated-tokenized \
  --out-dir checkpoints/generated-transformer

uv run train.py \
  --model mamba3 \
  --data-dir data/generated-tokenized \
  --out-dir checkpoints/generated-mamba3
```

## Validation tests

The generator tests do not make API calls:

```bash
python -m uni
