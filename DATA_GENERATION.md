# Data-generation pipeline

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

Accepted sample IDs are skipped. Rejected or unfinished plans are attempted
again. If generation settings change, use a new `--out-dir`; the manifest check
prevents accidentally mixing incompatible runs.

## 4. Inspect the outputs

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
python -m unittest -v test_generate_data.py
```
