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

## Entity-tracking benchmark

Short SimpleStories-style stories where objects are put in, moved between and looked at
in containers, ending right before a container noun:

> Leo went to the beach on a sunny day. Leo had brought a bucket, a bag and a basket.
> He put a shell in the bucket. Then he took the shell out of the bucket and put it in
> the bag. The waves splashed on the sand. He looked inside the basket, but he left it
> alone. Now the shell was in the **bag**

The model's answer is the container with the highest log probability (chance is 1/k).

- **Every container is mentioned in the story**, so "pick a mentioned container" doesn't
  help.
- **The last-mentioned container is correct in exactly 1/k of items.** The aggregator
  also reports how often each model picks the last-mentioned, first, most-mentioned or
  other object's container, or the decoy ("almost put it in X, but..."), when that
  container is wrong.
- **Each story is rendered k times with the container nouns rotated**, which cancels
  word preferences. It is also rendered with pseudoword objects.
- **Factors are balanced independently:**
  - containers and objects
  - target moves and moves of other objects
  - one or two characters
  - fillers after the last move
  - decoys
  - two objects with the same noun ("the red ball" / "the blue ball")
  - query wording and scenario
- **Vocabulary comes from SimpleStories.** Names are the corpus's own names, and
  containers, objects and adjectives are words the corpus uses often. Answers can be
  several tokens; their log probabilities are summed.
- **Train and test use different wording.** `--split train` uses its own scenarios,
  sentence templates, fillers and queries, built from the same vocabulary, and real
  objects only (pseudowords are test-only). Each training item has a `text` field with
  the answer filled in.
- **Queries state the location** ("Now the shell was in the"). Search queries ("She
  looked in the") were dropped: in SimpleStories, characters usually look in the wrong
  place first.

All wording is in `entity_tracking/templates.py`: one list each of scenarios, event
templates, fillers and queries, from which a fixed quarter is held out for test.

```bash
# Generate stimuli. Template structure is always checked; --audit also checks word frequency and
# name genders against SimpleStories (do this after editing templates); --naturalness-checkpoint
# prints each template's loss compared with real sentences.
uv run generate_entity_tracking_stimuli.py --out-dir data/entity-tracking-v2 \
  --audit --naturalness-checkpoint checkpoints/transformer_large/best.pt

# Training stories (different wording from the test set)
uv run generate_entity_tracking_stimuli.py --split train --groups 20000 --out-dir data/entity-tracking-train

# Score checkpoints; writes <run>.jsonl per checkpoint and summary.md over all runs in the folder.
uv run evaluate_entity_tracking.py --stimuli data/entity-tracking-v2/all.jsonl \
  --checkpoints checkpoints/*/best.pt --out-dir results/entity-tracking-v2
```
