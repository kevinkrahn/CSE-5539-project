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
