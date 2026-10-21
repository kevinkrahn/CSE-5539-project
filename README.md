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
