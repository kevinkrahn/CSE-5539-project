# Recall and Entity Tracking in Tiny Transformers and State-Space Models

Compare Transformer, Mamba-2, and Mamba-3 models on a simple entity-tracking task.

The models are trained on [SimpleStories](https://huggingface.co/datasets/SimpleStories/SimpleStories), and evaluated on synthetically generated entity tracking stories.

Setup & training:
```bash
uv sync
uv run prepare_data.py --data-dir data/
uv run train.py --model mamba3 --data-dir data/
uv run train.py --model transformer --data-dir data/
uv run train.py --model hybrid --data-dir data/
```

Evaluation:
```bash
uv run generate_entity_tracking_stimuli.py --out-dir data/entity-tracking-test 

# generate training stories
uv run generate_entity_tracking_stimuli.py --split train --groups 20000 --out-dir data/entity-tracking-train

# score the checkpoints
uv run evaluate_entity_tracking.py --stimuli data/entity-tracking-test/items.jsonl \
  --checkpoints checkpoints/*/best.pt --out-dir results/entity-tracking-v2

# score a Hugging Face model with vLLM
uv venv .venv-vllm --python 3.12
VIRTUAL_ENV=.venv-vllm uv pip install vllm --torch-backend=auto
.venv-vllm/bin/python evaluate_entity_tracking.py --stimuli data/entity-tracking-test/items.jsonl \
  --vllm-models Qwen/Qwen3.5-9B-Base --shots 3 --out-dir results/entity-tracking-v2

uv run plot_curves.py --entity-tracking results/entity-tracking-v2 --factor n_objects
```

Alternatively, you can reproduce the main results in the report by running the bash script, which will prepare the data, run training runs across two GPUs, and then score the models:
```
./train_commands.sh
```
