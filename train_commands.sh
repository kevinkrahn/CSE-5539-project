# ~50m
uv run train.py --out-dir checkpoints/transformer_medium --model transformer --epochs 10 --layers 12 --d-model 512 --mlp-dim 2048 --heads 8 --rotary-dim 64 --batch-size 128 --lr 3e-4
uv run train.py --out-dir checkpoints/mamba3_medium --model mamba3 --epochs 10 --layers 12 --d-model 512 --mlp-dim 1536 --d-state 128 --ssm-headdim 64 --batch-size 128 --lr 3e-4

# ~10m
uv run train.py --out-dir checkpoints/transformer_small --model transformer --epochs 10 --mlp-dim 1280 --batch-size 128 --lr 4e-4
uv run train.py --out-dir checkpoints/mamba3_small --model mamba3 --epochs 10 --mlp-dim 1024 --batch-size 128 --lr 4e-4
