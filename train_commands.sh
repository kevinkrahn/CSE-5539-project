#!/bin/bash
set -e

trap 'trap - INT TERM; echo "Stopping all runs."; kill 0' INT TERM
mkdir -p logs

uv run prepare_data.py --data-dir data/simple-stories
uv run generate_entity_tracking_stimuli.py --split train --groups 110000 --seed 456 --out-dir data/entity-tracking-train
uv run prepare_data.py --data-dir data/simple-stories-mix5 --tokenizer-dir data/simple-stories/tokenizer \
  --extra-stories data/entity-tracking-train/items.jsonl

# generate entity tracking test sets
uv run generate_entity_tracking_stimuli.py --out-dir data/entity-tracking-test --audit
uv run generate_entity_tracking_stimuli.py --out-dir data/entity-tracking-test-was-in --query was_in
uv run generate_entity_tracking_stimuli.py --split train --all-rotations --seed 789 --out-dir data/entity-tracking-test-seen

SMALL="--epochs 5 --batch-size 128 --lr 4e-4 --layers 7"
MEDIUM="--epochs 5 --batch-size 128 --lr 3e-4 --layers 12 --d-model 512"

train() {
  local name=$1$MIX; shift
  echo "$(date '+%H:%M') GPU $GPU: started $name (log: logs/$name.log)"
  if uv run train.py --data-dir $DATA --out-dir checkpoints/$name "$@" > logs/$name.log 2>&1; then
    echo "$(date '+%H:%M') GPU $GPU: finished $name, $(grep -o 'validation_loss=[0-9.]*' logs/$name.log | tail -1)"
  else
    echo "$(date '+%H:%M') GPU $GPU: FAILED $name, see logs/$name.log"
  fi
}

for GPU in 0 1; do
  MIX=""; if [ $GPU = 1 ]; then MIX=_mix5; fi
  DATA=data/simple-stories${MIX/_/-}
  (
  export CUDA_VISIBLE_DEVICES=$GPU
  # small, ~10M parameters: transformer ~1.4h, mamba3 ~1.8h, mamba2 ~2.4h
  train transformer_small --model transformer $SMALL --mlp-dim 1280
  train mamba3_small --model mamba3 $SMALL --mlp-dim 1024
  train mamba2_small --model mamba2 $SMALL --mlp-dim 1024
  # medium, ~52M parameters: transformer ~3h, mamba3 ~4h, mamba2 ~5.5h
  train transformer_medium --model transformer $MEDIUM --mlp-dim 2048 --heads 8
  train mamba3_medium --model mamba3 $MEDIUM --mlp-dim 1536
  train mamba2_medium --model mamba2 $MEDIUM --mlp-dim 1536
  ) &
done
wait
echo "$(date '+%H:%M') Training done, evaluating."

# evaluation
for TEST in test test-was-in test-seen; do
  uv run evaluate_entity_tracking.py --stimuli data/entity-tracking-$TEST/items.jsonl \
    --checkpoints checkpoints/*/best.pt --out-dir results/entity-tracking-$TEST
done
