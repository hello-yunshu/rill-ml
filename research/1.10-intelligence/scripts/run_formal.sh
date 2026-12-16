#!/bin/bash
# Formal 1.10 intelligence sweep. Deterministic seeds, frozen protocol, bounded
# job pool. Reads only the training split; Validation/Holdout are untouched.
set -u
cd "$(dirname "$0")/../../.."
SUITE=./tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite
PROTO=research/1.10-intelligence/protocol/protocol.json
OUT=/workspace/rill-ml-z954jcw9/research-artifacts/1.10-intelligence/formal
CACHE=$OUT/pretrain
mkdir -p "$OUT"/{l1,neural,matched,capacity,reliability,logs} "$CACHE"
SEEDS="1101 2202 3303 4404 5505"

# 1. Precompute pretraining caches in parallel (one file per model seed).
WARM="$OUT/logs/warmup-commands.txt"
: > "$WARM"
for seed in $SEEDS; do
  echo "$SUITE run --protocol $PROTO --candidate transformer_t0 --stage warmup --split train --trajectories 2 --steps 384 --blocks 5 --seed $seed --pretrain-steps 200000 --pretrain-cache $CACHE --out $OUT/logs/warmup-$seed.json" >> "$WARM"
done
xargs -P 5 -I CMD bash -c "CMD >> $OUT/logs/warmup.log 2>&1" < "$WARM"

CMDS="$OUT/logs/commands.txt"
: > "$CMDS"

# 2. L1 at the full 6.336M interaction budget.
for seed in $SEEDS; do
  for c in shared action_ewma context_ewma strong_simple exp4 gating residual_fusion linear_residual discounted_linucb; do
    echo "$SUITE run --protocol $PROTO --candidate $c --stage main --split train --trajectories 1500 --steps 384 --blocks 5 --seed $seed --pretrain-cache $CACHE --out $OUT/l1/$c-$seed.json" >> "$CMDS"
  done
done

# 3. Matched-budget L1 reference and neural L2/L3 candidates at 25%.
for seed in $SEEDS; do
  for c in shared action_ewma context_ewma strong_simple exp4 gating residual_fusion linear_residual discounted_linucb; do
    echo "$SUITE run --protocol $PROTO --candidate $c --stage matched --split train --trajectories 375 --steps 384 --blocks 5 --seed $seed --pretrain-cache $CACHE --out $OUT/matched/$c-$seed.json" >> "$CMDS"
  done
  for c in tiny_mlp_direct tiny_mlp_residual pooling transformer_t0 transformer_t1 transformer_t2 transformer_t3 multihead_mlp ssl_transfer ssl_frozen; do
    case $c in
      tiny_mlp_direct|tiny_mlp_residual) EXTRA="--hidden 40 --learning-rate 0.1" ;;
      *) EXTRA="" ;;
    esac
    echo "$SUITE run --protocol $PROTO --candidate $c --stage main --split train --trajectories 375 --steps 384 --blocks 5 --seed $seed $EXTRA --pretrain-cache $CACHE --out $OUT/neural/$c-$seed.json" >> "$CMDS"
  done
  for c in mlp_capacity_small mlp_capacity_large mlp_capacity_xl; do
    echo "$SUITE run --protocol $PROTO --candidate $c --stage capacity --split train --trajectories 375 --steps 384 --blocks 5 --seed $seed --learning-rate 0.1 --pretrain-cache $CACHE --out $OUT/capacity/$c-$seed.json" >> "$CMDS"
  done
  for c in tiny_mlp_replay tiny_mlp_anchor; do
    echo "$SUITE run --protocol $PROTO --candidate $c --stage reliability --split train --trajectories 375 --steps 384 --blocks 5 --seed $seed --learning-rate 0.1 --pretrain-cache $CACHE --out $OUT/reliability/$c-$seed.json" >> "$CMDS"
  done
  echo "$SUITE run --protocol $PROTO --candidate tiny_mlp_residual --stage finalist --split train --trajectories 1500 --steps 384 --blocks 5 --seed $seed --hidden 40 --learning-rate 0.1 --pretrain-cache $CACHE --out $OUT/neural/tiny_mlp_residual-full-$seed.json" >> "$CMDS"
done

xargs -P 5 -I CMD bash -c "CMD >> $OUT/logs/run.log 2>&1" < "$CMDS"
echo "FORMAL_SWEEP_DONE $(date -u +%FT%TZ)" >> "$OUT/logs/run.log"
