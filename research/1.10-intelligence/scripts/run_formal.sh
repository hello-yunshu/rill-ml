#!/bin/bash
# RillML 1.10 intelligence — single formal entry point.
#
#   run_formal.sh [smoke|generate|verify|train|validate|aggregate|product|
#                  evidence|dev2|dev3|resume|clean-dir <name>|holdout|all]
#
# Everything is deterministic and resumable: an existing, parseable run report
# for the same candidate/seed/stage is reused. Caches are keyed by the full
# protocol digest and by the pretraining configuration, so a protocol change
# never reuses stale weights. `dev2` is the v1.6 single development round under
# protocol-dev-v16.json with its own append-only run ledger; `holdout` is a
# separate one-shot entry that needs a protected identity file, the model freeze
# list and an explicit acknowledgement.
set -u

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
PROTO=${RILLML_PROTOCOL:-$ROOT/research/1.10-intelligence/protocol/protocol.json}
DEV_PROTO=${RILLML_DEV_PROTOCOL:-$ROOT/research/1.10-intelligence/protocol/protocol-dev-v16.json}
BUILD="$ROOT/research/1.10-intelligence/scripts/build_evidence.py"
CHECK="$ROOT/research/1.10-intelligence/tools/check_evidence.py"
HOLDOUT_ENTRY="$ROOT/research/1.10-intelligence/tools/holdout_entry.py"
SUITE=${RILLML_SUITE:-$ROOT/tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite}
A=${RILLML_ARTIFACTS:-$ROOT/research-artifacts/1.10-intelligence}
JOBS=${RILLML_JOBS:-5}
SEEDS="1101 2202 3303 4404 5505"
L1_CANDIDATES="shared action_ewma context_ewma strong_simple exp4 gating residual_fusion linear_residual discounted_linucb"
NEURAL_CANDIDATES="tiny_mlp_direct tiny_mlp_residual pooling transformer_t0 transformer_t1 transformer_t2 transformer_t3 multihead_mlp ssl_transfer ssl_frozen"
CAPACITY_CANDIDATES="mlp_capacity_small mlp_capacity_large mlp_capacity_xl"
RELIABILITY_CANDIDATES="tiny_mlp_replay tiny_mlp_anchor"
# v1.6 development round (separate protocol, data version, artifacts subtree).
DEV_A=${RILLML_DEV_ARTIFACTS:-$A/dev-v16}
DEV_DATA_VERSION=dev2
DEV_PURPOSE=dev2-selection
DEV_FAMILIES=11
DEV_SCREENING_CANDIDATES="strong_simple discounted_linucb tiny_mlp_residual tiny_mlp_residual_ms tiny_mlp_residual_gate tiny_mlp_residual_drift tiny_mlp_residual_combo"
DEV_CAPACITY_CANDIDATES="mlp_capacity_small mlp_capacity_large mlp_capacity_xl mlp_capacity_max"
DEV2_SAW=${RILLML_DEV2_SAW_RESULTS:-0}

if [ -f "$PROTO" ]; then
  PROTO_SHA=$(sha256sum "$PROTO" | cut -c1-12)
else
  PROTO_SHA=missing
fi
CACHE="$A/cache/$PROTO_SHA"
LOGS="$A/logs"

die() { echo "error: $*" >&2; exit 1; }

require_suite() {
  [ -x "$SUITE" ] || die "suite binary missing: $SUITE (cargo build --release in tools/rillml-intelligence-suite)"
  [ -f "$PROTO" ] || die "protocol missing: $PROTO"
}

# Full configuration is part of the cache key: the protocol digest is the
# directory, the pretraining steps and seed are the file name.
cache_path() { # cache_path <kind> <seed> <steps>
  echo "$CACHE/$1-$2-$3.json"
}

run_one() { # run_one <log> <out> <candidate> <seed> <stage> <split> <trajectories> <steps> <extra...>
  local log=$1 out=$2 candidate=$3 seed=$4 stage=$5 split=$6 trajectories=$7 steps=$8
  shift 8
  if [ -f "$out" ] && python3 - "$out" "$candidate" "$seed" "$stage" <<'PY'
import json, sys
path, candidate, seed, stage = sys.argv[1:5]
try:
    data = json.load(open(path))
except Exception:
    sys.exit(1)
ok = (
    data.get("schema") == "rillml-intelligence-run-v1"
    and data.get("candidate") == candidate
    and str(data.get("model_seed")) == seed
    and data.get("stage") == stage
)
sys.exit(0 if ok else 1)
PY
  then
    echo "reuse $out"
    return 0
  fi
  mkdir -p "$(dirname "$out")" "$(dirname "$log")"
  "$SUITE" run --protocol "$PROTO" --candidate "$candidate" --stage "$stage" \
    --split "$split" --trajectories "$trajectories" --steps "$steps" --blocks 5 \
    --seed "$seed" --pretrain-cache "$CACHE" "$@" --out "$out" >"$log" 2>&1
  local status=$?
  echo "$status $candidate $seed $stage $out" >>"$LOGS/status.txt"
  if [ $status -ne 0 ]; then
    echo "failed $candidate seed=$seed stage=$stage (see $log)" >&2
    return $status
  fi
  tail -1 "$log"
}

run_pool() { # run_pool <label> <function-call-lines-file>
  local label=$1 file=$2
  if [ ! -s "$file" ]; then echo "$label: nothing to do"; return 0; fi
  echo "$label: $(wc -l <"$file") jobs, $JOBS parallel"
  # Job lines run in `xargs bash -c`, so export the helper and its inputs.
  export SUITE PROTO CACHE LOGS
  export -f run_one
  # shellcheck disable=SC2016
  xargs -P "$JOBS" -d '\n' -I CMD bash -c CMD <"$file"
}

# ---------------------------------------------------------------- dev2 round
# Rounds come from the append-only run ledger (artifacts/ledger/run-ledger.jsonl),
# never from "a file exists". A reused artifact must already be registered.

dev2_round() {
  python3 "$BUILD" --artifacts "$A" --ledger-round --purpose "$DEV_PURPOSE"
}

dev2_ledger_has() { # dev2_ledger_has <experiment> <artifact>
  python3 "$BUILD" --artifacts "$A" --ledger-check \
    --experiment-id "$1" --artifact "$2" >/dev/null 2>&1
}

dev2_options() { # dev2_options <candidate>
  case $1 in
    tiny_mlp_residual|tiny_mlp_residual_ms|tiny_mlp_residual_gate|tiny_mlp_residual_drift|tiny_mlp_residual_combo)
      echo "--hidden 40 --learning-rate 0.1" ;;
    mlp_capacity_small|mlp_capacity_large|mlp_capacity_xl|mlp_capacity_max)
      echo "--learning-rate 0.1" ;;
    *) echo "" ;;
  esac
}

dev2_dump() { # dev2_dump <candidate> <out>
  case $1 in
    tiny_mlp_*|mlp_capacity_*) echo "--dump-model $2" ;;
    *) echo "" ;;
  esac
}

dev2_run() { # dev2_run <log> <out> <experiment> <candidate> <seed> <stage> <split> <trajectories> <steps> <saw_results> [extra...]
  local log=$1 out=$2 experiment=$3 candidate=$4 seed=$5 stage=$6 split=$7 trajectories=$8 steps=$9 saw=${10}
  shift 10
  local budget=$((trajectories * steps * DEV_FAMILIES))
  if dev2_ledger_has "$experiment" "$out"; then
    echo "reuse (ledger) $out"
    return 0
  fi
  if [ -f "$out" ]; then
    echo "error: $out exists but the run ledger has no successful record for $experiment; delete it or register it explicitly (never re-register by hand)" >&2
    return 1
  fi
  local started status outcome round
  local -a ledger
  started=$(date -u +%FT%TZ)
  run_one "$log" "$out" "$candidate" "$seed" "$stage" "$split" "$trajectories" "$steps" "$@"
  status=$?
  outcome=SUCCESS
  [ $status -ne 0 ] && outcome=FAILED
  round=$(dev2_round) || round=1
  ledger=(python3 "$BUILD" --artifacts "$A" --ledger-record
    --experiment-id "$experiment" --round "$round" --candidate "$candidate"
    --data-version "$DEV_DATA_VERSION" --generator "$DEV_GENERATOR"
    --protocol "$DEV_PROTO" --model-seed "$seed" --purpose "$DEV_PURPOSE"
    --budget "$budget" --started-at "$started" --artifact "$out" --outcome "$outcome")
  [ -n "${RILLML_DEV2_RETRY_OF:-}" ] && ledger+=(--retry-of "$RILLML_DEV2_RETRY_OF")
  [ "$saw" = 1 ] && ledger+=(--saw-results)
  "${ledger[@]}" || { echo "ledger append refused for $experiment" >&2; return 1; }
  return $status
}

# ---------------------------------------------------------------- commands

cmd_generate() {
  require_suite
  mkdir -p "$A/corpus" "$LOGS"
  if [ -f "$A/corpus/train/manifest-train.json" ]; then
    echo "train corpus exists: $A/corpus/train"
  else
    "$SUITE" generate --protocol "$PROTO" --split train --out "$A/corpus/train" \
      --trajectories 1500 --steps 384 --blocks 5 >"$LOGS/generate-train.log" 2>&1 \
      || die "train generation failed"
    tail -6 "$LOGS/generate-train.log"
  fi
  if [ -f "$A/corpus/validation/manifest-validation.json" ]; then
    echo "validation corpus exists: $A/corpus/validation"
  else
    "$SUITE" generate --protocol "$PROTO" --split validation --out "$A/corpus/validation" \
      --trajectories 300 --steps 384 --blocks 5 >"$LOGS/generate-validation.log" 2>&1 \
      || die "validation generation failed"
    tail -6 "$LOGS/generate-validation.log"
  fi
}

cmd_verify() {
  require_suite
  mkdir -p "$A/corpus" "$LOGS"
  "$SUITE" quality --protocol "$PROTO" --dataset "$A/corpus/train" --split train --strict \
    --out "$A/corpus/quality-train.json" >"$LOGS/quality-train.log" 2>&1 \
    || die "train quality gates failed"
  "$SUITE" verify-stream --protocol "$PROTO" --dataset "$A/corpus/train" --split train \
    --sample 3 --out "$A/corpus/stream-train.json" >"$LOGS/stream-train.log" 2>&1 \
    || die "train stream verification failed"
  "$SUITE" quality --protocol "$PROTO" --dataset "$A/corpus/validation" --split validation --strict \
    --out "$A/corpus/quality-validation.json" >"$LOGS/quality-validation.log" 2>&1 \
    || die "validation quality gates failed"
  "$SUITE" corrections --protocol "$PROTO" --out "$A/corrections/corrections.json" \
    >"$LOGS/corrections.log" 2>&1 || die "C1-C8 corrections failed"
  "$SUITE" reliability --protocol "$PROTO" --out "$A/preflight.json" \
    >"$LOGS/preflight.log" 2>&1 || die "C9 preflight failed"
  rm -f "$LOGS/status.txt"
  echo "verify: quality, stream, corrections and preflight recorded"
}

cmd_smoke() {
  require_suite
  mkdir -p "$A/smoke" "$LOGS"
  for candidate in strong_simple tiny_mlp_direct; do
    "$SUITE" run --protocol "$PROTO" --candidate "$candidate" --stage smoke --split smoke \
      --trajectories 8 --steps 384 --blocks 5 --seed 99 --pretrain-cache "$CACHE" \
      --out "$A/smoke/$candidate.json" >"$LOGS/smoke-$candidate.log" 2>&1 \
      || die "smoke run failed for $candidate"
  done
  echo "smoke: outputs under $A/smoke (never used as formal evidence)"
}

cmd_train() {
  require_suite
  mkdir -p "$A/formal"/{l1,matched,neural,finalist,capacity,reliability,models} "$LOGS"
  : >"$LOGS/status.txt"
  local queue="$LOGS/queue-train.txt"
  : >"$queue"

  # Pre-train one transformer per seed up front so the pool does not race on the
  # same cache file.
  for seed in $SEEDS; do
    echo "run_one '$LOGS/warmup-$seed.log' '$A/formal/models/warmup-$seed.json' transformer_t0 $seed warmup train 1 1 --pretrain-steps 200000" >>"$queue"
  done
  run_pool warmup "$queue" || die "transformer pretraining failed"
  : >"$queue"

  # L1 at the full 6.336M interaction budget.
  for seed in $SEEDS; do
    for candidate in $L1_CANDIDATES; do
      echo "run_one '$LOGS/l1-$candidate-$seed.log' '$A/formal/l1/$candidate-$seed.json' $candidate $seed main train 1500 384" >>"$queue"
    done
  done
  run_pool l1 "$queue" || die "L1 sweep failed"
  : >"$queue"

  # Matched-budget L1 reference at 25% (same budget as the neural sweep).
  for seed in $SEEDS; do
    for candidate in $L1_CANDIDATES; do
      echo "run_one '$LOGS/matched-$candidate-$seed.log' '$A/formal/matched/$candidate-$seed.json' $candidate $seed matched train 375 384" >>"$queue"
    done
  done
  run_pool matched "$queue" || die "matched sweep failed"
  : >"$queue"

  # Neural L2/L3 sweep at 25%, plus the full-budget finalist.
  for seed in $SEEDS; do
    for candidate in $NEURAL_CANDIDATES; do
      local extra=""
      case $candidate in
        tiny_mlp_direct|tiny_mlp_residual|mlp_capacity_*) extra="--hidden 40 --learning-rate 0.1" ;;
      esac
      echo "run_one '$LOGS/neural-$candidate-$seed.log' '$A/formal/neural/$candidate-$seed.json' $candidate $seed main train 375 384 $extra --dump-model '$A/formal/models/$candidate-$seed.json'" >>"$queue"
    done
    for candidate in $CAPACITY_CANDIDATES; do
      echo "run_one '$LOGS/capacity-$candidate-$seed.log' '$A/formal/capacity/$candidate-$seed.json' $candidate $seed capacity train 375 384 --learning-rate 0.1 --dump-model '$A/formal/models/$candidate-$seed.json'" >>"$queue"
    done
    for candidate in $RELIABILITY_CANDIDATES; do
      echo "run_one '$LOGS/reliability-$candidate-$seed.log' '$A/formal/reliability/$candidate-$seed.json' $candidate $seed reliability train 375 384 --learning-rate 0.1 --dump-model '$A/formal/models/$candidate-$seed.json'" >>"$queue"
    done
    echo "run_one '$LOGS/finalist-tiny_mlp_residual-$seed.log' '$A/formal/finalist/tiny_mlp_residual-$seed.json' tiny_mlp_residual $seed finalist train 1500 384 --hidden 40 --learning-rate 0.1 --dump-model '$A/formal/models/tiny_mlp_residual-final-$seed.json' --export-model '$A/formal/models/tiny_mlp_residual-final-$seed.export.json' --dump-conformance '$A/formal/models/tiny_mlp_residual-final-$seed.conformance.json'" >>"$queue"
  done
  run_pool neural "$queue" || die "neural/capacity/reliability sweep failed"
  # Reliability must measure the artifact the runtime actually loads.
  local export seed
  seed=$(printf '%s\n' $SEEDS | head -1)
  export="$A/formal/models/tiny_mlp_residual-final-$seed.export.json"
  if [ -f "$export" ]; then
    "$SUITE" reliability --protocol "$PROTO" --model "$export" --out "$A/preflight.json" \
      >"$LOGS/preflight-export.log" 2>&1 \
      || die "exported-model preflight failed"
    echo "preflight: reloaded from $(basename "$export")"
  fi
  {
    echo "formal sweep $(date -u +%FT%TZ)"
    for directory in l1 matched neural capacity reliability finalist; do
      echo "$directory $(find "$A/formal/$directory" -name '*.json' | wc -l)"
    done
    cat "$LOGS/status.txt" 2>/dev/null || true
  } >"$LOGS/run.log"
  echo "train: complete"
}

cmd_validate() {
  require_suite
  mkdir -p "$A/validation" "$LOGS"
  : >"$LOGS/status.txt"
  local queue="$LOGS/queue-validate.txt"
  : >"$queue"
  # One pre-registered Validation round: the L1 incumbent and the frozen L2
  # finalist only. Validation feedback never selects a new candidate.
  for seed in $SEEDS; do
    echo "run_one '$LOGS/validation-discounted_linucb-$seed.log' '$A/validation/discounted_linucb-$seed.json' discounted_linucb $seed validation validation 300 384" >>"$queue"
    echo "run_one '$LOGS/validation-tiny_mlp_residual-$seed.log' '$A/validation/tiny_mlp_residual-$seed.json' tiny_mlp_residual $seed validation validation 300 384 --hidden 40 --learning-rate 0.1 --dump-model '$A/validation/models/tiny_mlp_residual-$seed.json'" >>"$queue"
  done
  run_pool validation "$queue" || die "validation round failed"
  # Same registered round, four cells: {pretrained, random} x {frozen, online}.
  # Baselines are re-run inside each regime so that frozen is compared with
  # frozen and online with online; the earlier frozen-versus-online number is
  # kept only for historical comparability.
  for mode in online frozen random-frozen; do
    mkdir -p "$A/validation-$mode"
    : >"$queue"
    for seed in $SEEDS; do
      local extra=""
      local frozen=""
      case $mode in
        online) extra="--init-weights '$A/formal/models/tiny_mlp_residual-final-$seed.json'" ;;
        frozen) extra="--init-weights '$A/formal/models/tiny_mlp_residual-final-$seed.json' --freeze-weights" ;;
        random-frozen) extra="--freeze-weights" ;;
      esac
      [ "$mode" = frozen ] && frozen="--freeze-weights"
      [ "$mode" = random-frozen ] && frozen="--freeze-weights"
      echo "run_one '$LOGS/validation-$mode-tiny_mlp_residual-$seed.log' '$A/validation-$mode/tiny_mlp_residual-$seed.json' tiny_mlp_residual $seed validation validation 300 384 --hidden 40 --learning-rate 0.1 $extra" >>"$queue"
      echo "run_one '$LOGS/validation-$mode-discounted_linucb-$seed.log' '$A/validation-$mode/discounted_linucb-$seed.json' discounted_linucb $seed validation validation 300 384 $frozen" >>"$queue"
      echo "run_one '$LOGS/validation-$mode-strong_simple-$seed.log' '$A/validation-$mode/strong_simple-$seed.json' strong_simple $seed validation validation 300 384 $frozen" >>"$queue"
    done
    run_pool "validation-$mode" "$queue" || die "validation $mode failed"
  done
  echo "validate: one round recorded for the four init/update cells with same-regime baselines"
}

cmd_aggregate() {
  require_suite
  mkdir -p "$A/analysis"
  local common="--protocol $PROTO"
  "$SUITE" analyze $common --runs "$A/formal/l1" --baseline strong_simple --scope primary \
    --out "$A/analysis/analysis-l1-primary.json" >"$LOGS/analyze-l1-primary.log" 2>&1 || die "analysis l1 primary failed"
  "$SUITE" analyze $common --runs "$A/formal/l1" --baseline discounted_linucb --scope all \
    --out "$A/analysis/analysis-l1-all.json" >"$LOGS/analyze-l1-all.log" 2>&1 || die "analysis l1 all failed"
  "$SUITE" analyze $common --runs "$A/formal/finalist" --baseline-runs "$A/formal/l1" \
    --baseline discounted_linucb --scope neural \
    --out "$A/analysis/analysis-neural-full.json" >"$LOGS/analyze-neural-full.log" 2>&1 || die "analysis neural failed"
  "$SUITE" analyze $common --runs "$A/formal/finalist" --baseline-runs "$A/formal/l1" \
    --baseline strong_simple --scope primary \
    --out "$A/analysis/analysis-product-full.json" >"$LOGS/analyze-product-full.log" 2>&1 || die "analysis product failed"
  "$SUITE" analyze $common --runs "$A/formal/neural" --baseline-runs "$A/formal/matched" \
    --baseline discounted_linucb --scope neural \
    --out "$A/analysis/analysis-neural-matched.json" >"$LOGS/analyze-neural-matched.log" 2>&1 || die "analysis matched failed"
  "$SUITE" analyze $common --runs "$A/formal/neural" --baseline-runs "$A/formal/matched" \
    --baseline discounted_linucb --scope all \
    --out "$A/analysis/analysis-neural-all.json" >"$LOGS/analyze-neural-all.log" 2>&1 || die "analysis neural all failed"
  "$SUITE" analyze $common --runs "$A/formal/capacity" --baseline-runs "$A/formal/neural" \
    --baseline tiny_mlp_residual --scope neural \
    --out "$A/analysis/analysis-capacity.json" >"$LOGS/analyze-capacity.log" 2>&1 || die "analysis capacity failed"
  "$SUITE" analyze $common --runs "$A/formal/reliability" --baseline-runs "$A/formal/neural" \
    --baseline tiny_mlp_residual --scope neural \
    --out "$A/analysis/analysis-reliability.json" >"$LOGS/analyze-reliability.log" 2>&1 || die "analysis reliability failed"
  for mode in frozen online; do
    [ -d "$A/validation-$mode" ] || continue
    "$SUITE" analyze $common --runs "$A/validation-$mode" --baseline-runs "$A/validation-$mode" \
      --baseline discounted_linucb --scope primary \
      --out "$A/analysis/analysis-validation-$mode-primary.json" >"$LOGS/analyze-validation-$mode-primary.log" 2>&1 || die "analysis validation $mode primary failed"
    "$SUITE" analyze $common --runs "$A/validation-$mode" --baseline-runs "$A/validation-$mode" \
      --baseline discounted_linucb --scope neural \
      --out "$A/analysis/analysis-validation-$mode-neural.json" >"$LOGS/analyze-validation-$mode-neural.log" 2>&1 || die "analysis validation $mode neural failed"
    "$SUITE" analyze $common --runs "$A/validation-$mode" --baseline-runs "$A/validation-$mode" \
      --baseline strong_simple --scope primary \
      --out "$A/analysis/analysis-validation-$mode-vs-strong_simple.json" >"$LOGS/analyze-validation-$mode-vs-strong_simple.log" 2>&1 || die "analysis validation $mode strong_simple failed"
  done
  # Pretraining effect is only claimed within one update regime.
  for cell in frozen online; do
    local random=validation
    [ "$cell" = frozen ] && random=validation-random-frozen
    [ -d "$A/validation-$cell" ] && [ -d "$A/$random" ] || continue
    "$SUITE" analyze $common --runs "$A/validation-$cell" --baseline-runs "$A/$random" \
      --baseline tiny_mlp_residual --scope neural \
      --out "$A/analysis/analysis-pretrained-$cell-vs-random.json" >"$LOGS/analyze-pretrained-$cell.log" 2>&1 || die "analysis pretrained $cell failed"
  done
  if [ -d "$A/validation-random-frozen" ]; then
    "$SUITE" analyze $common --runs "$A/validation-random-frozen" --baseline-runs "$A/validation-random-frozen" \
      --baseline discounted_linucb --scope primary \
      --out "$A/analysis/analysis-validation-random-frozen-primary.json" >"$LOGS/analyze-validation-random-frozen.log" 2>&1 || die "analysis random frozen failed"
    "$SUITE" analyze $common --runs "$A/validation-random-frozen" --baseline-runs "$A/validation-random-frozen" \
      --baseline discounted_linucb --scope neural \
      --out "$A/analysis/analysis-validation-random-frozen-neural.json" >"$LOGS/analyze-validation-random-frozen-neural.log" 2>&1 || die "analysis random frozen neural failed"
  fi
  if [ -d "$A/validation" ]; then
    "$SUITE" analyze $common --runs "$A/validation" --baseline discounted_linucb --scope primary \
      --out "$A/analysis/analysis-validation-primary.json" >"$LOGS/analyze-validation-primary.log" 2>&1 || die "analysis validation primary failed"
    "$SUITE" analyze $common --runs "$A/validation" --baseline discounted_linucb --scope neural \
      --out "$A/analysis/analysis-validation-neural.json" >"$LOGS/analyze-validation-neural.log" 2>&1 || die "analysis validation neural failed"
    "$SUITE" analyze $common --runs "$A/validation" --baseline strong_simple --scope primary \
      --out "$A/analysis/analysis-validation-vs-strong_simple.json" >"$LOGS/analyze-validation-vs-strong_simple.log" 2>&1 || die "analysis validation strong_simple failed"
  fi
  python3 "$ROOT/research/1.10-intelligence/scripts/cell_profile.py" --artifacts "$A" \
    --out "$A/analysis/analysis-validation-cells.json" >"$LOGS/cell-profile.log" 2>&1 \
    || die "cell profile failed"
  echo "aggregate: $(ls "$A/analysis" | wc -l) analyses written"
}

cmd_product() {
  mkdir -p "$A/product" "$LOGS"
  local status=0
  local seed
  seed=$(printf '%s\n' $SEEDS | head -1)
  local model="${RILLML_PRODUCT_MODEL:-$A/formal/models/tiny_mlp_residual-final-$seed.export.json}"
  local trace="${RILLML_PRODUCT_TRACE:-$A/formal/models/tiny_mlp_residual-final-$seed.conformance.json}"
  if [ -f "$model" ] && [ -f "$trace" ]; then
    RILLML_RESIDUAL_MODEL="$model" RILLML_RESIDUAL_CONFORMANCE="$trace" \
      cargo test --manifest-path "$ROOT/Cargo.toml" -p rill-runtime --test intelligence_runtime \
      >"$LOGS/product-integration.log" 2>&1 || status=$?
  else
    echo "product: no exported finalist model; the runtime parity check cannot run" \
      >"$LOGS/product-integration.log"
    status=1
  fi
  python3 - "$A/product/integration.json" "$status" "$LOGS/product-integration.log" \
    "$A/preflight.json" "$model" "$trace" \
    "$ROOT/research/1.10-intelligence/tools" <<'PY'
import json, os, re, sys

sys.path.insert(0, sys.argv[7])
import content_digest

out, status, log, preflight, model_path, trace_path = sys.argv[1:7]
status = int(status)
text = open(log, encoding="utf-8", errors="replace").read()
tests = sorted(set(re.findall(r"test (\w+) \.\.\. ok", text)))


def digest(path):
    try:
        return content_digest.file(path)
    except OSError:
        return None

pre = json.load(open(preflight))
lifecycle = pre.get("lifecycle", {})
resources = pre.get("resources", {})
parity = "residual_runtime_matches_training_conformance" in tests
payload = {
    "schema": "rillml-intelligence-product-integration-v1",
    "passed": status == 0 and bool(tests) and parity,
    "behavior_related_tests_passed": status == 0 and bool(tests),
    "ipc_available": "real_process_restart_preserves_learning" in tests,
    "conformance_parity": parity,
    "instances": int(resources.get("instances_measured", 0)),
    "state_lifecycle_passed": lifecycle.get("passed") is True,
    "feedback_attack_passed": pre.get("feedback_attacks", {}).get("passed") is True,
    "isolation_passed": pre.get("isolation", {}).get("passed") is True,
    "resource_passed": resources.get("passed") is True,
    "candidate": lifecycle.get("candidate"),
    "candidate_mode": lifecycle.get("candidate_mode"),
    "candidate_hidden": lifecycle.get("candidate_hidden"),
    "candidate_config_sha256": lifecycle.get("candidate_config_sha256"),
    "model_artifact": model_path,
    "model_sha256": digest(model_path),
    "conformance_artifact": trace_path,
    "conformance_sha256": digest(trace_path),
    "tests": tests,
    "command": "cargo test -p rill-runtime --test intelligence_runtime",
    "exit_code": status,
    "log_sha256": content_digest.file(log),
}
open(out, "w").write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
print("product:", "PASS" if payload["passed"] else "FAIL", f"({len(tests)} tests)")
sys.exit(0 if payload["passed"] else 1)
PY
}

cmd_evidence() {
  python3 "$ROOT/research/1.10-intelligence/scripts/build_evidence.py" \
    --artifacts "$A" --repo "$ROOT" || die "evidence build failed"
  python3 "$ROOT/research/1.10-intelligence/tools/check_evidence.py" \
    "$ROOT/research/1.10-intelligence/evidence/manifest.json" \
    --root "$ROOT/research/1.10-intelligence/evidence" --repo-root "$ROOT" \
    --mode research --protocol "$PROTO" \
    || die "research evidence record is invalid"
  python3 "$ROOT/research/1.10-intelligence/tools/check_evidence.py" \
    "$ROOT/research/1.10-intelligence/evidence/manifest.json" \
    --root "$ROOT/research/1.10-intelligence/evidence" --repo-root "$ROOT" \
    --mode pre --protocol "$PROTO" \
    || echo "pre stage is not satisfied (see blockers above)"
  echo "evidence: research record valid; see report/REPORT.md"
}

cmd_resume() {
  echo "resume: reruns only missing or invalid run reports"
  cmd_train
  cmd_validate
}

cmd_clean_dir() {
  local name=${1:-}
  [ -n "$name" ] || die "clean-dir needs a name"
  case $name in
    corpus|formal|validation|analysis|smoke|logs|cache|corrections) ;;
    *) die "refusing to clean unknown directory: $name" ;;
  esac
  rm -rf "$A/$name"
  echo "cleaned $A/$name"
}

cmd_holdout() {
  # Sealed Holdout: one-shot, independent executor only. The environment
  # variable is necessary but never sufficient: a protected identity file, the
  # model freeze list and an explicit acknowledgement are required as well, and
  # the registration is atomic (O_CREAT|O_EXCL) so a second evaluation cannot
  # start. Results and failure trails are never overwritten.
  [ -x "$SUITE" ] || die "suite binary missing: $SUITE (cargo build --release in tools/rillml-intelligence-suite)"
  [ -f "$PROTO" ] || die "protocol missing: $PROTO"
  [ -f "$HOLDOUT_ENTRY" ] || die "holdout entry tool missing: $HOLDOUT_ENTRY"
  local identity=${RILLML_HOLDOUT_IDENTITY:-}
  local freeze=${RILLML_HOLDOUT_FREEZE_LIST:-$DEV_A/freeze/freeze-list.json}
  [ "${RILLML_HOLDOUT_EXECUTOR:-}" = "independent" ] \
    || die "holdout is sealed: set RILLML_HOLDOUT_EXECUTOR=independent in the protected environment (never enough on its own)"
  [ -n "$identity" ] \
    || die "holdout needs --holdout-identity: set RILLML_HOLDOUT_IDENTITY to the protected read-only identity JSON"
  [ -f "$freeze" ] \
    || die "holdout needs the model freeze list (five seed checkpoints + unique delivered model + selection rule): $freeze"
  [ "${RILLML_HOLDOUT_ACKNOWLEDGE_ONE_SHOT:-}" = "one-shot" ] \
    || die "holdout needs an explicit acknowledgement: set RILLML_HOLDOUT_ACKNOWLEDGE_ONE_SHOT=one-shot"
  python3 "$HOLDOUT_ENTRY" \
    --artifacts "$A" --repo "$ROOT" \
    --holdout-identity "$identity" \
    --holdout-freeze-list "$freeze" \
    --acknowledge-one-shot \
    --suite "$SUITE" --protocol "$PROTO" \
    --split holdout --trajectories 600 --steps 512 \
    || die "holdout refused or failed; see $A/holdout (registration, access log, failure trail)"
  echo "holdout: one evaluation recorded under $A/holdout (results are immutable)"
}

cmd_dev2() {
  # v1.6 single development round: protocol-dev-v16.json, split dev2 /
  # dev2-validation, artifacts under dev-v16 and an append-only run ledger.
  # The formal train/validate/holdout commands are untouched by this path.
  [ -f "$DEV_PROTO" ] || die "dev2 protocol missing: $DEV_PROTO"
  require_suite
  PROTO=$DEV_PROTO
  PROTO_SHA=$(sha256sum "$PROTO" | cut -c1-12)
  CACHE="$DEV_A/cache/$PROTO_SHA"
  LOGS="$A/logs/dev2"
  mkdir -p "$DEV_A"/{corpus,formal/screening,formal/capacity,formal/finalist,formal/models,analysis,freeze} "$LOGS"
  : >"$LOGS/status.txt"

  # ---- corpora: new splits only, the sealed Holdout is never generated ----
  if [ ! -f "$DEV_A/corpus/dev2/manifest-dev2.json" ]; then
    "$SUITE" generate --protocol "$DEV_PROTO" --split dev2 --out "$DEV_A/corpus/dev2" \
      --trajectories 375 --steps 384 --blocks 5 >"$LOGS/generate-dev2.log" 2>&1 \
      || die "dev2 corpus generation failed"
    tail -3 "$LOGS/generate-dev2.log"
  else
    echo "dev2 corpus exists: $DEV_A/corpus/dev2"
  fi
  if [ ! -f "$DEV_A/corpus/dev2-validation/manifest-dev2-validation.json" ]; then
    "$SUITE" generate --protocol "$DEV_PROTO" --split dev2-validation \
      --out "$DEV_A/corpus/dev2-validation" --trajectories 300 --steps 384 --blocks 5 \
      >"$LOGS/generate-dev2-validation.log" 2>&1 || die "dev2-validation corpus generation failed"
    tail -3 "$LOGS/generate-dev2-validation.log"
  else
    echo "dev2-validation corpus exists: $DEV_A/corpus/dev2-validation"
  fi
  # Registered data gates are reported verbatim at full-split sample size. A dev
  # split that misses one gate is recorded as a deviation in REPORT-dev2.md; the
  # threshold itself is never re-tuned and the promotion gate stays unchanged.
  "$SUITE" quality --protocol "$DEV_PROTO" --dataset "$DEV_A/corpus/dev2" --split dev2 \
    --max-trajectories 375 --out "$DEV_A/corpus/quality-dev2.json" >"$LOGS/quality-dev2.log" 2>&1 \
    || die "dev2 quality evaluation failed to run"
  "$SUITE" quality --protocol "$DEV_PROTO" --dataset "$DEV_A/corpus/dev2-validation" \
    --split dev2-validation --max-trajectories 300 \
    --out "$DEV_A/corpus/quality-dev2-validation.json" >"$LOGS/quality-dev2-validation.log" 2>&1 \
    || die "dev2-validation quality evaluation failed to run"
  grep -q '"passed": true' "$DEV_A/corpus/quality-dev2.json" \
    || echo "dev2 quality: registered deviation recorded (see REPORT-dev2.md)"
  grep -q '"passed": true' "$DEV_A/corpus/quality-dev2-validation.json" \
    || echo "dev2-validation quality: registered deviation recorded (see REPORT-dev2.md)"
  "$SUITE" verify-stream --protocol "$DEV_PROTO" --dataset "$DEV_A/corpus/dev2" --split dev2 \
    --sample 3 --out "$DEV_A/corpus/stream-dev2.json" >"$LOGS/stream-dev2.log" 2>&1 \
    || die "dev2 stream verification failed"
  "$SUITE" corrections --protocol "$DEV_PROTO" --out "$DEV_A/corrections.json" \
    >"$LOGS/corrections.log" 2>&1 || die "dev2 corrections failed"
  "$SUITE" reliability --protocol "$DEV_PROTO" --out "$DEV_A/preflight.json" \
    >"$LOGS/preflight.log" 2>&1 || die "dev2 preflight failed"

  DEV_GENERATOR=$(python3 - "$DEV_A/corpus/dev2/manifest-dev2.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["generator_source_sha256"])
PY
  ) || die "dev2 corpus manifest has no generator digest"

  # ---- screening: 11 registered candidates x 5 seeds, same split and budget --
  local queue="$LOGS/queue-dev2.txt" candidate seed winner baseline
  : >"$queue"
  for seed in $SEEDS; do
    for candidate in $DEV_SCREENING_CANDIDATES; do
      echo "dev2_run '$LOGS/screening-$candidate-$seed.log' '$DEV_A/formal/screening/$candidate-$seed.json' dev2/screening/$candidate/$seed $candidate $seed dev2-screening dev2 375 384 $DEV2_SAW $(dev2_options "$candidate") $(dev2_dump "$candidate" "$DEV_A/formal/models/$candidate-$seed.json")" >>"$queue"
    done
    for candidate in $DEV_CAPACITY_CANDIDATES; do
      echo "dev2_run '$LOGS/capacity-$candidate-$seed.log' '$DEV_A/formal/capacity/$candidate-$seed.json' dev2/capacity/$candidate/$seed $candidate $seed dev2-capacity dev2 375 384 $DEV2_SAW $(dev2_options "$candidate") $(dev2_dump "$candidate" "$DEV_A/formal/models/$candidate-$seed.json")" >>"$queue"
    done
  done
  export A DEV_A DEV_PROTO DEV_DATA_VERSION DEV_PURPOSE DEV_GENERATOR DEV_FAMILIES BUILD
  [ -n "${RILLML_DEV2_RETRY_OF:-}" ] && export RILLML_DEV2_RETRY_OF
  export -f dev2_run dev2_round dev2_ledger_has dev2_options dev2_dump
  run_pool dev2 "$queue" || die "dev2 screening sweep failed"

  # ---- analysis of the screening round (baselines are same split and budget) --
  # Promotion is measured on the neural domain against the strongest eligible L1
  # reference (discounted LinUCB), exactly as in the formal protocol.
  "$SUITE" analyze --protocol "$DEV_PROTO" --runs "$DEV_A/formal/screening" \
    --baseline discounted_linucb --scope neural \
    --out "$DEV_A/analysis/analysis-dev2-neural.json" >"$LOGS/analyze-dev2-neural.log" 2>&1 \
    || die "dev2 neural analysis failed"
  "$SUITE" analyze --protocol "$DEV_PROTO" --runs "$DEV_A/formal/screening" \
    --baseline strong_simple --scope primary \
    --out "$DEV_A/analysis/analysis-dev2-primary.json" >"$LOGS/analyze-dev2-primary.log" 2>&1 \
    || die "dev2 primary analysis failed"
  "$SUITE" analyze --protocol "$DEV_PROTO" --runs "$DEV_A/formal/screening" \
    --baseline discounted_linucb --scope neural \
    --out "$DEV_A/analysis/analysis-dev2-vs-linucb.json" >"$LOGS/analyze-dev2-linucb.log" 2>&1 \
    || die "dev2 LinUCB analysis failed"
  "$SUITE" analyze --protocol "$DEV_PROTO" --runs "$DEV_A/formal/capacity" \
    --baseline-runs "$DEV_A/formal/screening" --baseline discounted_linucb --scope neural \
    --out "$DEV_A/analysis/analysis-dev2-capacity.json" >"$LOGS/analyze-dev2-capacity.log" 2>&1 \
    || die "dev2 capacity analysis failed"

  # ---- freeze: pre-registered rule, then exactly one dev2-validation round --
  python3 "$BUILD" --artifacts "$A" --repo "$ROOT" --dev2 --dev2-protocol "$DEV_PROTO" \
    >"$LOGS/dev2-evidence-screening.log" 2>&1 || true
  winner=$(python3 "$BUILD" --artifacts "$A" --repo "$ROOT" --dev2-print-selection \
    --dev2-protocol "$DEV_PROTO") || die "no dev2 candidate meets the pre-registered selection rule; the round stops before any Holdout access"
  echo "dev2: frozen candidate $winner (rule read from $(basename "$DEV_PROTO"))"

  : >"$queue"
  for seed in $SEEDS; do
    echo "dev2_run '$LOGS/validation-$winner-$seed.log' '$DEV_A/formal/finalist/$winner-$seed.json' dev2/validation/$winner/$seed $winner $seed dev2-validation dev2-validation 300 384 1 $(dev2_options "$winner") $(dev2_dump "$winner" "$DEV_A/formal/models/$winner-final-$seed.json") --export-model '$DEV_A/formal/models/$winner-final-$seed.export.json' --dump-conformance '$DEV_A/formal/models/$winner-final-$seed.conformance.json'" >>"$queue"
    for baseline in strong_simple discounted_linucb; do
      [ "$baseline" = "$winner" ] && continue
      echo "dev2_run '$LOGS/validation-$baseline-$seed.log' '$DEV_A/formal/finalist/$baseline-$seed.json' dev2/validation/$baseline/$seed $baseline $seed dev2-validation dev2-validation 300 384 1" >>"$queue"
    done
  done
  run_pool dev2-validation "$queue" || die "dev2 validation round failed"

  "$SUITE" analyze --protocol "$DEV_PROTO" --runs "$DEV_A/formal/finalist" \
    --baseline strong_simple --scope neural \
    --out "$DEV_A/analysis/analysis-dev2-validation-neural.json" \
    >"$LOGS/analyze-dev2-validation-neural.log" 2>&1 || die "dev2 validation neural analysis failed"
  "$SUITE" analyze --protocol "$DEV_PROTO" --runs "$DEV_A/formal/finalist" \
    --baseline strong_simple --scope primary \
    --out "$DEV_A/analysis/analysis-dev2-validation-primary.json" \
    >"$LOGS/analyze-dev2-validation-primary.log" 2>&1 || die "dev2 validation primary analysis failed"

  # ---- evidence: dev2 record + freeze list + independent dev2 mode check ----
  python3 "$BUILD" --artifacts "$A" --repo "$ROOT" --dev2 --dev2-protocol "$DEV_PROTO" \
    || echo "dev2 record is not PASS yet (see report/REPORT-dev2.md)"
  python3 "$CHECK" "$ROOT/research/1.10-intelligence/evidence/dev2/manifest.json" \
    --root "$ROOT/research/1.10-intelligence/evidence/dev2" --repo-root "$ROOT" \
    --mode dev2 --protocol "$DEV_PROTO" \
    || die "dev2 evidence record is invalid"
  echo "dev2: single development round recorded under $DEV_A (Holdout untouched)"
}

cmd_dev3() {
  # v1.7.1 final controlled round: generator v1.3 fix for D07/D09, a brand new
  # dev3 split, 1.584M screening for five candidates, then one 6.336M
  # confirmation of the selected candidate and its two L1 references. The
  # sealed Holdout is never generated or contacted.
  local DEV3_PROTO=${RILLML_DEV3_PROTOCOL:-$ROOT/research/1.10-intelligence/protocol/protocol-dev-v17.json}
  local DEV3_A=${RILLML_DEV3_ARTIFACTS:-$A/dev-v17}
  [ -f "$DEV3_PROTO" ] || die "dev3 protocol missing: $DEV3_PROTO"
  require_suite
  DEV_PROTO=$DEV3_PROTO
  DEV_A=$DEV3_A
  DEV_DATA_VERSION=dev3
  DEV_PURPOSE=dev3-selection
  DEV_FAMILIES=11
  DEV_SCREENING_CANDIDATES="strong_simple discounted_linucb tiny_mlp_residual mlp_capacity_small mlp_capacity_large"
  DEV_CAPACITY_CANDIDATES=""
  PROTO=$DEV3_PROTO
  PROTO_SHA=$(sha256sum "$PROTO" | cut -c1-12)
  CACHE="$DEV3_A/cache/$PROTO_SHA"
  LOGS="$A/logs/dev3"
  mkdir -p "$DEV3_A"/{corpus,formal/screening,formal/full,formal/models,formal/exports,analysis,aux} "$LOGS"
  : >"$LOGS/status.txt"

  if [ ! -f "$DEV3_A/corpus/dev3/manifest-dev3.json" ]; then
    "$SUITE" generate --protocol "$DEV3_PROTO" --split dev3 --out "$DEV3_A/corpus/dev3" \
      --trajectories 375 --steps 384 --blocks 5 >"$LOGS/generate-dev3.log" 2>&1 \
      || die "dev3 corpus generation failed"
  fi
  if [ ! -f "$DEV3_A/corpus/dev3-validation/manifest-dev3-validation.json" ]; then
    "$SUITE" generate --protocol "$DEV3_PROTO" --split dev3-validation \
      --out "$DEV3_A/corpus/dev3-validation" --trajectories 300 --steps 384 --blocks 5 \
      >"$LOGS/generate-dev3-validation.log" 2>&1 || die "dev3-validation generation failed"
  fi
  # Registered quality gates are hard requirements for this round: a failure
  # stops the round instead of being reported as a deviation.
  "$SUITE" quality --protocol "$DEV3_PROTO" --dataset "$DEV3_A/corpus/dev3" --split dev3 \
    --max-trajectories 375 --out "$DEV3_A/corpus/quality-dev3.json" >"$LOGS/quality-dev3.log" 2>&1 \
    || die "dev3 quality evaluation failed to run"
  grep -q '"passed": true' "$DEV3_A/corpus/quality-dev3.json" || die "dev3 quality gates failed"
  "$SUITE" quality --protocol "$DEV3_PROTO" --dataset "$DEV3_A/corpus/dev3-validation" \
    --split dev3-validation --max-trajectories 300 \
    --out "$DEV3_A/corpus/quality-dev3-validation.json" >"$LOGS/quality-dev3-validation.log" 2>&1 \
    || die "dev3-validation quality evaluation failed to run"
  grep -q '"passed": true' "$DEV3_A/corpus/quality-dev3-validation.json" \
    || die "dev3-validation quality gates failed"
  "$SUITE" verify-stream --protocol "$DEV3_PROTO" --dataset "$DEV3_A/corpus/dev3" --split dev3 \
    --sample 3 --out "$DEV3_A/corpus/stream-dev3.json" >"$LOGS/stream-dev3.log" 2>&1 \
    || die "dev3 stream verification failed"
  "$SUITE" corrections --protocol "$DEV3_PROTO" --out "$DEV3_A/corrections.json" \
    >"$LOGS/corrections.log" 2>&1 || die "dev3 corrections failed"
  "$SUITE" reliability --protocol "$DEV3_PROTO" --out "$DEV3_A/preflight.json" \
    >"$LOGS/preflight.log" 2>&1 || die "dev3 preflight failed"

  DEV_GENERATOR=$(python3 - "$DEV3_A/corpus/dev3/manifest-dev3.json" <<'PY'
import json, sys
print(json.load(open(sys.argv[1]))["generator_source_sha256"])
PY
  ) || die "dev3 corpus manifest has no generator digest"

  local queue="$LOGS/queue-dev3.txt" candidate seed winner baseline
  : >"$queue"
  for seed in $SEEDS; do
    for candidate in $DEV_SCREENING_CANDIDATES; do
      echo "dev2_run '$LOGS/screening-$candidate-$seed.log' '$DEV3_A/formal/screening/$candidate-$seed.json' dev3/screening/$candidate/$seed $candidate $seed dev3-screening dev3 375 384 0 $(dev2_options "$candidate")" >>"$queue"
    done
  done
  export A DEV_A DEV_PROTO DEV_DATA_VERSION DEV_PURPOSE DEV_GENERATOR DEV_FAMILIES BUILD
  export -f dev2_run dev2_round dev2_ledger_has dev2_options dev2_dump
  run_pool dev3 "$queue" || die "dev3 screening sweep failed"

  "$SUITE" analyze --protocol "$DEV3_PROTO" --runs "$DEV3_A/formal/screening" \
    --baseline discounted_linucb --scope neural \
    --out "$DEV3_A/analysis/analysis-dev3-neural.json" >"$LOGS/analyze-dev3-neural.log" 2>&1 \
    || die "dev3 neural analysis failed"
  "$SUITE" analyze --protocol "$DEV3_PROTO" --runs "$DEV3_A/formal/screening" \
    --baseline strong_simple --scope primary \
    --out "$DEV3_A/analysis/analysis-dev3-primary.json" >"$LOGS/analyze-dev3-primary.log" 2>&1 \
    || die "dev3 primary analysis failed"

  # The rule is read from the frozen protocol. No candidate meeting every gate
  # means no freeze: the round stops before the full-budget confirmation unless
  # an explicit diagnostic candidate is named.
  winner=$(python3 "$BUILD" --artifacts "$A" --repo "$ROOT" --dev3-print-selection \
    --dev3-protocol "$DEV3_PROTO") || winner=""
  if [ -z "$winner" ]; then
    winner=${RILLML_DEV3_FULL_CANDIDATE:-}
    [ -n "$winner" ] && echo "dev3: no candidate met the promotion rule; full-budget diagnosis of $winner only"
  fi
  if [ -n "$winner" ]; then
    : >"$queue"
    for seed in $SEEDS; do
      local extra
      extra=$(dev2_options "$winner")
      echo "dev2_run '$LOGS/full-$winner-$seed.log' '$DEV3_A/formal/full/$winner-$seed.json' dev3/full/$winner/$seed $winner $seed dev3-full dev3 1500 384 1 $extra" >>"$queue"
      for baseline in strong_simple discounted_linucb; do
        [ "$baseline" = "$winner" ] && continue
        echo "dev2_run '$LOGS/full-$baseline-$seed.log' '$DEV3_A/formal/full/$baseline-$seed.json' dev3/full/$baseline/$seed $baseline $seed dev3-full dev3 1500 384 1" >>"$queue"
      done
    done
    run_pool dev3-full "$queue" || die "dev3 full-budget confirmation failed"
    "$SUITE" analyze --protocol "$DEV3_PROTO" --runs "$DEV3_A/formal/full" \
      --baseline strong_simple --scope primary \
      --out "$DEV3_A/analysis/analysis-dev3-full-primary.json" >"$LOGS/analyze-dev3-full-primary.log" 2>&1 \
      || die "dev3 full primary analysis failed"
    "$SUITE" analyze --protocol "$DEV3_PROTO" --runs "$DEV3_A/formal/full" \
      --baseline discounted_linucb --scope neural \
      --out "$DEV3_A/analysis/analysis-dev3-full-neural.json" >"$LOGS/analyze-dev3-full-neural.log" 2>&1 \
      || die "dev3 full neural analysis failed"
  fi

  python3 "$BUILD" --artifacts "$A" --repo "$ROOT" --dev3 --dev3-protocol "$DEV3_PROTO" \
    || echo "dev3 record is not PASS (see report/REPORT-dev3.md)"
  python3 "$CHECK" "$ROOT/research/1.10-intelligence/evidence/dev3/manifest.json" \
    --root "$ROOT/research/1.10-intelligence/evidence/dev3" --repo-root "$ROOT" \
    --mode dev3 --protocol "$DEV3_PROTO" \
    || die "dev3 evidence record is invalid"
  echo "dev3: controlled round recorded under $DEV3_A (Holdout untouched)"
}

cmd_all() {
  cmd_generate
  cmd_verify
  cmd_train
  cmd_validate
  cmd_aggregate
  cmd_product
  cmd_evidence
}

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//'
}

case ${1:-all} in
  smoke) cmd_smoke ;;
  generate) cmd_generate ;;
  verify) cmd_verify ;;
  train) cmd_train ;;
  validate) cmd_validate ;;
  aggregate) cmd_aggregate ;;
  product) cmd_product ;;
  evidence) cmd_evidence ;;
  dev2) cmd_dev2 ;;
  dev3) cmd_dev3 ;;
  base) python3 "$REPO/research/1.10-intelligence/tools/base_acceptance.py" \
      --repo "$REPO" --artifacts "$A" \
      --out "$REPO/research/1.10-intelligence/evidence/base/BASE.json" \
    && python3 "$CHECK" "$REPO/research/1.10-intelligence/evidence/base/manifest.json" \
      --root "$REPO/research/1.10-intelligence/evidence/base" --repo-root "$REPO" --mode base ;;
  resume) cmd_resume ;;
  clean-dir) shift; cmd_clean_dir "$@" ;;
  holdout) cmd_holdout ;;
  all) cmd_all ;;
  -h|--help|help) usage ;;
  *) usage; die "unknown command: $1" ;;
esac
