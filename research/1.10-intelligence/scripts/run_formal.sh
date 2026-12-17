#!/bin/bash
# RillML 1.10 intelligence — single formal entry point.
#
#   run_formal.sh [smoke|generate|verify|train|validate|aggregate|product|
#                  evidence|resume|clean-dir <name>|holdout|all]
#
# Everything is deterministic and resumable: an existing, parseable run report
# for the same candidate/seed/stage is reused. Caches are keyed by the full
# protocol digest and by the pretraining configuration, so a protocol change
# never reuses stale weights. `holdout` is a separate entry point and refuses to
# run unless an independent executor is registered in this environment.
set -u

ROOT=$(cd "$(dirname "$0")/../../.." && pwd)
PROTO="$ROOT/research/1.10-intelligence/protocol/protocol.json"
SUITE=${RILLML_SUITE:-$ROOT/tools/rillml-intelligence-suite/target/release/rillml-intelligence-suite}
A=${RILLML_ARTIFACTS:-$ROOT/research-artifacts/1.10-intelligence}
JOBS=${RILLML_JOBS:-5}
SEEDS="1101 2202 3303 4404 5505"
L1_CANDIDATES="shared action_ewma context_ewma strong_simple exp4 gating residual_fusion linear_residual discounted_linucb"
NEURAL_CANDIDATES="tiny_mlp_direct tiny_mlp_residual pooling transformer_t0 transformer_t1 transformer_t2 transformer_t3 multihead_mlp ssl_transfer ssl_frozen"
CAPACITY_CANDIDATES="mlp_capacity_small mlp_capacity_large mlp_capacity_xl"
RELIABILITY_CANDIDATES="tiny_mlp_replay tiny_mlp_anchor"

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
    echo "run_one '$LOGS/finalist-tiny_mlp_residual-$seed.log' '$A/formal/finalist/tiny_mlp_residual-$seed.json' tiny_mlp_residual $seed finalist train 1500 384 --hidden 40 --learning-rate 0.1 --dump-model '$A/formal/models/tiny_mlp_residual-final-$seed.json'" >>"$queue"
  done
  run_pool neural "$queue" || die "neural/capacity/reliability sweep failed"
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
  # Same registered round, two extra evaluation modes for the frozen finalist:
  #   frozen  -> restore the full-budget checkpoint, no weight updates
  #   online  -> restore it and keep learning (delayed feedback)
  for mode in frozen online; do
    mkdir -p "$A/validation-$mode"
    : >"$queue"
    for seed in $SEEDS; do
      local extra=""
      [ "$mode" = frozen ] && extra="--freeze-weights"
      echo "run_one '$LOGS/validation-$mode-tiny_mlp_residual-$seed.log' '$A/validation-$mode/tiny_mlp_residual-$seed.json' tiny_mlp_residual $seed validation validation 300 384 --hidden 40 --learning-rate 0.1 --init-weights '$A/formal/models/tiny_mlp_residual-final-$seed.json' $extra" >>"$queue"
    done
    run_pool "validation-$mode" "$queue" || die "validation $mode mode failed"
  done
  echo "validate: one round recorded (cold start, frozen inference and online update reported separately)"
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
    "$SUITE" analyze $common --runs "$A/validation-$mode" --baseline-runs "$A/validation" \
      --baseline discounted_linucb --scope primary \
      --out "$A/analysis/analysis-validation-$mode-primary.json" >"$LOGS/analyze-validation-$mode-primary.log" 2>&1 || die "analysis validation $mode primary failed"
    "$SUITE" analyze $common --runs "$A/validation-$mode" --baseline-runs "$A/validation" \
      --baseline discounted_linucb --scope neural \
      --out "$A/analysis/analysis-validation-$mode-neural.json" >"$LOGS/analyze-validation-$mode-neural.log" 2>&1 || die "analysis validation $mode neural failed"
  done
  if [ -d "$A/validation" ]; then
    "$SUITE" analyze $common --runs "$A/validation" --baseline discounted_linucb --scope primary \
      --out "$A/analysis/analysis-validation-primary.json" >"$LOGS/analyze-validation-primary.log" 2>&1 || die "analysis validation primary failed"
    "$SUITE" analyze $common --runs "$A/validation" --baseline discounted_linucb --scope neural \
      --out "$A/analysis/analysis-validation-neural.json" >"$LOGS/analyze-validation-neural.log" 2>&1 || die "analysis validation neural failed"
  fi
  echo "aggregate: $(ls "$A/analysis" | wc -l) analyses written"
}

cmd_product() {
  mkdir -p "$A/product" "$LOGS"
  local status=0
  cargo test --manifest-path "$ROOT/Cargo.toml" -p rill-runtime --test intelligence_runtime \
    >"$LOGS/product-integration.log" 2>&1 || status=$?
  python3 - "$A/product/integration.json" "$status" "$LOGS/product-integration.log" \
    "$A/preflight.json" <<'PY'
import hashlib, json, re, sys

out, status, log, preflight = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
text = open(log, encoding="utf-8", errors="replace").read()
tests = sorted(set(re.findall(r"test (\w+) \.\.\. ok", text)))
pre = json.load(open(preflight))
lifecycle = pre.get("lifecycle", {})
resources = pre.get("resources", {})
payload = {
    "schema": "rillml-intelligence-product-integration-v1",
    "passed": status == 0 and bool(tests),
    "behavior_related_tests_passed": status == 0 and bool(tests),
    "ipc_available": "real_process_restart_preserves_learning" in tests,
    "instances": int(resources.get("instances_measured", 0)),
    "state_lifecycle_passed": lifecycle.get("passed") is True,
    "feedback_attack_passed": pre.get("feedback_attacks", {}).get("passed") is True,
    "isolation_passed": pre.get("isolation", {}).get("passed") is True,
    "resource_passed": resources.get("passed") is True,
    "candidate": lifecycle.get("candidate"),
    "candidate_mode": lifecycle.get("candidate_mode"),
    "candidate_hidden": lifecycle.get("candidate_hidden"),
    "candidate_config_sha256": lifecycle.get("candidate_config_sha256"),
    "tests": tests,
    "command": "cargo test -p rill-runtime --test intelligence_runtime",
    "exit_code": status,
    "log_sha256": hashlib.sha256(open(log, "rb").read()).hexdigest(),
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
  # Sealed Holdout: only an independent executor may unlock it.
  [ "${RILLML_HOLDOUT_EXECUTOR:-}" = "independent" ] \
    || die "holdout is sealed: no independent executor registered (set RILLML_HOLDOUT_EXECUTOR=independent in the protected environment)"
  [ -f "$A/holdout/manifest-holdout.json" ] \
    || die "holdout corpus missing: the independent executor must generate it from the sealed seed commitment"
  require_suite
  mkdir -p "$A/holdout-runs" "$LOGS"
  for seed in $SEEDS; do
    "$SUITE" run --protocol "$PROTO" --candidate discounted_linucb --stage holdout --split holdout \
      --trajectories 600 --steps 512 --blocks 5 --seed "$seed" --pretrain-cache "$CACHE" \
      --out "$A/holdout-runs/discounted_linucb-$seed.json" >"$LOGS/holdout-l1-$seed.log" 2>&1 \
      || die "holdout baseline run failed"
    "$SUITE" run --protocol "$PROTO" --candidate tiny_mlp_residual --stage holdout --split holdout \
      --trajectories 600 --steps 512 --blocks 5 --seed "$seed" --hidden 40 --learning-rate 0.1 \
      --pretrain-cache "$CACHE" --out "$A/holdout-runs/tiny_mlp_residual-$seed.json" \
      >"$LOGS/holdout-neural-$seed.log" 2>&1 || die "holdout candidate run failed"
  done
  "$SUITE" analyze --protocol "$PROTO" --runs "$A/holdout-runs" --baseline discounted_linucb \
    --scope neural --out "$A/analysis/analysis-holdout-neural.json" >"$LOGS/analyze-holdout.log" 2>&1 \
    || die "holdout analysis failed"
  echo "holdout: one evaluation recorded under $A/holdout-runs"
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
  sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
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
  resume) cmd_resume ;;
  clean-dir) shift; cmd_clean_dir "$@" ;;
  holdout) cmd_holdout ;;
  all) cmd_all ;;
  -h|--help|help) usage ;;
  *) usage; die "unknown command: $1" ;;
esac
