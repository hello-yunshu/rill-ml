#!/usr/bin/env bash
# Reproduce real native and wasm32 executions and preserve all evidence.
set -euo pipefail

TOOL_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO_DIR="$(cd "$TOOL_DIR/../.." && pwd)"
EVIDENCE_DIR="${EVIDENCE_DIR:-/Users/yunshu/Documents/GitHub/.rillml-v83/evidence/wasm}"
mkdir -p "$EVIDENCE_DIR"
cd "$TOOL_DIR"

NATIVE_BIN="target/release/rillml-intelligence-wasm-native"
WASM_TARGET="target/wasm32-unknown-unknown/release/rillml_intelligence_wasm_probe.wasm"
WASM_EVIDENCE="$EVIDENCE_DIR/rillml-intelligence-probe.wasm"
INPUT="$TOOL_DIR/probe-input.json"

{
  echo "# RillML v8.3 native/WASM intelligence probe commands"
  echo "# working directory: $TOOL_DIR"
  echo "# evidence directory: $EVIDENCE_DIR"
  echo 'cargo fmt -- src/lib.rs src/main.rs'
  echo 'cargo check --release --locked --offline'
  echo 'cargo build --release --locked --offline --bin rillml-intelligence-wasm-native'
  echo 'cargo build --release --locked --offline --target wasm32-unknown-unknown'
  echo "cp $WASM_TARGET $WASM_EVIDENCE"
  echo "$NATIVE_BIN probe-input.json > native.stdout.json 2> native.stderr.log"
  echo "node scripts/run-node.mjs $WASM_EVIDENCE probe-input.json > wasm.stdout.json 2> wasm.stderr.log"
  echo "$NATIVE_BIN probe-input.json > native.repeat.stdout.json"
  echo "node scripts/run-node.mjs $WASM_EVIDENCE probe-input.json > wasm.repeat.stdout.json 2> wasm.repeat.stderr.log"
  echo "node scripts/compare.mjs native.stdout.json wasm.stdout.json $WASM_EVIDENCE comparison.json native.repeat.stdout.json wasm.repeat.stdout.json"
} > "$EVIDENCE_DIR/commands.log"

{
  echo "date_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "uname=$(uname -a)"
  rustc --version --verbose
  cargo --version --verbose
  rustup target list --installed
  node --version
  node -p "JSON.stringify({v8:process.versions.v8,platform:process.platform,arch:process.arch})"
} > "$EVIDENCE_DIR/toolchain.log" 2>&1

cargo fmt -- src/lib.rs src/main.rs
cargo fmt --check -- src/lib.rs src/main.rs
cargo check --release --locked --offline > "$EVIDENCE_DIR/cargo-check-native.log" 2>&1
cargo build --release --locked --offline --bin rillml-intelligence-wasm-native > "$EVIDENCE_DIR/cargo-build-native.log" 2>&1
cargo build --release --locked --offline --target wasm32-unknown-unknown > "$EVIDENCE_DIR/cargo-build-wasm.log" 2>&1
cp "$WASM_TARGET" "$WASM_EVIDENCE"

"$NATIVE_BIN" "$INPUT" > "$EVIDENCE_DIR/native.stdout.json" 2> "$EVIDENCE_DIR/native.stderr.log"
node scripts/run-node.mjs "$WASM_EVIDENCE" "$INPUT" > "$EVIDENCE_DIR/wasm.stdout.json" 2> "$EVIDENCE_DIR/wasm.stderr.log"
"$NATIVE_BIN" "$INPUT" > "$EVIDENCE_DIR/native.repeat.stdout.json" 2> "$EVIDENCE_DIR/native.repeat.stderr.log"
node scripts/run-node.mjs "$WASM_EVIDENCE" "$INPUT" > "$EVIDENCE_DIR/wasm.repeat.stdout.json" 2> "$EVIDENCE_DIR/wasm.repeat.stderr.log"

node scripts/compare.mjs \
  "$EVIDENCE_DIR/native.stdout.json" \
  "$EVIDENCE_DIR/wasm.stdout.json" \
  "$WASM_EVIDENCE" \
  "$EVIDENCE_DIR/comparison.json" \
  "$EVIDENCE_DIR/native.repeat.stdout.json" \
  "$EVIDENCE_DIR/wasm.repeat.stdout.json" | tee "$EVIDENCE_DIR/comparison-summary.log"

(
  cd "$REPO_DIR"
  shasum -a 256 \
    Cargo.toml Cargo.lock \
    crates/rill-intelligence/Cargo.toml \
    crates/rill-intelligence/src/lib.rs \
    crates/rill-intelligence/src/neural/*.rs \
    crates/rill-intelligence/src/tensor.rs
) > "$EVIDENCE_DIR/protected-files.after.sha256"

if [[ -f /tmp/rillml-v83-before.sha256 ]]; then
  cp /tmp/rillml-v83-before.sha256 "$EVIDENCE_DIR/protected-files.before.sha256"
fi
if [[ -f "$EVIDENCE_DIR/protected-files.before.sha256" ]]; then
  if diff -u "$EVIDENCE_DIR/protected-files.before.sha256" "$EVIDENCE_DIR/protected-files.after.sha256" > "$EVIDENCE_DIR/protected-files.diff"; then
    echo "protected_files_unchanged_since_probe_start=yes" | tee "$EVIDENCE_DIR/scope-verification.log"
  else
    echo "protected_files_unchanged_since_probe_start=no" | tee "$EVIDENCE_DIR/scope-verification.log"
    exit 1
  fi
fi

cp "$INPUT" "$EVIDENCE_DIR/probe-input.json"
cp Cargo.lock "$EVIDENCE_DIR/probe-Cargo.lock"
(cd "$TOOL_DIR" && shasum -a 256 probe-input.json) > "$EVIDENCE_DIR/probe-input.sha256"
shasum -a 256 "$NATIVE_BIN" > "$EVIDENCE_DIR/native-binary.sha256"
(
  cd "$TOOL_DIR"
  shasum -a 256 \
    Cargo.toml Cargo.lock probe-input.json \
    src/lib.rs src/main.rs \
    scripts/run-node.mjs scripts/compare.mjs scripts/run-evidence.sh
) > "$EVIDENCE_DIR/probe-source.sha256"
(
  cd "$EVIDENCE_DIR"
  shasum -a 256 \
    rillml-intelligence-probe.wasm \
    native.stdout.json wasm.stdout.json \
    native.repeat.stdout.json wasm.repeat.stdout.json \
    native-binary.sha256 \
    comparison.json comparison-summary.log \
    probe-input.json probe-input.sha256 probe-Cargo.lock probe-source.sha256 \
    commands.log toolchain.log protected-files.after.sha256 scope-verification.log
) > "$EVIDENCE_DIR/SHA256SUMS"

echo "evidence=$EVIDENCE_DIR"
