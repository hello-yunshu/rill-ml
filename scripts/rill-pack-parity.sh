#!/usr/bin/env bash
# Byte-level parity suite for the two `rill-pack` implementations.
#
# The Zig tool (`tools/rill-pack-zig`) is the default implementation; the Rust
# binary (`cargo build -p rill-runtime --bin rill-pack`) is the reference. This
# script proves that both directions agree on the repository fixtures, on the
# existing signed artefacts and on the JSON/number contract the signature is
# computed over.
#
# Usage:
#   ./scripts/build-rill-pack.sh                  # Zig build (default)
#   ./scripts/build-rill-pack.sh --impl rust      # Rust reference
#   ./scripts/rill-pack-parity.sh
#
# Optional environment:
#   RUST_PACK   Rust reference binary (default target/release/rill-pack)
#   ZIG_PACK    Zig binary          (default target/rill-pack-zig/host/bin/rill-pack)
#   ZIG_TOOLS   dir with keygen/floatcheck/jsoncanon (defaults to the Zig bin dir)
#   ORACLE      Rust byte oracle; built on demand from tools/rill-pack-zig/oracle
#   EXTERNAL_MODEL_PACK / EXTERNAL_MODEL_KEY_ID / EXTERNAL_MODEL_PUB
#               existing signed model pack to cross-verify (e.g. a shipped asset)
#   EXTERNAL_HANDLER_PACK / EXTERNAL_HANDLER_KEY_ID / EXTERNAL_HANDLER_PUB
#               existing signed handler pack to cross-verify
#
# Checks that need a binary that cannot be built here are reported as SKIP with
# the concrete reason instead of being silently dropped.

set -uo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"
WORK="${WORK:-$(mktemp -d)}"

RUST_PACK="${RUST_PACK:-$ROOT/target/release/rill-pack}"
if [[ -z "${ZIG_PACK:-}" ]]; then
  # The Zig build writes to target/rill-pack-zig/<target>/bin (see
  # scripts/build-rill-pack.sh); prefer the host build so a cross-compiled
  # binary is never picked up by accident.
  HOST_TRIPLE="$(rustc -vV 2>/dev/null | awk '/^host: / {print $2}' || true)"
  if [[ -n "$HOST_TRIPLE" && -x "$ROOT/target/rill-pack-zig/$HOST_TRIPLE/bin/rill-pack" ]]; then
    ZIG_PACK="$ROOT/target/rill-pack-zig/$HOST_TRIPLE/bin/rill-pack"
  else
    ZIG_PACK="$(ls -t "$ROOT"/target/rill-pack-zig/*/bin/rill-pack 2>/dev/null | head -1 || true)"
  fi
fi
ZIG_TOOLS="${ZIG_TOOLS:-$(dirname "$ZIG_PACK")}"

pass=0
fail=0
skip=0

ok() { echo "PASS  $*"; pass=$((pass + 1)); }
bad() { echo "FAIL  $*"; fail=$((fail + 1)); }
skipped() { echo "SKIP  $*"; skip=$((skip + 1)); }

check_equal() { # label file_a file_b
  if cmp -s "$2" "$3"; then ok "$1"; else bad "$1 ($2 vs $3)"; fi
}

echo "work directory: $WORK"

# ── oracle (Rust reference for bytes, not behaviour) ────────────────────────
if [[ -z "${ORACLE:-}" ]]; then
  if [[ -x "$ROOT/target/rill-pack-parity/oracle" ]]; then
    ORACLE="$ROOT/target/rill-pack-parity/oracle"
  elif command -v cargo >/dev/null 2>&1; then
    if cargo build --quiet --release --manifest-path tools/rill-pack-zig/oracle/Cargo.toml \
        --target-dir "$ROOT/target/rill-pack-parity" >/dev/null 2>&1; then
      ORACLE="$ROOT/target/rill-pack-parity/release/oracle"
    fi
  fi
fi

# ── 1. number rendering ─────────────────────────────────────────────────────
echo "== number rendering (serde_json shortest round-trip) =="
if [[ -n "${ORACLE:-}" && -x "$ORACLE" && -x "$ZIG_TOOLS/floatcheck" ]]; then
  python3 - "$WORK/floats.txt" <<'PY'
import random, struct, sys
random.seed(20261214)
bits = []
for value in (0.0, -0.0, 1.0, -1.0, 0.1, 1e300, 1e-300, 1.5e-7, 1e-6, 1e15, 1e16,
              5e-324, 1.7976931348623157e308, 2.2250738585072014e-308, 100.0, 1e-5):
    bits.append(struct.unpack('<Q', struct.pack('<d', value))[0])
for exponent in range(-323, 309):
    bits.append(struct.unpack('<Q', struct.pack('<d', float('1e%d' % exponent)))[0])
while len(bits) < 120000:
    candidate = random.getrandbits(64)
    if (candidate >> 52) & 0x7FF != 0x7FF:
        bits.append(candidate)
open(sys.argv[1], 'w').write('\n'.join('%016x' % b for b in bits) + '\n')
PY
  "$ORACLE" floats < "$WORK/floats.txt" > "$WORK/floats.rust"
  "$ZIG_TOOLS/floatcheck" < "$WORK/floats.txt" > "$WORK/floats.zig"
  check_equal "number rendering byte-identical ($(wc -l < "$WORK/floats.zig") values)" \
    "$WORK/floats.rust" "$WORK/floats.zig"
else
  skipped "number oracle unavailable (set ORACLE=... to a built tools/rill-pack-zig/oracle)"
fi

# ── 2. canonical JSON ───────────────────────────────────────────────────────
echo "== canonical JSON =="
if [[ -n "${ORACLE:-}" && -x "$ORACLE" && -x "$ZIG_TOOLS/jsoncanon" ]]; then
  canon_fail=0
  while IFS= read -r document; do
    rust=$("$ORACLE" canon <<< "$document")
    zig=$("$ZIG_TOOLS/jsoncanon" <<< "$document")
    if [[ "$rust" != "$zig" ]]; then bad "canonical JSON mismatch: $document"; canon_fail=1; fi
  done <<'JSON'
{"b":2,"a":1}
{"dup":1,"dup":2}
{"big":18446744073709551615,"over":18446744073709551616,"neg":-9223372036854775808}
{"s":"quote\" back\\ slash/ bell\b tab\t nl\n ff\f cr\r del\u007f nul\u0000"}
{"u":"\u00e9\u4e2d\u6587\ud83d\ude00"}
{"empty":{},"earr":[],"deep":[[[[[1]]]]],"t":1.0}
{"e":1E+3,"f":1.5e-5,"g":-1.25E2,"zero":0,"nzero":-0}
{"huge":10000000000000000000000000000000000000000,"tiny":1e-400}
JSON
  if [[ "$canon_fail" == "0" ]]; then ok "canonical JSON byte-identical on the fixture set"; fi
else
  skipped "canonical JSON oracle unavailable (set ORACLE=...)"
fi

# ── 3. rill-pack: fixtures + cross-verification ─────────────────────────────
echo "== rill-pack =="
MODEL_MANIFEST="$ROOT/models/example-default/manifest.json"
MODEL_JSON="$ROOT/models/example-default/model.json"
HANDLER_MANIFEST="$ROOT/handlers/echo-handler/manifest.json"
HANDLER_WASM="$ROOT/crates/rill-runtime/tests/fixtures/handler-v1-component.wasm"

KEYS_OK=1
for binary in "$RUST_PACK" "$ZIG_PACK" "$ZIG_TOOLS/keygen"; do
  [[ -x "$binary" ]] || { KEYS_OK=0; skipped "missing binary: $binary"; }
done

if [[ "$KEYS_OK" == "1" ]]; then
  SEED=0707070707070707070707070707070707070707070707070707070707070707
  PUB="$("$ZIG_TOOLS/keygen" "$SEED")"
  KEY_ID="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["publisherKeyId"])' "$MODEL_MANIFEST")"
  HANDLER_KEY_ID="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["publisherKeyId"])' "$HANDLER_MANIFEST")"
  export RILL_SIGNING_KEY_HEX="$SEED"

  "$RUST_PACK" create --manifest "$MODEL_MANIFEST" --model "$MODEL_JSON" \
    --output "$WORK/model.rust.rillpack" || bad "Rust could not create the model pack"
  "$ZIG_PACK" create --manifest "$MODEL_MANIFEST" --model "$MODEL_JSON" \
    --output "$WORK/model.zig.rillpack" || bad "Zig could not create the model pack"
  "$RUST_PACK" create-handler --manifest "$HANDLER_MANIFEST" --module "$HANDLER_WASM" \
    --output "$WORK/handler.rust.rillhandler" || bad "Rust could not create the handler pack"
  "$ZIG_PACK" create-handler --manifest "$HANDLER_MANIFEST" --module "$HANDLER_WASM" \
    --output "$WORK/handler.zig.rillhandler" || bad "Zig could not create the handler pack"

  if python3 - "$WORK" <<'PY'
import sys, zipfile
work = sys.argv[1]
failed = False
for label, name in (("model", "model"), ("handler", "handler")):
    suffix = ".rillpack" if name == "model" else ".rillhandler"
    rust = zipfile.ZipFile(f'{work}/{name}.rust{suffix}')
    zig = zipfile.ZipFile(f'{work}/{name}.zig{suffix}')
    if rust.namelist() != zig.namelist():
        print(f"FAIL  {label} entry list {rust.namelist()} vs {zig.namelist()}")
        failed = True
        continue
    for entry in rust.namelist():
        same = rust.read(entry) == zig.read(entry)
        print(f"      {label}:{entry:34} {'identical' if same else 'DIFFERS'}")
        if not same:
            failed = True
print("FAIL  per-entry byte comparison" if failed else
      "PASS  every signed entry is byte-identical (manifest, payload, checksums, signature)")
raise SystemExit(1 if failed else 0)
PY
  then pass=$((pass + 1)); else fail=$((fail + 1)); fi

  "$RUST_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB" >/dev/null \
    && ok "Rust verifies the Zig-built model pack" || bad "Rust rejects the Zig-built model pack"
  "$RUST_PACK" inspect-handler --handler "$WORK/handler.zig.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB" >/dev/null \
    && ok "Rust verifies the Zig-built handler pack" || bad "Rust rejects the Zig-built handler pack"
  "$ZIG_PACK" verify --pack "$WORK/model.rust.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB" >/dev/null \
    && ok "Zig verifies the Rust-built model pack" || bad "Zig rejects the Rust-built model pack"
  "$ZIG_PACK" inspect-handler --handler "$WORK/handler.rust.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB" >/dev/null \
    && ok "Zig verifies the Rust-built handler pack" || bad "Zig rejects the Rust-built handler pack"

  # Inspection output is the user-visible surface: it must be byte-identical.
  "$RUST_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.model.rust.json"
  "$ZIG_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.model.zig.json"
  check_equal "model inspection output (stdout)" "$WORK/inspect.model.rust.json" "$WORK/inspect.model.zig.json"
  "$RUST_PACK" inspect-handler --handler "$WORK/handler.zig.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.handler.rust.json"
  "$ZIG_PACK" inspect-handler --handler "$WORK/handler.zig.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.handler.zig.json"
  check_equal "handler inspection output (stdout)" "$WORK/inspect.handler.rust.json" "$WORK/inspect.handler.zig.json"

  # Negative paths: a wrong key or key id must be rejected by both.
  "$ZIG_PACK" verify --pack "$WORK/model.rust.rillpack" --key-id "$KEY_ID" --public-key-hex "$SEED" >/dev/null 2>&1 \
    && bad "Zig accepted a wrong public key" || ok "Zig rejects a wrong public key"
  "$ZIG_PACK" verify --pack "$WORK/model.rust.rillpack" --key-id wrong-key --public-key-hex "$PUB" >/dev/null 2>&1 \
    && bad "Zig accepted a wrong key id" || ok "Zig rejects a wrong key id"
else
  skipped "rill-pack parity needs both binaries (build them with scripts/build-rill-pack.sh)"
fi

# ── 4. existing signed artefacts ────────────────────────────────────────────
echo "== existing signed artefacts =="
if [[ -n "${EXTERNAL_MODEL_PACK:-}" ]]; then
  if [[ -x "$RUST_PACK" && -x "$ZIG_PACK" ]]; then
    "$RUST_PACK" verify --pack "$EXTERNAL_MODEL_PACK" \
      --key-id "$EXTERNAL_MODEL_KEY_ID" --public-key-hex "$EXTERNAL_MODEL_PUB" > "$WORK/ext.model.rust.json" \
      && "$ZIG_PACK" verify --pack "$EXTERNAL_MODEL_PACK" \
        --key-id "$EXTERNAL_MODEL_KEY_ID" --public-key-hex "$EXTERNAL_MODEL_PUB" > "$WORK/ext.model.zig.json" \
      && check_equal "existing model pack: inspection byte-identical" "$WORK/ext.model.rust.json" "$WORK/ext.model.zig.json" \
      || bad "existing model pack could not be verified by both tools"
  else
    skipped "existing model pack given but a rill-pack binary is missing"
  fi
else
  skipped "no EXTERNAL_MODEL_PACK supplied"
fi

if [[ -n "${EXTERNAL_HANDLER_PACK:-}" ]]; then
  if [[ -x "$RUST_PACK" && -x "$ZIG_PACK" ]]; then
    "$RUST_PACK" inspect-handler --handler "$EXTERNAL_HANDLER_PACK" \
      --key-id "$EXTERNAL_HANDLER_KEY_ID" --public-key-hex "$EXTERNAL_HANDLER_PUB" > "$WORK/ext.handler.rust.json" \
      && "$ZIG_PACK" inspect-handler --handler "$EXTERNAL_HANDLER_PACK" \
        --key-id "$EXTERNAL_HANDLER_KEY_ID" --public-key-hex "$EXTERNAL_HANDLER_PUB" > "$WORK/ext.handler.zig.json" \
      && check_equal "existing handler pack: inspection byte-identical" "$WORK/ext.handler.rust.json" "$WORK/ext.handler.zig.json" \
      || bad "existing handler pack could not be verified by both tools"
  else
    skipped "existing handler pack given but a rill-pack binary is missing"
  fi
else
  skipped "no EXTERNAL_HANDLER_PACK supplied"
fi

echo
echo "summary: $pass passed, $fail failed, $skip skipped"
[[ "$fail" -eq 0 ]]
