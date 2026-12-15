#!/usr/bin/env bash
# Byte-level parity suite for the two `rill-pack` implementations.
#
# The Rust binary (`cargo build -p rill-runtime --bin rill-pack`) is the full
# CLI and production default; the Zig tool (`tools/rill-pack-zig`) is the
# separately named pack-only implementation. This script proves that both
# directions agree on the repository fixtures, on the
# existing signed artefacts and on the JSON/number/semver contract the signature
# is computed over.
#
# Usage:
#   ./scripts/build-rill-pack.sh                  # Rust full CLI (default)
#   ./scripts/build-rill-pack.sh --impl zig       # Zig pack-only tool
#   ./scripts/rill-pack-parity.sh                 # report SKIPs, fail on mismatches
#   ./scripts/rill-pack-parity.sh --strict        # merge gate: no SKIP, no gaps
#
# `--strict` is the Zig merge gate (RL-01/RL-02). It refuses to pass when a
# binary, the oracle, the historical assets or the public key are missing, when
# any command exits non-zero where it must succeed, when an output file is
# missing/empty/invalid, when a SKIP would have been reported, and when a
# negative test rejects for a different *category* than the reference (a crash
# is never accepted as a rejection). It also records the SHA-256 of every binary
# and artefact it used, so the evidence is bound to the code under test.
#
# Optional environment:
#   RUST_PACK   Rust reference binary (default target/release/rill-pack)
#   ZIG_PACK    Zig binary          (default target/rill-pack-zig/<target>/bin/rill-pack-zig)
#   ZIG_TOOLS   dir with keygen/floatcheck/jsoncanon/semvertest (defaults to the Zig bin dir)
#   ORACLE      Rust byte oracle; built on demand from tools/rill-pack-zig/oracle
#   EXTERNAL_MODEL_PACK / EXTERNAL_MODEL_KEY_ID / EXTERNAL_MODEL_PUB
#               existing signed model pack to cross-verify (e.g. a shipped asset)
#   EXTERNAL_HANDLER_PACK / EXTERNAL_HANDLER_KEY_ID / EXTERNAL_HANDLER_PUB
#               existing signed handler pack to cross-verify
#   RILL_PACK_ASSETS_DIR / RILL_PACK_ASSET_KEY_ID / RILL_PACK_ASSET_PUBLIC_KEY
#               directory of published signed packs (strict mode requires it; the
#               contract suite cross-checks every pack in both directions)

set -uo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

STRICT=0
for argument in "$@"; do
  case "$argument" in
    --strict) STRICT=1 ;;
    -h|--help) sed -n '2,40p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "rill-pack-parity: unknown argument '$argument'" >&2; exit 2 ;;
  esac
done

if [[ -z "${WORK:-}" ]]; then
  WORK="$(mktemp -d)"
else
  mkdir -p "$WORK"
fi

exe_suffix=""
[[ "${OS:-}" == "Windows_NT" ]] && exe_suffix=".exe"
RUST_PACK="${RUST_PACK:-$ROOT/target/release/rill-pack$exe_suffix}"
HOST_TRIPLE="$(rustc -vV 2>/dev/null | awk '/^host: / {print $2}' || true)"
if [[ -z "${ZIG_PACK:-}" ]]; then
  # The Zig build writes to target/rill-pack-zig/<target>/bin (see
  # scripts/build-rill-pack.sh); prefer the host build so a cross-compiled
  # binary is never picked up by accident.
  host_zig="$ROOT/target/rill-pack-zig/$HOST_TRIPLE/bin/rill-pack-zig$exe_suffix"
  if [[ -n "$HOST_TRIPLE" && -x "$host_zig" ]]; then
    ZIG_PACK="$host_zig"
  else
    ZIG_PACK="$(ls -t "$ROOT"/target/rill-pack-zig/*/bin/rill-pack-zig$exe_suffix 2>/dev/null | head -1 || true)"
  fi
fi
ZIG_TOOLS="${ZIG_TOOLS:-}"
if [[ -z "$ZIG_TOOLS" && -n "$ZIG_PACK" ]]; then
  default_zig_tools="$(dirname "$ZIG_PACK")"
  if [[ ! -x "$default_zig_tools/keygen$exe_suffix" ]]; then
    # An --out copy may live outside the Zig prefix; its probe tools remain in
    # the canonical build directory. Prefer the matching optimization mode.
    if [[ "$ZIG_PACK" == *debug* ]]; then
      candidate="$ROOT/target/rill-pack-zig/${HOST_TRIPLE:-unknown}-debug/bin"
    else
      candidate="$ROOT/target/rill-pack-zig/${HOST_TRIPLE:-unknown}/bin"
    fi
    [[ -x "$candidate/keygen$exe_suffix" ]] && default_zig_tools="$candidate"
  fi
  ZIG_TOOLS="$default_zig_tools"
fi
ZIG_TOOLS="${ZIG_TOOLS:-/nonexistent}"

if command -v sha256sum >/dev/null 2>&1; then
  sha256_file() { sha256sum "$1" | awk '{print $1}'; }
else
  sha256_file() { shasum -a 256 "$1" | awk '{print $1}'; }
fi
file_size() {
  if stat -c %s "$1" >/dev/null 2>&1; then stat -c %s "$1"; else stat -f %z "$1"; fi
}

pass=0
fail=0
skip=0

ok() { echo "PASS  $*"; pass=$((pass + 1)); }
bad() { echo "FAIL  $*"; fail=$((fail + 1)); }
skipped() {
  if [[ "$STRICT" == "1" ]]; then
    echo "FAIL  $* (strict mode allows no SKIP)"
    fail=$((fail + 1))
  else
    echo "SKIP  $*"
    skip=$((skip + 1))
  fi
}

check_equal() { # label file_a file_b
  if cmp -s "$2" "$3"; then ok "$1"; else bad "$1 ($2 vs $3)"; fi
}

echo "work directory: $WORK"
[[ "$STRICT" == "1" ]] && echo "mode: strict (merge gate)"

# ── binary identity ────────────────────────────────────────────────────────
# Every check below is only meaningful if the binaries really are the two
# implementations, so record (and in strict mode require) their digests.
for binary in "$RUST_PACK" "$ZIG_PACK"; do
  if [[ -x "$binary" ]]; then
    printf 'binary %-70s %s\n' "$(basename "$binary") ($binary)" "$(sha256_file "$binary")"
    printf '       size %s bytes\n' "$(file_size "$binary")"
  else
    skipped "missing binary: $binary"
  fi
done

# ── oracle (Rust reference for bytes, not behaviour) ────────────────────────
if [[ -z "${ORACLE:-}" ]]; then
  for candidate in "$ROOT/target/rill-pack-parity/release/oracle" "$ROOT/target/rill-pack-parity/oracle"; do
    if [[ -x "$candidate" ]]; then
      ORACLE="$candidate"
      break
    fi
  done
  if [[ -z "${ORACLE:-}" ]] && command -v cargo >/dev/null 2>&1; then
    if cargo build --quiet --release --manifest-path tools/rill-pack-zig/oracle/Cargo.toml \
        --target-dir "$ROOT/target/rill-pack-parity" >/dev/null 2>&1; then
      ORACLE="$ROOT/target/rill-pack-parity/release/oracle"
    fi
  fi
fi
if [[ -n "${ORACLE:-}" && -x "$ORACLE" ]]; then
  printf 'oracle %s\n' "$(sha256_file "$ORACLE")"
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
  rust_status=$?
  "$ZIG_TOOLS/floatcheck" < "$WORK/floats.txt" > "$WORK/floats.zig"
  zig_status=$?
  if [[ "$rust_status" -ne 0 || "$zig_status" -ne 0 ]]; then
    bad "number rendering: oracle exited $rust_status, zig probe exited $zig_status"
  elif [[ ! -s "$WORK/floats.rust" || ! -s "$WORK/floats.zig" ]]; then
    bad "number rendering: empty output cannot be considered equal"
  else
    samples="$(wc -l < "$WORK/floats.zig")"
    if [[ "$samples" -ne 120000 ]]; then
      bad "number rendering: expected 120000 samples, got $samples"
    fi
    check_equal "number rendering byte-identical ($samples values)" "$WORK/floats.rust" "$WORK/floats.zig"
  fi
else
  skipped "number oracle unavailable (set ORACLE=... to a built tools/rill-pack-zig/oracle)"
fi

# ── 2. canonical JSON ───────────────────────────────────────────────────────
echo "== canonical JSON =="
if [[ -n "${ORACLE:-}" && -x "$ORACLE" && -x "$ZIG_TOOLS/jsoncanon" ]]; then
  canon_fail=0
  while IFS= read -r document; do
    rust=$("$ORACLE" canon <<< "$document" 2>/dev/null)
    rust_status=$?
    zig=$("$ZIG_TOOLS/jsoncanon" <<< "$document" 2>/dev/null)
    zig_status=$?
    if [[ "$rust_status" -ne 0 || "$zig_status" -ne 0 ]]; then
      bad "canonical JSON command failed (rust $rust_status, zig $zig_status): $document"
      canon_fail=1
    elif [[ -z "$rust" || -z "$zig" ]]; then
      bad "canonical JSON produced empty output: $document"
      canon_fail=1
    elif [[ "$rust" != "$zig" ]]; then
      bad "canonical JSON mismatch: $document"
      canon_fail=1
    fi
  done <<'JSON'
{"b":2,"a":1}
{"dup":1,"dup":2}
{"big":18446744073709551615,"over":18446744073709551616,"neg":-9223372036854775808}
{"s":"quote\" back\\ slash/ bell\b tab\t nl\n ff\f cr\r del\u007f nul\u0000"}
{"u":"\u00e9\u4e2d\u6587\ud83d\ude00"}
{"empty":{},"earr":[],"deep":[[[[[1]]]]],"t":1.0}
{"e":1E+3,"f":1.5e-5,"g":-1.25E2,"zero":0,"nzero":-0}
{"huge":10000000000000000000000000000000000000000,"tiny":1e-400}
{"esc":"\u0001\u001f\u007f"}
JSON
  if [[ "$canon_fail" == "0" ]]; then ok "canonical JSON byte-identical on the fixture set"; fi
else
  skipped "canonical JSON oracle unavailable (set ORACLE=...)"
fi

# ── 2b. semver comparison (RL-07) ───────────────────────────────────────────
echo "== semver comparison =="
if [[ -n "${ORACLE:-}" && -x "$ORACLE" && -x "$ZIG_TOOLS/semvertest" ]]; then
  python3 - "$WORK/semver.txt" <<'PY'
import sys

ladders = [
    ["0", "1", "2", "9", "10", "11", "99", "100", "101"],
    ["1", "01", "001"],                      # build metadata may keep zeros
    ["18446744073709551615", "18446744073709551616", "18446744073709551617"],
    ["9999999999999999999", "10000000000000000000", "99999999999999999999",
     "100000000000000000000", "999999999999999999999999999999999999999"],
    ["alpha", "alpha.1", "alpha.beta", "beta", "beta.2", "beta.11", "rc.1"],
]
versions = set()
for ladder in ladders:
    for item in ladder:
        versions.add(f"1.5.6-{item}")
        versions.add(f"1.5.7-{item}")
versions.update([
    "0.0.0", "0.0.1", "0.1.0", "1.0.0", "1.5.5", "1.5.6", "1.5.7", "2.0.0",
    "1.5.6+build", "1.5.6+build.1", "1.5.6+build.2", "1.5.6+0", "1.5.6+00",
    "1.5.6-alpha+build.9", "1.5.6-alpha.1", "1.5.6-alpha.beta",
    # invalid inputs: both sides must report `invalid`
    "1", "1.5", "1.5.6.7", "01.5.6", "1.5.6-", "1.5.6+", "1.5.6-01",
    "1.5.6-a..b", "v1.5.6", "", "1.5.6-+", "1.5.6-é",
])
ordered = sorted(versions)
pairs = []
for left in ordered:
    for right in ordered:
        pairs.append(f"{left}\t{right}")
with open(sys.argv[1], "w", encoding="utf-8") as handle:
    handle.write("\n".join(pairs) + "\n")
print(f"      {len(pairs)} semver comparisons from {len(ordered)} versions")
PY
  "$ORACLE" semver < "$WORK/semver.txt" > "$WORK/semver.rust"
  rust_status=$?
  "$ZIG_TOOLS/semvertest" < "$WORK/semver.txt" > "$WORK/semver.zig"
  zig_status=$?
  if [[ "$rust_status" -ne 0 || "$zig_status" -ne 0 ]]; then
    bad "semver differential: oracle exited $rust_status, zig probe exited $zig_status"
  elif [[ ! -s "$WORK/semver.rust" || ! -s "$WORK/semver.zig" ]]; then
    bad "semver differential: empty output cannot be considered equal"
  else
    comparisons="$(wc -l < "$WORK/semver.zig")"
    expected="$(grep -c . "$WORK/semver.txt" || true)"
    rust_comparisons="$(wc -l < "$WORK/semver.rust")"
    if [[ "$comparisons" -ne "$rust_comparisons" ]]; then
      bad "semver differential: $comparisons Zig results for $rust_comparisons reference results"
    fi
    if [[ "$comparisons" -lt 4000 ]]; then
      bad "semver differential: only $comparisons comparisons were exercised (expected $expected)"
    fi
    # A corpus made only of `invalid` results would prove nothing.
    if ! grep -qE '^(lt|gt|eq)$' "$WORK/semver.zig"; then
      bad "semver differential: no valid comparison was exercised"
    fi
    check_equal "semver comparisons byte-identical ($comparisons pairs)" "$WORK/semver.rust" "$WORK/semver.zig"
  fi
else
  skipped "semver oracle unavailable (set ORACLE=...)"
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

# `expect_ok <label> <log> <command...>`: the command must succeed *and* produce
# a non-empty output file; a silent no-op is a failure, not a pass.
expect_ok() {
  local label="$1" output="$2"
  shift 2
  local status=0
  "$@" > /dev/null 2> "$WORK/expect.err" || status=$?
  if [[ "$status" -ne 0 ]]; then
    bad "$label (exit $status: $(head -c 160 "$WORK/expect.err" | tr '\n' ' '))"
    return 1
  fi
  if [[ -n "$output" && ( ! -s "$output" ) ]]; then
    bad "$label (missing or empty output $output)"
    return 1
  fi
  ok "$label"
  return 0
}

if [[ "$KEYS_OK" == "1" ]]; then
  SEED=0707070707070707070707070707070707070707070707070707070707070707
  PUB="$("$ZIG_TOOLS/keygen" "$SEED")"
  KEY_ID="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["publisherKeyId"])' "$MODEL_MANIFEST")"
  HANDLER_KEY_ID="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["publisherKeyId"])' "$HANDLER_MANIFEST")"
  export RILL_SIGNING_KEY_HEX="$SEED"

  expect_ok "Rust creates the model pack" "$WORK/model.rust.rillpack" \
    "$RUST_PACK" create --manifest "$MODEL_MANIFEST" --model "$MODEL_JSON" --output "$WORK/model.rust.rillpack"
  expect_ok "Zig creates the model pack" "$WORK/model.zig.rillpack" \
    "$ZIG_PACK" create --manifest "$MODEL_MANIFEST" --model "$MODEL_JSON" --output "$WORK/model.zig.rillpack"
  expect_ok "Rust creates the handler pack" "$WORK/handler.rust.rillhandler" \
    "$RUST_PACK" create-handler --manifest "$HANDLER_MANIFEST" --module "$HANDLER_WASM" --output "$WORK/handler.rust.rillhandler"
  expect_ok "Zig creates the handler pack" "$WORK/handler.zig.rillhandler" \
    "$ZIG_PACK" create-handler --manifest "$HANDLER_MANIFEST" --module "$HANDLER_WASM" --output "$WORK/handler.zig.rillhandler"

  for artefact in "$WORK"/model.rust.rillpack "$WORK"/model.zig.rillpack \
                  "$WORK"/handler.rust.rillhandler "$WORK"/handler.zig.rillhandler; do
    [[ -s "$artefact" ]] && printf 'artefact %-40s %s\n' "$(basename "$artefact")" "$(sha256_file "$artefact")"
  done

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

  # Cross-verification, both directions, with output validation.
  expect_ok "Rust verifies the Zig-built model pack" "" \
    "$RUST_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB"
  expect_ok "Rust verifies the Zig-built handler pack" "" \
    "$RUST_PACK" inspect-handler --handler "$WORK/handler.zig.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB"
  expect_ok "Zig verifies the Rust-built model pack" "" \
    "$ZIG_PACK" verify --pack "$WORK/model.rust.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB"
  expect_ok "Zig verifies the Rust-built handler pack" "" \
    "$ZIG_PACK" inspect-handler --handler "$WORK/handler.rust.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB"

  # Inspection output is the user-visible surface: it must be byte-identical.
  "$RUST_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.model.rust.json"
  "$ZIG_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.model.zig.json"
  [[ -s "$WORK/inspect.model.rust.json" && -s "$WORK/inspect.model.zig.json" ]] \
    || bad "model inspection produced an empty document"
  check_equal "model inspection output (stdout)" "$WORK/inspect.model.rust.json" "$WORK/inspect.model.zig.json"
  "$RUST_PACK" inspect-handler --handler "$WORK/handler.zig.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.handler.rust.json"
  "$ZIG_PACK" inspect-handler --handler "$WORK/handler.zig.rillhandler" --key-id "$HANDLER_KEY_ID" --public-key-hex "$PUB" > "$WORK/inspect.handler.zig.json"
  [[ -s "$WORK/inspect.handler.rust.json" && -s "$WORK/inspect.handler.zig.json" ]] \
    || bad "handler inspection produced an empty document"
  check_equal "handler inspection output (stdout)" "$WORK/inspect.handler.rust.json" "$WORK/inspect.handler.zig.json"

  # Negative paths: a wrong key or key id must be rejected by both, in the same
  # category, and never by a crash.
  expect_failure() { # label expected_exit command...
    local label="$1" expected="$2"
    shift 2
    local status=0
    "$@" > /dev/null 2> "$WORK/negative.err" || status=$?
    if [[ "$status" -eq 0 ]]; then
      bad "$label (accepted)"
    elif [[ "$status" -ne "$expected" ]]; then
      bad "$label (exit $status, expected $expected — a crash is not a rejection)"
    elif [[ ! -s "$WORK/negative.err" ]]; then
      bad "$label (rejected without a diagnostic)"
    else
      ok "$label"
    fi
  }

  expect_failure "Zig rejects a wrong public key" 1 \
    "$ZIG_PACK" verify --pack "$WORK/model.rust.rillpack" --key-id "$KEY_ID" --public-key-hex "$SEED"
  expect_failure "Zig rejects a wrong key id" 1 \
    "$ZIG_PACK" verify --pack "$WORK/model.rust.rillpack" --key-id wrong-key --public-key-hex "$PUB"
  expect_failure "Rust rejects a wrong public key" 1 \
    "$RUST_PACK" verify --pack "$WORK/model.zig.rillpack" --key-id "$KEY_ID" --public-key-hex "$SEED"
  expect_failure "Zig rejects an unknown subcommand" 2 "$ZIG_PACK" definitely-not-a-command
  expect_failure "Zig rejects an unknown flag" 2 \
    "$ZIG_PACK" create --manifest "$MODEL_MANIFEST" --model "$MODEL_JSON" --output "$WORK/never.rillpack" --bogus 1
  if [[ -e "$WORK/never.rillpack" ]]; then
    bad "a failed create left an output file behind"
  else
    ok "a failed create leaves no partial output"
  fi
else
  skipped "rill-pack parity needs both binaries (build them with scripts/build-rill-pack.sh)"
fi

# ── 4. existing signed artefacts ────────────────────────────────────────────
echo "== existing signed artefacts =="
# The published assets directory names one model pack and one handler pack to
# cross-verify when the explicit EXTERNAL_* variables are not set, so the strict
# gate has no gap to skip.
if [[ -z "${EXTERNAL_MODEL_PACK:-}" && -n "${RILL_PACK_ASSETS_DIR:-}" ]]; then
  candidate="$(ls -1t "$RILL_PACK_ASSETS_DIR"/*.rillpack 2>/dev/null | head -1 || true)"
  if [[ -n "$candidate" ]]; then
    EXTERNAL_MODEL_PACK="$candidate"
    EXTERNAL_MODEL_KEY_ID="${RILL_PACK_ASSET_KEY_ID:-}"
    EXTERNAL_MODEL_PUB="${RILL_PACK_ASSET_PUBLIC_KEY:-}"
  fi
fi
if [[ -z "${EXTERNAL_HANDLER_PACK:-}" && -n "${RILL_PACK_ASSETS_DIR:-}" ]]; then
  candidate="$(ls -1t "$RILL_PACK_ASSETS_DIR"/*.rillhandler 2>/dev/null | head -1 || true)"
  if [[ -n "$candidate" ]]; then
    EXTERNAL_HANDLER_PACK="$candidate"
    EXTERNAL_HANDLER_KEY_ID="${RILL_PACK_ASSET_KEY_ID:-}"
    EXTERNAL_HANDLER_PUB="${RILL_PACK_ASSET_PUBLIC_KEY:-}"
  fi
fi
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

# ── 5. contract suite: CLI, JSON, ZIP, SemVer, signature, historical assets ──
echo "== contract suite (CLI / JSON / ZIP / SemVer / signature / assets) =="
ASSETS="${RILL_PACK_ASSETS_DIR:-}"
ASSET_KEY_ID="${RILL_PACK_ASSET_KEY_ID:-}"
ASSET_PUBLIC_KEY="${RILL_PACK_ASSET_PUBLIC_KEY:-}"
if [[ "$STRICT" == "1" ]]; then
  if [[ -z "$ASSETS" || -z "$ASSET_KEY_ID" || -z "$ASSET_PUBLIC_KEY" ]]; then
    bad "strict mode needs RILL_PACK_ASSETS_DIR, RILL_PACK_ASSET_KEY_ID and RILL_PACK_ASSET_PUBLIC_KEY"
  elif [[ ! -d "$ASSETS" ]]; then
    bad "RILL_PACK_ASSETS_DIR does not exist: $ASSETS"
  elif [[ -x "$RUST_PACK" && -x "$ZIG_PACK" ]]; then
    if python3 scripts/rill-pack-contract-tests.py \
        --rust "$RUST_PACK" --zig "$ZIG_PACK" --zig-tools "$ZIG_TOOLS" \
        --assets "$ASSETS" --key-id "$ASSET_KEY_ID" --public-key-hex "$ASSET_PUBLIC_KEY" \
        --json "$WORK/contract.json" 2>&1 | tee "$WORK/contract.log" | tail -40; then
      ok "contract suite (see $WORK/contract.log)"
    else
      bad "contract suite failed (see $WORK/contract.log)"
    fi
  else
    skipped "contract suite needs both binaries"
  fi
else
  skipped "contract suite runs in --strict mode only"
fi

echo
echo "summary: $pass passed, $fail failed, $skip skipped"
[[ "$fail" -eq 0 ]] && [[ "$skip" -eq 0 || "$STRICT" == "0" ]]
