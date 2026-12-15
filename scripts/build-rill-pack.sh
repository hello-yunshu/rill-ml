#!/usr/bin/env bash
# Build either the Rust full CLI (`rill-pack`) or the Zig pack-only tool
# (`rill-pack-zig`) used by packaging and cross-platform gates.
#
# The Rust binary (`cargo build -p rill-runtime --bin rill-pack`) is the full
# CLI, release-index implementation and default build. The Zig implementation
# under `tools/rill-pack-zig/` is an explicitly selected pack-only tool for
# qualified platforms and differential testing.
#
# The tool version is single-sourced: `tools/rill-pack-zig/version.txt` must
# equal `[workspace.package].version` in the repository `Cargo.toml`, otherwise
# the build stops (a mismatch would change `minRuntimeVersion` acceptance).
#
# Usage:
#   ./scripts/build-rill-pack.sh                          # Rust full rill-pack
#   ./scripts/build-rill-pack.sh --target <rust-triple>   # cross/musl target
#   ./scripts/build-rill-pack.sh --impl rust              # explicit Rust rill-pack
#   ./scripts/build-rill-pack.sh --impl zig               # Zig rill-pack-zig
#   ./scripts/build-rill-pack.sh --impl zig --out /tmp/rill-pack-zig
#
# Output: the binary plus `<binary>.manifest.json`, recording implementation,
# public name, source SHA/dirty state, version, target and SHA-256.
#
# Environment:
#   RILL_PACK_IMPL   rust (default) | zig | auto (development only; logs actual)
#   ZIG              Zig executable (default: `zig` on PATH)
#   CARGO            Cargo executable (default: `cargo` on PATH)

set -Eeuo pipefail

cd "$(dirname "$0")/.."
ROOT="$PWD"

REQUIRED_ZIG="0.17.1"
TARGET=""
OUT=""
IMPL="${RILL_PACK_IMPL:-rust}"
# ReleaseSafe is the default: the gates need the safety checks (they turn a
# contract violation into a deterministic trap instead of silent corruption),
# and it is what ships. Debug is built separately to exercise the same tests.
ZIG_OPTIMIZE="${RILL_PACK_ZIG_OPTIMIZE:-ReleaseSafe}"

usage() {
  sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET="${2:?--target needs a Rust triple}"; shift 2 ;;
    --out) OUT="${2:?--out needs a path}"; shift 2 ;;
    --impl) IMPL="${2:?--impl needs zig or rust}"; shift 2 ;;
    --zig-optimize) ZIG_OPTIMIZE="${2:?--zig-optimize needs a mode}"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "build-rill-pack: unknown argument '$1'" >&2; exit 2 ;;
  esac
done

case "$IMPL" in
  zig|rust|auto) : ;;
  *) echo "build-rill-pack: --impl must be zig, rust or auto (got '$IMPL')" >&2; exit 2 ;;
esac
IMPL_REQUESTED="$IMPL"

case "$ZIG_OPTIMIZE" in
  Debug|ReleaseSafe|ReleaseFast|ReleaseSmall) : ;;
  *) echo "build-rill-pack: --zig-optimize must be Debug, ReleaseSafe, ReleaseFast or ReleaseSmall (got '$ZIG_OPTIMIZE')" >&2; exit 2 ;;
esac

# ── version consistency ─────────────────────────────────────────────────────
read_cargo_version() {
  python3 - "$ROOT/Cargo.toml" <<'PY'
import re, sys
text = open(sys.argv[1], encoding='utf-8').read()
try:
    import tomllib
except ModuleNotFoundError:  # Python < 3.11 (e.g. the FreeBSD native gate)
    section = re.search(r'^\[workspace\.package\](.*?)(?=^\[)', text, re.S | re.M)
    print(re.search(r'^version\s*=\s*"([^"]+)"', section.group(1), re.M).group(1))
else:
    print(tomllib.loads(text)['workspace']['package']['version'])
PY
}

CARGO_VERSION="$(read_cargo_version)"
ZIG_VERSION_FILE="$ROOT/tools/rill-pack-zig/version.txt"
ZIG_TOOL_VERSION="$(tr -d ' \t\r\n' < "$ZIG_VERSION_FILE")"
if [[ "$CARGO_VERSION" != "$ZIG_TOOL_VERSION" ]]; then
  echo "build-rill-pack: version mismatch — Cargo.toml [workspace.package].version=$CARGO_VERSION but tools/rill-pack-zig/version.txt=$ZIG_TOOL_VERSION" >&2
  exit 1
fi

# ── target mapping ──────────────────────────────────────────────────────────
# Rust triple -> Zig target. Zig spells architectures and libc differently
# (armv7 -> arm, i686 -> x86, riscv64gc -> riscv64) and rejects the Rust
# `-unknown-` infix.
zig_target_for_triple() {
  local triple="$1"
  case "$triple" in
    x86_64-unknown-linux-musl) echo "x86_64-linux-musl" ;;
    aarch64-unknown-linux-musl) echo "aarch64-linux-musl" ;;
    riscv64gc-unknown-linux-musl) echo "riscv64-linux-musl" ;;
    armv7-unknown-linux-musleabihf) echo "arm-linux-musleabihf" ;;
    i686-unknown-linux-musl) echo "x86-linux-musl" ;;
    x86_64-unknown-linux-gnu) echo "x86_64-linux-gnu" ;;
    aarch64-unknown-linux-gnu) echo "aarch64-linux-gnu" ;;
    riscv64gc-unknown-linux-gnu) echo "riscv64-linux-gnu" ;;
    armv7-unknown-linux-gnueabihf) echo "arm-linux-gnueabihf" ;;
    s390x-unknown-linux-gnu) echo "s390x-linux-gnu" ;;
    powerpc64le-unknown-linux-gnu) echo "powerpc64le-linux-gnu" ;;
    loongarch64-unknown-linux-gnu) echo "loongarch64-linux-gnu" ;;
    x86_64-unknown-freebsd) echo "x86_64-freebsd" ;;
    aarch64-unknown-freebsd) echo "aarch64-freebsd" ;;
    *) echo "" ;;
  esac
}

HOST_TRIPLE=""
if command -v rustc >/dev/null 2>&1; then
  HOST_TRIPLE="$(rustc -vV 2>/dev/null | awk '/^host: / {print $2}' || true)"
fi
if [[ -z "$HOST_TRIPLE" ]]; then
  # Zig-only environments (no Rust installed) still need a host identity to
  # decide whether `--target` is a cross build.
  case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) HOST_TRIPLE="x86_64-unknown-linux-gnu" ;;
    Linux-aarch64|Linux-arm64) HOST_TRIPLE="aarch64-unknown-linux-gnu" ;;
    Linux-riscv64) HOST_TRIPLE="riscv64gc-unknown-linux-gnu" ;;
    FreeBSD-amd64) HOST_TRIPLE="x86_64-unknown-freebsd" ;;
    FreeBSD-arm64) HOST_TRIPLE="aarch64-unknown-freebsd" ;;
    Darwin-arm64) HOST_TRIPLE="aarch64-apple-darwin" ;;
    Darwin-x86_64) HOST_TRIPLE="x86_64-apple-darwin" ;;
    *) HOST_TRIPLE="" ;;
  esac
fi
if [[ -z "$TARGET" ]]; then
  TARGET="${HOST_TRIPLE:-}"
fi

RUST_EXE_SUFFIX=""
[[ "$TARGET" == *windows* ]] && RUST_EXE_SUFFIX=".exe"
if [[ -n "$TARGET" && "$TARGET" != "$HOST_TRIPLE" ]]; then
  DEFAULT_RUST_OUT="$ROOT/target/$TARGET/release/rill-pack${RUST_EXE_SUFFIX}"
else
  DEFAULT_RUST_OUT="$ROOT/target/release/rill-pack${RUST_EXE_SUFFIX}"
fi

# ── implementation selection ────────────────────────────────────────────────
ZIG_BIN="${ZIG:-zig}"
HAVE_ZIG=0
ZIG_ACTUAL=""
if command -v "$ZIG_BIN" >/dev/null 2>&1; then
  ZIG_ACTUAL="$("$ZIG_BIN" version 2>/dev/null || true)"
  # The vendored Zig sources are written against the pinned toolchain; a newer
  # Zig may have moved the std APIs they use, so only that series is used and
  # anything else falls back instead of producing a broken gate binary.
  if [[ "$ZIG_ACTUAL" == "$REQUIRED_ZIG" ]]; then
    HAVE_ZIG=1
  fi
fi

if [[ "$IMPL" == "zig" && "$HAVE_ZIG" != "1" ]]; then
  echo "build-rill-pack: Zig ${REQUIRED_ZIG} not found (ZIG=${ZIG_BIN}, found '${ZIG_ACTUAL:-none}')" >&2
  echo "build-rill-pack: install Zig ${REQUIRED_ZIG}, set ZIG=..., build the Rust reference with --impl rust," >&2
  echo "build-rill-pack: or pass --impl auto to fall back when Zig is unusable." >&2
  exit 1
fi

if [[ "$IMPL" == "auto" ]]; then
  if [[ "${RILL_PACK_STRICT_IMPL:-0}" == "1" || "${CI:-}" == "true" ]]; then
    echo "build-rill-pack: auto is forbidden in CI/strict release gates; pass explicit --impl zig or --impl rust" >&2
    exit 2
  fi
  if [[ "$HAVE_ZIG" != "1" ]]; then
    echo "==> Zig ${REQUIRED_ZIG} unavailable (found '${ZIG_ACTUAL:-none}') — development-only fallback to the Rust reference"
    IMPL="rust"
  fi
fi

# ── build ───────────────────────────────────────────────────────────────────
same_existing_file() {
  [[ -e "$1" && -e "$2" && "$1" -ef "$2" ]]
}

build_zig() {
  local zig_target=""
  if [[ -n "$TARGET" && "$TARGET" != "$HOST_TRIPLE" ]]; then
    zig_target="$(zig_target_for_triple "$TARGET")"
    if [[ -z "$zig_target" ]]; then
      echo "build-rill-pack: no Zig target mapping for '$TARGET'" >&2
      return 1
    fi
  fi
  # ReleaseSafe keeps the stable path the other gates look for; a non-default
  # mode gets its own directory so both builds can be verified side by side.
  local suffix=""
  [[ "$ZIG_OPTIMIZE" != "ReleaseSafe" ]] && suffix="-$(echo "$ZIG_OPTIMIZE" | tr 'A-Z' 'a-z')"
  local prefix="$ROOT/target/rill-pack-zig/${TARGET:-host}${suffix}"
  local build_args=(build "-Doptimize=${ZIG_OPTIMIZE}")
  [[ -n "$zig_target" ]] && build_args+=("-Dtarget=$zig_target")
  (
    cd "$ROOT/tools/rill-pack-zig"
    "$ZIG_BIN" "${build_args[@]}" --cache-dir "$ROOT/target/rill-pack-zig/cache" --prefix "$prefix"
  ) || return 1
  # The Zig artefacts live outside cargo's `target/<triple>/release` tree so a
  # later `cargo build` cannot silently replace the binary this manifest
  # describes.
  if [[ -z "$OUT" ]]; then
    OUT="$prefix/bin/rill-pack-zig"
    [[ "$TARGET" == *windows* ]] && OUT="$OUT.exe"
  fi
  local out_name
  out_name="$(basename "$OUT")"
  local name_ok=0
  [[ "$out_name" == "rill-pack-zig" || "$out_name" == "rill-pack-zig.exe" ]] && name_ok=1
  if [[ "$ZIG_OPTIMIZE" == "Debug" && ( "$out_name" == "rill-pack-zig-debug" || "$out_name" == "rill-pack-zig-debug.exe" ) ]]; then
    name_ok=1
  fi
  if [[ "$name_ok" != "1" ]]; then
    echo "build-rill-pack: Zig output must be named rill-pack-zig[.exe] (Debug may use -debug), never the Rust full-CLI name: $OUT" >&2
    return 2
  fi
  local built_bin="$prefix/bin/rill-pack-zig"
  [[ "$TARGET" == *windows* ]] && built_bin="$built_bin.exe"
  mkdir -p "$(dirname "$OUT")"
  if ! same_existing_file "$built_bin" "$OUT"; then
    # Replace instead of overwriting in place: cargo hardlinks its final
    # binaries to `target/<triple>/release/deps/*`, so writing through an
    # existing link would corrupt the cargo artefact.
    rm -f "$OUT"
    cp "$built_bin" "$OUT"
  fi
}

build_rust() {
  local cargo_bin="${CARGO:-cargo}"
  local cargo_args=(build --locked --release -p rill-runtime --bin rill-pack --no-default-features)
  if [[ -n "$TARGET" && "$TARGET" != "$HOST_TRIPLE" ]]; then
    cargo_args+=(--target "$TARGET")
  fi
  "$cargo_bin" "${cargo_args[@]}" || return 1
  [[ -z "$OUT" ]] && OUT="$DEFAULT_RUST_OUT"
  mkdir -p "$(dirname "$OUT")"
  if ! same_existing_file "$DEFAULT_RUST_OUT" "$OUT"; then
    rm -f "$OUT"
    cp "$DEFAULT_RUST_OUT" "$OUT"
  fi
}

echo "==> rill-pack ${CARGO_VERSION} (${IMPL_REQUESTED} implementation, target ${TARGET:-host})"

if [[ "$IMPL" == "zig" ]]; then
  build_zig
else
  if [[ "$IMPL_REQUESTED" == "auto" ]]; then
    echo "==> building with Zig ${ZIG_ACTUAL} first (auto mode)"
    if build_zig; then
      :
    else
      echo "==> Zig build failed for ${TARGET:-host} — falling back to the Rust reference" >&2
      IMPL="rust"
      build_rust
    fi
  else
    build_rust
  fi
fi

chmod +x "$OUT"

# ── checksum manifest ───────────────────────────────────────────────────────
SOURCE_SHA="$(git -C "$ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
SOURCE_DIRTY="false"
if [[ -n "$(git -C "$ROOT" status --porcelain --untracked-files=no 2>/dev/null || true)" ]]; then SOURCE_DIRTY="true"; fi

python3 - "$OUT" "$CARGO_VERSION" "$IMPL" "${TARGET:-host}" "${ZIG_ACTUAL:-}" "$ROOT" "$ZIG_OPTIMIZE" "$SOURCE_SHA" "$SOURCE_DIRTY" <<'PY'
import hashlib, json, os, sys

binary, version, impl, target, zig_version, root, optimize, source_sha, source_dirty = sys.argv[1:10]
digest = hashlib.sha256()
with open(binary, 'rb') as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b''):
        digest.update(chunk)
document = {
    "tool": "rill-pack-zig" if impl == "zig" else "rill-pack",
    "version": version,
    "implementation": impl,
    "target": target,
    "zigVersion": zig_version if impl == "zig" else None,
    "zigOptimize": optimize if impl == "zig" else None,
    "source": "tools/rill-pack-zig" if impl == "zig" else "crates/rill-runtime/src/bin/rill-pack.rs",
    "sourceSha256": source_sha,
    "sourceDirty": source_dirty == "true",
    "publicBinaryName": "rill-pack-zig" if impl == "zig" else "rill-pack",
    "path": os.path.relpath(binary, root),
    "size": os.path.getsize(binary),
    "sha256": digest.hexdigest(),
}
manifest = binary + ".manifest.json"
with open(manifest, 'w', encoding='utf-8') as handle:
    json.dump(document, handle, indent=2, sort_keys=True)
    handle.write('\n')
print(f"    sha256  {document['sha256']}")
print(f"    size    {document['size']} bytes")
print(f"    manifest {os.path.relpath(manifest, root)}")
PY

# ── artefact identity ───────────────────────────────────────────────────────
# RL-01: the merge gate must be able to prove that the binary it is about to
# exercise really is the implementation it asked for. `--impl zig` never falls
# back, and the recorded manifest is re-read from disk and cross-checked against
# the produced file, so a stale or replaced artefact cannot be reported as a
# Zig pass.
python3 - "$OUT" "$IMPL_REQUESTED" "$IMPL" "$CARGO_VERSION" "${TARGET:-host}" "$REQUIRED_ZIG" "$SOURCE_SHA" "$SOURCE_DIRTY" <<'PY'
import hashlib, json, os, sys

binary, requested, impl, version, target, required_zig, source_sha, source_dirty = sys.argv[1:9]

def fail(message):
    print(f"build-rill-pack: {message}", file=sys.stderr)
    raise SystemExit(1)

manifest_path = binary + ".manifest.json"
if not os.path.isfile(manifest_path):
    fail(f"missing identity manifest {manifest_path}")
document = json.load(open(manifest_path, encoding="utf-8"))
if document.get("implementation") != impl:
    fail(f"manifest implementation {document.get('implementation')!r} != {impl!r}")
if requested == "zig" and impl != "zig":
    fail("--impl zig produced a non-Zig artefact")
expected_name = "rill-pack-zig" if impl == "zig" else "rill-pack"
if document.get("tool") != expected_name or document.get("publicBinaryName") != expected_name:
    fail(f"manifest binary identity does not match {expected_name!r}")
basename = os.path.basename(binary)
valid_names = {expected_name, expected_name + ".exe"}
if impl == "zig":
    valid_names.update({f"{expected_name}-debug", f"{expected_name}-debug.exe"})
if basename not in valid_names:
    fail(f"output binary must be named {expected_name}[.exe] (or rill-pack-zig-debug for Debug), got {basename!r}")
if document.get("sourceSha256") != source_sha:
    fail("manifest source commit does not match the current checkout")
if os.environ.get("RILL_PACK_REQUIRE_CLEAN") == "1":
    if source_dirty != "false" or document.get("sourceDirty") is not False:
        fail("release/strict build requires a clean tracked source tree")
expected_sha = os.environ.get("RILL_PACK_EXPECTED_SHA", "")
if expected_sha and source_sha != expected_sha:
    fail(f"source commit {source_sha} does not match required {expected_sha}")
if document.get("version") != version:
    fail(f"manifest version {document.get('version')!r} != {version!r}")
if str(document.get("target")) != str(target):
    fail(f"manifest target {document.get('target')!r} != {target!r}")
if not os.access(binary, os.X_OK):
    fail(f"{binary} is not executable")
digest = hashlib.sha256()
with open(binary, "rb") as handle:
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
if digest.hexdigest() != document.get("sha256"):
    fail(f"artefact sha256 {digest.hexdigest()} != manifest {document.get('sha256')}")
if os.path.getsize(binary) != document.get("size"):
    fail("artefact size does not match the manifest")
if impl == "zig":
    if document.get("zigVersion") != required_zig:
        fail(f"Zig implementation built by {document.get('zigVersion')!r}, expected {required_zig!r}")
    if document.get("source") != "tools/rill-pack-zig":
        fail(f"Zig implementation source {document.get('source')!r} is not tools/rill-pack-zig")
print(f"==> verified {impl} artefact for {target} (sha256 {document['sha256'][:16]}…)")
PY

echo "==> built $OUT"
