# `rill-pack-zig` — Zig pack-only implementation

`rill-pack-zig` signs and verifies RillML model (`.rillpack`) and handler
(`.rillhandler`) packages. The two public binaries have distinct names:

| Binary | Source | Role |
| --- | --- | --- |
| `rill-pack-zig` | `tools/rill-pack-zig/src` | Zig pack-only tool; default output of the Zig build and cross-platform differential gates |
| `rill-pack` | `crates/rill-runtime/src/bin/rill-pack.rs` | Rust full CLI, Cargo-install compatibility, reference implementation and the only implementation of the release-index commands |

Both are built through `scripts/build-rill-pack.sh`; nothing else in the
repository should invoke `cargo build --bin rill-pack` for the `create` /
`verify` / `create-handler` / `inspect-handler` surface. A Zig output path
named `rill-pack` is rejected so it cannot replace the Rust full CLI.

## Scope

Implemented in Zig:

- `create` — build a signed model package;
- `verify` (and its `inspect` alias) — verify a model package and print the
  inspection JSON;
- `create-handler` — build a signed handler package;
- `inspect-handler` — verify a handler package and print the inspection JSON;
- `--help` / `--version`.

Not implemented in Zig — these stay on the Rust binary and are rejected
explicitly (exit 2 with a pointer to the Rust build) instead of being reported
as unknown subcommands:

- `sign-index` / `verify-index` (release-index signing and verification). The
  release pipeline keeps building the Rust tool for those steps, their keys and
  their assets.

## Toolchain

The Zig implementation is pinned to **Zig 0.17.1**, the current official stable
release. `scripts/install-zig.sh` downloads exactly that release from
`ziglang.org`, verifies the published SHA-256 for the platform and prints the
executable path; that is what CI uses.

```bash
eval "$(scripts/install-zig.sh --export)"    # sets ZIG=/…/zig
./scripts/build-rill-pack.sh                 # ReleaseSafe rill-pack-zig, host target
```

`ZIG=/path/to/zig` selects a specific compiler. `--impl zig` (the default)
**never** falls back: with any other Zig version — including an older series —
the build fails, because the sources are written against the pinned `std.Io`
API. `--impl auto` is the only mode that may fall back, and it prints and
records which implementation it actually built.

`ReleaseSafe` is the default optimisation mode: the safety checks turn a
contract violation into a deterministic failure instead of silent
memory corruption. Debug info is stripped for non-Debug builds (RL-10), so the
shipped tool is ~607 KiB on `x86_64-linux-gnu` versus ~2.1 MiB for the Rust
release build. `--zig-optimize Debug` builds an unstripped Debug binary into
`target/rill-pack-zig/<target>-debug/`, which the gate uses to run the same
suite against a second optimisation mode.

Each build writes `<binary>.manifest.json` next to the artefact with the
implementation, public binary name, source commit/dirty state, version, target,
Zig version, optimisation mode, size and SHA-256 of the produced tool, e.g.
`target/rill-pack-zig/aarch64-apple-darwin/bin/rill-pack-zig.manifest.json`.
The build script re-reads that manifest, recomputes the digest and fails when
the artefact, the manifest and the requested implementation disagree — so a
stale binary cannot be reported as a Zig pass. `sourceDirty=true` evidence is
never accepted as a final release identity.

By default the Zig artefacts are written under
`target/rill-pack-zig/<target>/bin`, outside cargo's `target/<triple>/release`
tree, so a later `cargo build` cannot silently replace the binary a manifest
describes. When `--out` selects a separate path (for example a CI evidence
directory), the file is replaced rather than written through an existing cargo
hardlink. It must be named `rill-pack-zig`; the Rust `rill-pack` output is
never overwritten by Zig.

The Rust cross-compile chain keeps its own Zig pin (`cargo-zigbuild`'s C
cross-linker, installed by `setup-zig`). The two pins are independent on
purpose: upgrading the Rust linker must never change the compiler that builds
`rill-pack`, and vice versa.

## Version contract

The tool version is single-sourced from `[workspace.package].version` in the
repository `Cargo.toml`. `tools/rill-pack-zig/version.txt` must match it — the
build fails otherwise, because the version is what `minRuntimeVersion` in a
manifest is compared against. Bump both in the same commit.

## CLI contract

Verified against the clap-based reference by
`scripts/rill-pack-parity.sh --strict` (RL-06):

- `--help` / `-h` succeed on the top level and after a subcommand and print to
  stdout; `--version` / `-V` succeed on the top level only. The wording is not
  byte-identical to clap, the behaviour (exit code, stream) is.
- Every flag is on a per-subcommand allowlist. `--flag value` and
  `--flag=value` are both accepted; an unknown flag, a repeated flag, a
  positional argument or a flag whose value is missing is a usage error.
- Exit codes: `0` success, `2` usage error, `1` runtime failure. Errors go to
  stderr, results to stdout.
- Output files are written atomically (temporary file in the destination
  directory, `fsync`, then rename), so a failed or interrupted run never leaves
  a truncated pack or a pack whose signature was not written yet.
- The signing seed is read only from `RILL_SIGNING_KEY_HEX` and never printed.

## Contract suite

```bash
./scripts/build-rill-pack.sh --impl zig && ./scripts/build-rill-pack.sh --impl rust
./scripts/rill-pack-parity.sh                 # report SKIPs, fail on mismatches
./scripts/rill-pack-parity.sh --strict        # merge gate: no SKIP, no gaps
```

`--strict` is the Zig merge gate. It fails on a missing binary, a command that
does not exit 0 where it must, a missing/empty/invalid artefact, any SKIP, a
negative case that rejects with a different category than the reference, or a
rejection by crash. It records the SHA-256 of every binary, pack and oracle it
used.

The gate covers:

1. **number rendering** — 120,000 `f64` bit patterns through the Zig serializer
   and `serde_json`, byte-identical;
2. **canonical JSON** — the key-sorting/escaping/number rules the signature is
   computed over, including invalid UTF-8, lone surrogates, control characters,
   duplicate keys and out-of-range numbers;
3. **SemVer** — ~5,900 comparisons against the `semver` crate, including
   pre-release identifiers wider than `u64` and build metadata;
4. **package parity** — both tools build a model pack and a handler pack from
   the repository fixtures; every ZIP entry (manifest, payload, checksums and
   the Ed25519 signature) must be byte-identical;
5. **cross-verification** — Rust verifies Zig-built packs and vice versa, with
   byte-identical inspection output;
6. **contract matrix** (`scripts/rill-pack-contract-tests.py`) — the CLI matrix,
   JSON/manifest edge cases, ZIP anomalies (structure, limits, duplicates, CRC,
   local headers), signature/checksum tampering and every published signed asset
   in `RILL_PACK_ASSETS_DIR`, each run through both binaries;
7. **negative paths** — wrong key, wrong key id, unknown/duplicate/missing
   flags and an unknown subcommand.

Unit tests run with `cd tools/rill-pack-zig && "$ZIG" build test`; they exercise
the same modules the binaries are built from.

## Merge gate (CI)

`.github/workflows/cross-platform.yml` runs the `rill-pack-zig-gate` job on every
push/PR that touches `tools/rill-pack-zig/**`, `scripts/**`, `platform-support.toml`
or the workflow itself. It installs the pinned Zig release, builds ReleaseSafe
and Debug, runs the unit tests and `--strict` parity for **both** modes against
the released signed packs (downloaded from the public releases and checked
against pinned digests), and uploads the evidence. A failing step fails the
workflow: there is no path in which a Rust fallback can be counted as a Zig
pass.

## Contract details

**JSON.**

- Documents are written in the reference's pretty form (`2`-space indent, keys
  sorted, `", "` / `": "` separators, no trailing newline) and the canonical
  form used for hashing is compact with sorted keys.
- Numbers follow `serde_json`: `u64`/`i64` when they fit, otherwise the shortest
  round-trip `f64` rendering (`1e+16`, `1e-7`, `-0.0`, `0.0`); `1e400` is a
  number-out-of-range error.
- A duplicate key inside a *map* collapses to the last value (as
  `serde_json::Value`/`BTreeMap` do), but a duplicate *struct* field in a
  manifest or `checksums.json` is rejected, exactly like a derived `serde`
  struct — see `parseTyped` in `src/json.zig`.
- Strings must be valid UTF-8. Raw invalid sequences (truncated characters,
  overlong encodings, lone continuation bytes) and unpaired `\u` surrogates are
  rejected before any type validation, matching `serde_json`'s `String`.

**SemVer.** Comparison matches `semver` 1.0.28's *total* order, not bare
precedence: numeric pre-release identifiers are compared as arbitrary-precision
integers (digit count, then lexically), a longer identifier list wins, a release
outranks its pre-releases, and build metadata breaks ties (`1.5.6 <
1.5.6+build.7`). Nothing is converted to a fixed-width integer, so 20+ digit
identifiers order correctly.

**ZIP.**

- Only what the pack format uses is supported: STORED and DEFLATE, single disk,
  no ZIP64, no encryption. Anything else is a rejection, not a silent skip.
- The end record is accepted only when its comment length matches the remaining
  bytes, the declared central-directory range lies inside the file and is
  consumed exactly, and every offset/length addition is bounds-checked.
- The entry-count budget is applied from the end record *before* the directory
  is walked, so a hostile archive is rejected without being fully parsed.
- Each local header must repeat the central directory's name and method, and —
  when the entry has no data descriptor — its sizes and CRC.
- Decompression is bounded by the declared size, the CRC-32 is verified and the
  size is checked before the entry is accepted.

## Known differences from the Rust reference

- **ZIP container bytes differ.** The archive is valid and every entry matches
  byte-for-byte, but the DEFLATE encoder (Zig `std.compress.flate` vs
  `miniz_oxide`) picks different matches, so `sha256(file)` of a `.rillpack`
  produced by the two tools differs. No release asset is derived from the Zig
  tool today; a gate that names assets by digest must not mix implementations.
- **Stricter archive validation** (deliberate, security-relevant):
  - a duplicate entry name is rejected. The `zip` crate de-duplicates names while
    loading, which makes `read_archive`'s own duplicate branch unreachable, so
    the reference accepts a pack that carries two payloads under one name;
  - trailing data after the end record is rejected;
  - an inconsistent local header (name, method, sizes or CRC) is rejected;
  - an end record whose declared central-directory size does not describe the
    real range is rejected.
  Every published asset passes both readers; the differences are asserted
  case-by-case (as documented `XFAIL`s) in the contract suite.
- **No Zip64.** The reader rejects Zip64 archives; packages are far below the
  4 GiB / 65,535-entry thresholds.
- **`--help` / `--version` text** is not the clap output (exit codes and
  streams match).
- **Ed25519 strictness.** The Zig standard library rejects non-canonical
  signature/top-level point encodings that `ed25519-dalek::verify` (non-strict)
  accepts. Both tools produce and accept canonical signatures; only
  adversarial inputs can differ.
- **`sign-index` / `verify-index`** are Rust-only, as listed above.

The canonical JSON, float formatting, ZIP read semantics and Ed25519 signing
behaviour are intentionally byte-exact; see the module headers in `src/`.

## Size and performance

`x86_64-unknown-linux-gnu`, Zig 0.17.1 ReleaseSafe (stripped) vs `rustc 1.96.0
--release`:

| Artefact | Size |
| --- | --- |
| `rill-pack-zig` (Zig, ReleaseSafe, x86_64-linux-gnu) | 606,824 B |
| `rill-pack` (Rust, release, x86_64-linux-gnu) | 2,111,128 B |
| `rill-pack-zig` (Zig, Debug, gate only) | 18,547,021 B |

Cross targets built from the same sources (ReleaseSafe, stripped):

| Target | Size |
| --- | --- |
| `x86_64-unknown-linux-musl` | 613,864 B |
| `aarch64-unknown-linux-musl` | 499,560 B |
| `riscv64gc-unknown-linux-gnu` | 580,616 B |
| `loongarch64-unknown-linux-gnu` | 669,224 B |
| `s390x-unknown-linux-gnu` | 807,472 B |
| `powerpc64le-unknown-linux-gnu` | 594,256 B |
| `x86_64-unknown-freebsd` | 565,744 B |

Every target is smaller than the 2.1 MiB Rust release build, so the Zig
implementation does not regress size on any platform the gates cover. Before
stripping, ReleaseSafe emitted full DWARF and the host binary was 5.07 MiB;
`build.zig` now strips non-Debug builds.

Wall-clock time on the host, 20 iterations each (median of the run):

| Operation | Zig ReleaseSafe | Rust release |
| --- | --- | --- |
| `create` (example-default) | 3.04 ms | 5.65 ms |
| `verify` (published 1.5.6 asset) | 1.24 ms | 5.07 ms |

The Debug build is ~4-5x slower (16.5 ms / 13.8 ms) and exists only so the gate
covers a second optimisation mode.
