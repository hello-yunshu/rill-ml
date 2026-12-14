# `rill-pack` — Zig implementation

`rill-pack` signs and verifies RillML model (`.rillpack`) and handler
(`.rillhandler`) packages. It now has two implementations:

| Implementation | Source | Role |
| --- | --- | --- |
| Zig | `tools/rill-pack-zig/src` | **default**; used by the packaging entry point and the cross-platform gates |
| Rust | `crates/rill-runtime/src/bin/rill-pack.rs` | reference implementation and fallback |

Both are built through `scripts/build-rill-pack.sh`; nothing else in the
repository should invoke `cargo build --bin rill-pack` for the `create` /
`verify` / `create-handler` / `inspect-handler` surface.

## Scope

Implemented in Zig:

- `create` — build a signed model package;
- `verify` (and its `inspect` alias) — verify a model package and print the
  inspection JSON;
- `create-handler` — build a signed handler package;
- `inspect-handler` — verify a handler package and print the inspection JSON;
- `--help` / `--version` (text is not byte-identical to the clap output).

Not implemented in Zig — these stay on the Rust binary:

- `sign-index` / `verify-index` (release-index signing and verification). The
  release pipeline keeps building the Rust tool for those steps.

## Build

```bash
./scripts/build-rill-pack.sh                    # Zig, host target (default)
./scripts/build-rill-pack.sh --impl rust        # Rust reference
./scripts/build-rill-pack.sh --impl auto        # Zig, Rust when Zig is unusable
./scripts/build-rill-pack.sh --target x86_64-unknown-linux-musl --out /tmp/rill-pack
```

Requirements:

- Zig **0.16.0** for the Zig implementation (`ZIG=/path/to/zig` to override the
  `zig` on `PATH`). The sources use the `std.Io` API introduced in 0.16, so a
  different Zig series is rejected and `--impl auto` falls back to Rust.
- Cargo + the workspace for the Rust fallback.

Each build writes `<binary>.manifest.json` next to the artefact with the
implementation, version, target, size and SHA-256 of the produced tool, e.g.
`target/release/rill-pack.manifest.json`.

By default the Zig artefacts are written under
`target/rill-pack-zig/<target>/bin`, outside cargo's `target/<triple>/release`
tree, so a later `cargo build` cannot silently replace the binary a manifest
describes. When `--out` names a path inside cargo's tree (the gates do, to keep
one `$BIN/rill-pack`), the file is replaced rather than written through the
existing cargo hardlink.

## Version contract

The tool version is single-sourced from `[workspace.package].version` in the
repository `Cargo.toml`. `tools/rill-pack-zig/version.txt` must match it — the
build fails otherwise, because the version is what `minRuntimeVersion` in a
manifest is compared against. Bump both in the same commit.

## Parity suite

```bash
./scripts/build-rill-pack.sh && ./scripts/build-rill-pack.sh --impl rust
./scripts/rill-pack-parity.sh
```

`scripts/rill-pack-parity.sh` checks:

1. **number rendering** — 120,000 `f64` bit patterns through the Zig serializer
   and through `serde_json` (via the small oracle in `oracle/`), byte-identical;
2. **canonical JSON** — the key-sorting/escaping/number rules the signature is
   computed over;
3. **package parity** — both tools build a model pack and a handler pack from
   the repository fixtures; every ZIP entry (manifest, payload, checksums and
   the Ed25519 signature) must be byte-identical;
4. **cross-verification** — Rust verifies Zig-built packs and vice versa, and
   both print byte-identical inspection output;
5. **negative paths** — a wrong public key or key id is rejected;
6. **existing signed artefacts** — set `EXTERNAL_MODEL_PACK` /
   `EXTERNAL_MODEL_KEY_ID` / `EXTERNAL_MODEL_PUB` (and the `EXTERNAL_HANDLER_*`
   equivalents) to re-verify already shipped packs with both tools.

## Known differences from the Rust reference

- **ZIP container bytes differ.** The archive is valid and every entry matches
  byte-for-byte, but the DEFLATE encoder (Zig `std.compress.flate` vs
  `miniz_oxide`) picks different matches, so `sha256(file)` of a `.rillpack`
  produced by the two tools differs. No release asset is derived from the Zig
  tool today; a gate that names assets by digest must not mix implementations.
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
