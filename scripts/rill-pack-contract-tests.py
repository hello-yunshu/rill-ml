#!/usr/bin/env python3
"""Byte- and behaviour-contract tests for the two `rill-pack` implementations.

The Rust binary (`crates/rill-runtime/src/bin/rill-pack.rs`, the reference
implementation) and the Zig binary (`tools/rill-pack-zig`) must agree on:

  * the CLI contract: exit code, stream and *failure category* for a matrix of
    valid, invalid and hostile invocations (RL-06);
  * the JSON contract: canonical/pretty bytes for accepted documents, and the
    accept/reject decision for duplicate keys, invalid UTF-8, control
    characters, deep nesting, oversized numbers and non-canonical floats
    (RL-03, RL-04);
  * the ZIP contract: which archives are accepted and why the rejected ones are
    rejected (structure, limits, duplicates, CRC, local headers) (RL-05);
  * SemVer comparison, including pre-release identifiers longer than any fixed
    integer width (RL-07);
  * Ed25519 verification: wrong key, tampered entries and malformed signature
    blocks must be rejected with the documented category (RL-09).

Any acceptance/rejection difference that is intentional is listed in
`DOCUMENTED_DIFFERENCES` with the security rationale; everything else is a
failure. The suite never skips: a missing binary, fixture or pack is an error.

Usage:
    scripts/rill-pack-contract-tests.py --rust PATH --zig PATH \
        [--assets DIR] [--key-id ID --public-key-hex HEX] [--json OUT]

Exit code 0 means every case passed (documented differences are reported but
not failures). Exit code 1 means at least one case failed or the environment was
incomplete.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile

# ---------------------------------------------------------------------------
# Failure categories
# ---------------------------------------------------------------------------

# Ordered (substring, category) table. The first match wins, so more specific
# messages must come before their generic parents.
CATEGORY_TABLE = (
    ("cannot be used multiple times", "usage"),
    ("unexpected argument", "usage"),
    ("required arguments were not provided", "usage"),
    ("a value is required for", "usage"),
    ("unrecognized subcommand", "usage"),
    ("is provided by the Rust reference build", "usage"),
    ("RILL_SIGNING_KEY_HEX", "signing-key"),
    ("public key must contain", "public-key"),
    ("unsafe package path", "unsafe-path"),
    ("forbidden package file", "forbidden"),
    ("duplicate package file", "duplicate"),
    ("exceeded file count limit", "limit"),
    ("exceeded file size limit", "limit"),
    ("exceeded compression ratio limit", "limit"),
    ("exceeded total size limit", "limit"),
    ("exceeded compressed total size limit", "limit"),
    ("exceeded a limit", "limit"),
    ("missing package file", "missing"),
    ("checksum coverage", "coverage"),
    ("checksum mismatch", "digest"),
    ("unknown publisher key", "unknown-key"),
    ("signature verification failed", "signature"),
    ("is older than model requirement", "runtime-too-old"),
    ("runtime is older than", "runtime-too-old"),
    ("handler module SHA-256 mismatch", "module-digest"),
    # Both implementations reject a corrupt container; the reference surfaces
    # some of these through `zip` and some through `io::Error`, so they share the
    # "archive" category.
    ("zip error", "archive"),
    ("Invalid checksum", "archive"),
    ("compression method not supported", "archive"),
    ("invalid Zip archive", "archive"),
    ("I/O error", "io"),
    ("JSON error", "json"),
    ("invalid model manifest", "manifest"),
    ("invalid handler manifest", "manifest"),
    ("invalid manifest", "manifest"),
)

# Differences accepted on purpose. Key = case name, value = rationale. Each one
# must also be visible in the report.
DOCUMENTED_DIFFERENCES = {
    # The Zig reader additionally rejects archives whose EOCD comment length does
    # not match the remaining bytes. The Rust `zip` crate scans for the last
    # signature instead. Rejecting is the stricter behaviour, so a pack that the
    # reference also rejects is unaffected; a pack with trailing application data
    # is refused by Zig. No released asset has trailing data (checked by the
    # historical-asset cases).
    "zip:trailing-data-after-eocd": "Zig refuses trailing data; reference tolerates it",
    # Zig validates the local file header against the central directory (name,
    # method, sizes/CRC without a data descriptor). The Rust `zip` crate trusts
    # the central directory. This is a deliberate hardening: a mismatch means one
    # header lies about the payload.
    "zip:local-header-name-mismatch": "Zig refuses inconsistent local header; reference trusts the central directory",
    "zip:local-header-method-mismatch": "Zig refuses inconsistent local header; reference trusts the central directory",
    "zip:local-header-size-mismatch": "Zig refuses inconsistent local header; reference trusts the central directory",
    # The `zip` crate de-duplicates entry names while loading the archive, so
    # `read_archive`'s Duplicate branch is unreachable and the reference accepts
    # a pack that carries two different payloads under one name (the signature
    # then covers whichever copy the map kept). Zig rejects the archive: a pack
    # must not be able to smuggle a second `model.json`/`handler.wasm`.
    "zip:duplicate-entry": "Zig rejects duplicate entry names; the reference de-duplicates them",
    # The reference ignores the EOCD's central-directory size (it trusts the
    # entry count and offset); Zig requires the declared range to be consumed
    # exactly. Rejecting an inconsistent record is the stricter rule.
    "zip:central-directory-size-out-of-range": "Zig validates the declared central-directory range; the reference ignores its size",
    "zip:eocd-signature-in-trailing-data": "Zig rejects a second end record appended after the archive; the reference reads it as an empty archive and reports a missing file",
}


class CaseResult:
    def __init__(self, name: str, ok: bool, detail: str = ""):
        self.name = name
        self.ok = ok
        self.detail = detail
        self.documented = False


def category(stderr: str, exit_code: int) -> str:
    if exit_code == 0:
        return "accept"
    text = stderr.replace("\n", " ")
    for needle, name in CATEGORY_TABLE:
        if needle in text:
            return name
    if "error:" in text and exit_code == 2:
        return "usage"
    return f"other(exit={exit_code})"


class Runner:
    def __init__(self, rust: str, zig: str, work: str):
        self.rust = rust
        self.zig = zig
        self.work = work
        self.results: list[CaseResult] = []

    # -- process helpers ---------------------------------------------------
    def _run(self, binary: str, args: list[str], env: dict | None, stdin: bytes | None = None):
        environment = {k: v for k, v in os.environ.items() if k != "RILL_SIGNING_KEY_HEX"}
        if env:
            environment.update(env)
        return subprocess.run(
            [binary, *args],
            input=stdin,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=environment,
            check=False,
        )

    def outcome(self, binary: str, args: list[str], env: dict | None = None):
        completed = self._run(binary, args, env)
        return (
            completed.returncode,
            category(completed.stderr.decode("utf-8", "replace"), completed.returncode),
            completed.stdout,
            completed.stderr.decode("utf-8", "replace"),
        )

    # -- assertions --------------------------------------------------------
    def record(self, name: str, ok: bool, detail: str = "") -> None:
        result = CaseResult(name, ok, detail)
        if not ok and name in DOCUMENTED_DIFFERENCES:
            result.documented = True
        self.results.append(result)

    def compare(self, name: str, args: list[str], env: dict | None = None) -> None:
        """Require the same exit code, category and stdout bytes."""
        rust_code, rust_cat, rust_out, rust_err = self.outcome(self.rust, args, env)
        zig_code, zig_cat, zig_out, zig_err = self.outcome(self.zig, args, env)
        detail = (
            f"rust exit={rust_code} {rust_cat!r} out={len(rust_out)}B err={len(rust_err)}B; "
            f"zig exit={zig_code} {zig_cat!r} out={len(zig_out)}B err={len(zig_err)}B"
        )
        if rust_code == 0 and zig_code == 0:
            # Both accepted: the user-visible output must be byte-identical.
            ok = rust_out == zig_out
            if not ok:
                detail += f"; stdout differs: {rust_out[:120]!r} vs {zig_out[:120]!r}"
            self.record(name, ok, detail)
            return
        ok = rust_code == zig_code and rust_cat == zig_cat
        if not ok and rust_code != 0 and zig_code != 0:
            detail += f"; category {rust_cat!r} vs {zig_cat!r}"
        if rust_code != 0 and zig_code != 0:
            # A crash (panic/abort/SIGSEGV) is never an acceptable rejection.
            for label, code in (("rust", rust_code), ("zig", zig_code)):
                if code not in (1, 2):
                    ok = False
                    detail += f"; {label} exited {code} (crash, not a rejection)"
        self.record(name, ok, detail)

    def compare_shape(self, name: str, args: list[str], require_stdout: bool = False,
                      env: dict | None = None) -> None:
        """Require the same exit code and stream, allowing different help text."""
        rust_code, rust_cat, rust_out, rust_err = self.outcome(self.rust, args, env)
        zig_code, zig_cat, zig_out, zig_err = self.outcome(self.zig, args, env)
        ok = rust_code == zig_code and bool(rust_out) == bool(zig_out) and bool(rust_err) == bool(zig_err)
        if require_stdout:
            ok = ok and bool(zig_out)
        detail = (f"rust exit={rust_code} out={len(rust_out)}B err={len(rust_err)}B; "
                  f"zig exit={zig_code} out={len(zig_out)}B err={len(zig_err)}B")
        self.record(name, ok, detail)

    def require_success_output(self, name: str, binary: str, args: list[str], env: dict | None = None,
                               expect_stdout: bytes | None = None) -> bytes:
        code, cat, out, err = self.outcome(binary, args, env)
        ok = code == 0 and out != b""
        detail = f"exit={code} {cat!r} out={len(out)}B err={err[:120]!r}"
        if ok and expect_stdout is not None and out != expect_stdout:
            ok = False
            detail += f"; expected {len(expect_stdout)}B stdout, got {len(out)}B"
        self.record(name, ok, detail)
        return out


# ---------------------------------------------------------------------------
# Pack construction helpers
# ---------------------------------------------------------------------------

def read_zip(path: str) -> list[tuple[str, bytes]]:
    with zipfile.ZipFile(path) as archive:
        return [(info.filename, archive.read(info.filename)) for info in archive.infolist()]


def write_zip(path: str, entries: list[tuple[str, bytes]], compression=zipfile.ZIP_DEFLATED) -> None:
    with zipfile.ZipFile(path, "w", compression) as archive:
        for name, data in entries:
            archive.writestr(name, data)


def entries_of(path: str) -> dict[str, bytes]:
    return {name: data for name, data in read_zip(path)}


def replace_entry(path: str, target: str, data: bytes, out: str) -> None:
    entries = read_zip(path)
    write_zip(out, [(name, data if name == target else payload) for name, payload in entries])


def drop_entry(path: str, target: str, out: str) -> None:
    entries = [(name, payload) for name, payload in read_zip(path) if name != target]
    write_zip(out, entries)


def _append_duplicate(path: str, entries, entry_local: bytes, target: str) -> None:
    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    eocd = data.rfind(b"\x50\x4b\x05\x06")
    if eocd < 0:
        raise RuntimeError("no EOCD")
    cd_size = struct.unpack_from("<I", data, eocd + 12)[0]
    cd_offset = struct.unpack_from("<I", data, eocd + 16)[0]
    cd = data[cd_offset:cd_offset + cd_size]
    # Rebuild: prefix (locals) | new local | central directory | new central | EOCD.
    # The new local record is appended at the old central-directory offset, so
    # every existing local offset stays valid.
    prefix = bytes(data[:cd_offset])
    old_cd = bytes(cd)
    new_local = bytes(entry_local)
    central_record = None
    cursor = 0
    while cursor < len(old_cd):
        name_len = struct.unpack_from("<H", old_cd, cursor + 28)[0]
        extra_len = struct.unpack_from("<H", old_cd, cursor + 30)[0]
        comment_len = struct.unpack_from("<H", old_cd, cursor + 32)[0]
        name = old_cd[cursor + 46:cursor + 46 + name_len].decode("utf-8", "replace")
        record = bytearray(old_cd[cursor:cursor + 46 + name_len + extra_len + comment_len])
        if name == target:
            central_record = record
        cursor += 46 + name_len + extra_len + comment_len
    if central_record is None:
        raise RuntimeError("no central record")
    clone = bytearray(central_record)
    struct.pack_into("<I", clone, 42, len(prefix))
    rebuilt = bytearray()
    rebuilt += prefix + new_local
    rebuilt += old_cd + bytes(clone)
    new_eocd = bytearray(data[eocd:eocd + 22])
    total = struct.unpack_from("<H", new_eocd, 10)[0] + 1
    struct.pack_into("<H", new_eocd, 8, total)
    struct.pack_into("<H", new_eocd, 10, total)
    struct.pack_into("<I", new_eocd, 12, len(old_cd) + len(clone))
    struct.pack_into("<I", new_eocd, 16, len(prefix) + len(new_local))
    rebuilt += new_eocd
    with open(path, "wb") as handle:
        handle.write(rebuilt)


def patch_central(path: str, target: str, offset: int, fmt: str, value) -> None:
    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    eocd = data.rfind(b"\x50\x4b\x05\x06")
    cd_offset = struct.unpack_from("<I", data, eocd + 16)[0]
    cd_size = struct.unpack_from("<I", data, eocd + 12)[0]
    cursor = cd_offset
    while cursor < cd_offset + cd_size:
        name_len = struct.unpack_from("<H", data, cursor + 28)[0]
        extra_len = struct.unpack_from("<H", data, cursor + 30)[0]
        comment_len = struct.unpack_from("<H", data, cursor + 32)[0]
        name = data[cursor + 46:cursor + 46 + name_len].decode("utf-8", "replace")
        if name == target:
            struct.pack_into(fmt, data, cursor + offset, value)
            with open(path, "wb") as handle:
                handle.write(data)
            return
        cursor += 46 + name_len + extra_len + comment_len
    raise RuntimeError(f"no central record for {target}")


def patch_local(path: str, target: str, offset: int, fmt: str, value) -> None:
    with open(path, "rb") as handle:
        data = bytearray(handle.read())
    local = data.find(b"\x50\x4b\x03\x04")
    while local >= 0:
        name_len = struct.unpack_from("<H", data, local + 26)[0]
        name = data[local + 30:local + 30 + name_len].decode("utf-8", "replace")
        if name == target:
            struct.pack_into(fmt, data, local + offset, value)
            with open(path, "wb") as handle:
                handle.write(data)
            return
        local = data.find(b"\x50\x4b\x03\x04", local + 4)
    raise RuntimeError(f"no local record for {target}")


# ---------------------------------------------------------------------------
# Suites
# ---------------------------------------------------------------------------

def suite_cli(runner: Runner, work: str, fixture: dict) -> None:
    manifest = fixture["manifest"]
    model = fixture["model"]
    handler_manifest = fixture["handler_manifest"]
    module = fixture["module"]
    seed = "0707070707070707070707070707070707070707070707070707070707070707"
    signing_env = {"RILL_SIGNING_KEY_HEX": seed}
    out = os.path.join(work, "cli")

    cases = [
        ("cli:no-args", []),
        ("cli:unknown-subcommand", ["bogus"]),
        ("cli:create-no-flags", ["create"]),
        ("cli:create-missing-value", ["create", "--manifest"]),
        ("cli:create-unknown-flag", ["create", "--manifest", manifest, "--bogus", "x"]),
        ("cli:create-positional", ["create", manifest]),
        ("cli:create-duplicate-flag", ["create", "--manifest", manifest, "--output", f"{out}a", "--output", f"{out}b"]),
        ("cli:create-short-flag", ["create", "-m", manifest]),
        ("cli:create-version-flag", ["create", "--version"]),
        ("cli:verify-no-flags", ["verify"]),
        ("cli:verify-unknown-flag", ["verify", "--pack", "x", "--key-id", "k", "--public-key-hex", "00", "--nope", "1"]),
        ("cli:inspect-handler-no-flags", ["inspect-handler"]),
        ("cli:sign-index", ["sign-index"]),
        ("cli:verify-index", ["verify-index"]),
        ("cli:create-no-seed", ["create", "--manifest", manifest, "--model", model, "--output", f"{out}c"]),
        ("cli:create-bad-seed", ["create", "--manifest", manifest, "--model", model, "--output", f"{out}d"]),
        ("cli:create-missing-manifest", ["create", "--manifest", "/nonexistent/manifest.json", "--model", model,
                                         "--output", f"{out}e"]),
        ("cli:create-missing-model", ["create", "--manifest", manifest, "--model", "/nonexistent/model.json",
                                      "--output", f"{out}f"]),
        ("cli:verify-missing-pack", ["verify", "--pack", "/nonexistent/pack.rillpack", "--key-id", "k",
                                     "--public-key-hex", "00"]),
        ("cli:verify-bad-public-key", ["verify", "--pack", "/nonexistent/pack.rillpack", "--key-id", "k",
                                       "--public-key-hex", "zz"]),
        ("cli:create-handler-no-flags", ["create-handler"]),
        ("cli:create-handler-missing-module", ["create-handler", "--manifest", handler_manifest,
                                               "--module", "/nonexistent/module.wasm", "--output", f"{out}g"]),
        ("cli:create-handler-missing-manifest", ["create-handler", "--manifest", "/nonexistent/m.json",
                                                 "--module", module, "--output", f"{out}h"]),
    ]
    for name, args in (("cli:help", ["--help"]), ("cli:help-short", ["-h"]),
                       ("cli:create-help", ["create", "--help"]),
                       ("cli:create-help-short", ["create", "-h"]),
                       ("cli:verify-help", ["verify", "--help"])):
        runner.compare_shape(name, args)
    for name, args in (("cli:version", ["--version"]), ("cli:version-short", ["-V"])):
        runner.compare(name, args)
    for name, args in cases:
        env = None
        if "no-seed" in name or "bad-seed" in name or "missing" in name or "unknown-" in name or "positional" in name:
            env = {"RILL_SIGNING_KEY_HEX": ""} if ("seed" in name) else None
        runner.compare(name, args, env)

    # --flag=value is the clap-compatible spelling.
    joined = os.path.join(out, "joined.rillpack")
    runner.compare("cli:create-equals-form",
                   ["create", f"--manifest={manifest}", f"--model={model}", f"--output={joined}"], signing_env)
    runner.require_success_output("cli:create-equals-form-output", runner.zig,
                                  ["verify", "--pack", joined, "--key-id", fixture["key_id"],
                                   "--public-key-hex", fixture["public_key"]])
    # Help/version: the requirement is the same exit code, stream and a usable
    # body, not byte-identical text (the reference prints clap's wording).
    for name, args in (("cli:help-stdout", ["--help"]), ("cli:create-help-stdout", ["create", "--help"])):
        runner.compare_shape(name, args, require_stdout=True)
    runner.compare("cli:version-stdout", ["--version"])
    # A failed create must not leave an output file behind (atomic write).
    leftover = os.path.join(out, "leftover.rillpack")
    runner.outcome(runner.zig, ["create", "--manifest", manifest, "--model", "/nonexistent/model.json",
                                "--output", leftover], signing_env)
    runner.record("cli:no-partial-output", not os.path.exists(leftover),
                  f"leftover exists: {os.path.exists(leftover)}")
    # The signing seed must never appear in either stream.
    code, cat, stdout, stderr = runner.outcome(
        runner.zig, ["create", "--manifest", manifest, "--model", model, "--output", f"{out}i.rillpack"], signing_env)
    runner.record("cli:seed-not-leaked", seed not in stderr and seed not in stdout.decode("utf-8", "replace"),
                  "seed appears in output")


def suite_pack_structure(runner: Runner, work: str, fixture: dict) -> None:
    """Every produced pack must be a valid, complete, verifiable archive."""
    key_id = fixture["key_id"]
    public_key = fixture["public_key"]
    seed = "0707070707070707070707070707070707070707070707070707070707070707"
    env = {"RILL_SIGNING_KEY_HEX": seed}
    model_pack = os.path.join(work, "struct-model.rillpack")
    handler_pack = os.path.join(work, "struct-handler.rillhandler")
    runner.compare("pack:create-model", ["create", "--manifest", fixture["manifest"], "--model", fixture["model"],
                                         "--output", model_pack], env)
    runner.compare("pack:create-handler", ["create-handler", "--manifest", fixture["handler_manifest"],
                                           "--module", fixture["module"], "--output", handler_pack], env)

    for label, path, verify_arg, expected in (
        ("model", model_pack, "verify", ["manifest.json", "model.json", "checksums.json", "META-INF/signature.ed25519"]),
        ("handler", handler_pack, "inspect-handler",
         ["manifest.json", "handler.wasm", "checksums.json", "META-INF/signature.ed25519"]),
    ):
        entries = read_zip(path)
        names = [name for name, _ in entries]
        runner.record(f"pack:{label}-entry-order", names == expected, f"{names} != {expected}")
        checksums = json.loads(dict(entries)["checksums.json"])
        expected_names = sorted(["manifest.json", expected[1]])
        runner.record(f"pack:{label}-checksum-coverage",
                      sorted(checksums["files"].keys()) == expected_names,
                      f"{sorted(checksums['files'].keys())} != {expected_names}")
        signature = dict(entries)["META-INF/signature.ed25519"]
        runner.record(f"pack:{label}-signature-length", len(signature) == 64, f"{len(signature)} bytes")
        manifest_bytes = dict(entries)["manifest.json"]
        runner.record(f"pack:{label}-manifest-json", _is_json(manifest_bytes), "manifest is not valid JSON")
        # Both implementations must verify the artefact (each tool verifies the
        # pack this suite built, so a shared signer is not enough).
        path_flag = "--pack" if verify_arg == "verify" else "--handler"
        runner.compare(f"pack:{label}-cross-verify",
                       [verify_arg, path_flag, path, "--key-id", key_id, "--public-key-hex", public_key])


def _is_json(data: bytes) -> bool:
    try:
        json.loads(data)
    except Exception:
        return False
    return True


def suite_json(runner: Runner, work: str, fixture: dict) -> None:
    """Payload and manifest JSON edge cases (RL-03, RL-04)."""
    seed = "0707070707070707070707070707070707070707070707070707070707070707"
    env = {"RILL_SIGNING_KEY_HEX": seed}
    payload_cases = {
        "json:duplicate-keys": b'{"a":1,"a":2}',
        "json:duplicate-nested": b'{"o":{"k":1,"k":2},"a":[{"z":1,"z":2}]}',
        "json:truncated-utf8": b'{"s":"\xc3"}',
        "json:invalid-utf8-byte": b'{"s":"\xff"}',
        "json:overlong-encoding": b'{"s":"\xc0\xaf"}',
        "json:lone-continuation": b'{"s":"\x80"}',
        "json:lone-surrogate-escape": b'{"s":"\\ud800"}',
        "json:high-surrogate-bad-tail": b'{"s":"\\ud800\\u0000"}',
        "json:valid-surrogate-pair": b'{"s":"\\ud83d\\ude00"}',
        "json:control-char-raw": b'{"s":"a\x01b"}',
        "json:escaped-control": b'{"s":"\\u0001"}',
        "json:nul-escape": b'{"s":"\\u0000"}',
        "json:key-invalid-utf8": b'{"\xff":1}',
        "json:deep-100": (b"[" * 100) + b"1" + (b"]" * 100),
        "json:deep-127": (b"[" * 127) + b"1" + (b"]" * 127),
        "json:deep-128": (b"[" * 128) + b"1" + (b"]" * 128),
        "json:deep-200": (b"[" * 200) + b"1" + (b"]" * 200),
        "json:exponent-overflow": b'{"n":1e400}',
        "json:exponent-underflow": b'{"n":1e-400}',
        "json:huge-integer": b'{"n":123456789012345678901234567890123456789012345678901234567890}',
        "json:max-u64": b'{"n":18446744073709551615}',
        "json:u64-overflow": b'{"n":18446744073709551616}',
        "json:min-i64": b'{"n":-9223372036854775808}',
        "json:i64-underflow": b'{"n":-9223372036854775809}',
        "json:negative-zero": b'{"n":-0}',
        "json:negative-zero-float": b'{"n":-0.0}',
        "json:float-precision": b'{"n":0.1,"m":1e300,"k":5e-324,"j":2.2250738585072014e-308}',
        "json:float-roundtrip": b'{"n":1.7976931348623157e308,"m":1e-7,"k":1e15,"j":1e16}',
        "json:leading-zero": b'{"n":01}',
        "json:trailing-comma": b'{"a":1,}',
        "json:nan-literal": b'{"n":NaN}',
        "json:infinity-literal": b'{"n":Infinity}',
        "json:array-mixed": b'[1,"two",3.5,true,false,null,{"k":[1,2,{"z":0}]}]',
        "json:unicode-escapes": b'{"s":"\\u00e9\\u4e2d\\u6587\\ud83d\\ude00"}',
        "json:del-and-raw": b'{"s":"\x7f\\u007f"}',
        "json:empty-object": b'{}',
        "json:empty-array": b'[]',
        "json:scalar-root": b'42',
        "json:string-root": b'"hello"',
        "json:trailing-garbage": b'{"a":1} x',
        "json:bom": b'\xef\xbb\xbf{"a":1}',
    }
    for name, payload in payload_cases.items():
        path = os.path.join(work, name.replace(":", "_") + ".json")
        with open(path, "wb") as handle:
            handle.write(payload)
        rust_out = os.path.join(work, name.replace(":", "_") + ".rust.rillpack")
        zig_out = os.path.join(work, name.replace(":", "_") + ".zig.rillpack")
        rust = runner.outcome(runner.rust, ["create", "--manifest", fixture["manifest"], "--model", path,
                                            "--output", rust_out], env)
        zig = runner.outcome(runner.zig, ["create", "--manifest", fixture["manifest"], "--model", path,
                                          "--output", zig_out], env)
        detail = f"rust {rust[0]}/{rust[1]}, zig {zig[0]}/{zig[1]}"
        if rust[0] == 0 and zig[0] == 0:
            # Both accepted: the signed payload bytes must be identical.
            rust_bytes = entries_of(rust_out)["model.json"]
            zig_bytes = entries_of(zig_out)["model.json"]
            runner.record(name, rust_bytes == zig_bytes,
                          detail + ("; model.json bytes differ" if rust_bytes != zig_bytes else ""))
        else:
            ok = rust[0] == zig[0] and rust[1] == zig[1]
            runner.record(name, ok, detail + ("" if ok else f"; {rust[1]!r} vs {zig[1]!r}"))

    # Typed manifest duplicates: serde's derived deserializer rejects a repeated
    # struct field even though `Value` collapses it (RL-03).
    base_manifest = json.loads(open(fixture["manifest"], "rb").read())
    duplicate_manifest = ('{"formatVersion":1,"formatVersion":2,"id":"rillml.example.default",'
                          '"version":"0.7.0","runtimeApiVersion":2,"minRuntimeVersion":"0.7.0",'
                          '"publisherKeyId":"' + base_manifest["publisherKeyId"] +
                          '","capabilities":["rillml.example"]}')
    duplicate_manifest_path = os.path.join(work, "manifest-duplicate.json")
    with open(duplicate_manifest_path, "w", encoding="utf-8") as handle:
        handle.write(duplicate_manifest)
    runner.compare("json:manifest-duplicate-field",
                   ["create", "--manifest", duplicate_manifest_path, "--model", fixture["model"],
                    "--output", os.path.join(work, "manifest-duplicate.rillpack")], env)

    duplicate_unknown = ('{"formatVersion":1,"id":"rillml.example.default","version":"0.7.0",'
                         '"runtimeApiVersion":2,"minRuntimeVersion":"0.7.0",'
                         '"publisherKeyId":"' + base_manifest["publisherKeyId"] +
                         '","capabilities":["rillml.example"],"extra":1,"extra":2}')
    duplicate_unknown_path = os.path.join(work, "manifest-duplicate-unknown.json")
    with open(duplicate_unknown_path, "w", encoding="utf-8") as handle:
        handle.write(duplicate_unknown)
    runner.compare("json:manifest-duplicate-unknown-field",
                   ["create", "--manifest", duplicate_unknown_path, "--model", fixture["model"],
                    "--output", os.path.join(work, "manifest-duplicate-unknown.rillpack")], env)

    # Manifest-level UTF-8 / structure anomalies.
    for name, mutation in (
        ("json:manifest-invalid-utf8-id", lambda m: m.replace('"rillml.example.default"', '"\xffb"')),
        ("json:manifest-missing-field", lambda m: m.replace('"capabilities": ["rillml.example"],\n', "")),
        ("json:manifest-wrong-type", lambda m: m.replace('"formatVersion": 1', '"formatVersion": "1"')),
    ):
        text = open(fixture["manifest"], encoding="utf-8").read()
        mutated = mutation(text)
        path = os.path.join(work, name.replace(":", "_") + ".json")
        with open(path, "wb") as handle:
            handle.write(mutated.encode("utf-8", "surrogateescape") if isinstance(mutated, str) else mutated)
        runner.compare(name, ["create", "--manifest", path, "--model", fixture["model"],
                              "--output", os.path.join(work, name.replace(":", "_") + ".rillpack")], env)


def suite_semver(runner: Runner, work: str, fixture: dict) -> None:
    """Pre-release comparison, including identifiers wider than u64 (RL-07)."""
    seed = "0707070707070707070707070707070707070707070707070707070707070707"
    env = {"RILL_SIGNING_KEY_HEX": seed}
    key_id = fixture["key_id"]
    public_key = fixture["public_key"]
    base = json.loads(open(fixture["manifest"], "rb").read())

    # `runtime_version` is 1.5.6, so a minimum above it must be rejected and a
    # minimum at or below it accepted. Overlong numeric identifiers exercise the
    # comparison that previously fell back to string ordering.
    cases = {
        "semver:min-equal": "1.5.6",
        "semver:min-older": "1.5.5",
        "semver:min-newer-patch": "1.5.7",
        "semver:min-newer-prerelease": "1.5.7-0",
        "semver:prerelease-equal-runtime": "1.5.6-0",
        "semver:overlong-numeric-newer": "1.5.7-99999999999999999999999999",
        "semver:overlong-numeric-older": "1.5.6-99999999999999999999999999",
        "semver:overlong-numeric-vs-short": "1.5.6-99999999999999999999999999",
        "semver:oversized-numeric-identifier": "1.5.6-18446744073709551616",
        "semver:leading-zero-prerelease": "1.5.6-01",
        "semver:alpha-prerelease": "1.5.6-alpha",
        "semver:alpha-vs-numeric": "1.5.6-1.alpha",
        "semver:build-metadata": "1.5.6+build.7",
        "semver:huge-major": "99999999999999999999.0.0",
        "semver:invalid-two-part": "1.5",
        "semver:invalid-empty": "",
        "semver:runtime-invalid-version": "1.5.6",
    }
    for name, minimum in cases.items():
        manifest = dict(base)
        manifest["minRuntimeVersion"] = minimum
        if name == "semver:runtime-invalid-version":
            manifest["version"] = "1.5"
        path = os.path.join(work, name.replace(":", "_") + ".json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        pack_path = os.path.join(work, name.replace(":", "_") + ".rillpack")
        rust = runner.outcome(runner.rust, ["create", "--manifest", path, "--model", fixture["model"],
                                            "--output", pack_path + ".rust"], env)
        zig = runner.outcome(runner.zig, ["create", "--manifest", path, "--model", fixture["model"],
                                          "--output", pack_path + ".zig"], env)
        detail = f"rust {rust[0]}/{rust[1]}, zig {zig[0]}/{zig[1]}"
        if rust[0] != 0 or zig[0] != 0:
            ok = rust[0] == zig[0] and rust[1] == zig[1]
            runner.record(name, ok, detail)
            continue
        # Both built the pack: verification must agree as well (the runtime
        # comparison happens on read).
        rust_verify = runner.outcome(runner.rust, ["verify", "--pack", pack_path + ".rust", "--key-id", key_id,
                                                   "--public-key-hex", public_key])
        zig_verify = runner.outcome(runner.zig, ["verify", "--pack", pack_path + ".rust", "--key-id", key_id,
                                                 "--public-key-hex", public_key])
        ok = (rust_verify[0], rust_verify[1]) == (zig_verify[0], zig_verify[1]) and rust_verify[2] == zig_verify[2]
        runner.record(name, ok, detail + f"; verify rust {rust_verify[0]}/{rust_verify[1]}, "
                                         f"zig {zig_verify[0]}/{zig_verify[1]}")

    # Ordering must be transitive and integer-like on a sorted ladder of
    # pre-release identifiers: the older minimum must be accepted and the newer
    # one rejected, whatever the identifier length.
    ladder = [
        "1.5.6-1", "1.5.6-2", "1.5.6-9", "1.5.6-10", "1.5.6-99", "1.5.6-100",
        "1.5.6-9999999999999999999", "1.5.6-99999999999999999999", "1.5.6-999999999999999999999",
    ]
    for index, minimum in enumerate(ladder):
        manifest = dict(base)
        manifest["minRuntimeVersion"] = minimum
        path = os.path.join(work, f"ladder-{index}.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(manifest, handle)
        runner.compare(f"semver:ladder-{index}", ["create", "--manifest", path, "--model", fixture["model"],
                                                  "--output", os.path.join(work, f"ladder-{index}.rillpack")], env)


def suite_zip(runner: Runner, work: str, fixture: dict) -> None:
    """Archive structure, limits and resource safety (RL-05)."""
    seed = "0707070707070707070707070707070707070707070707070707070707070707"
    env = {"RILL_SIGNING_KEY_HEX": seed}
    key_id = fixture["key_id"]
    public_key = fixture["public_key"]
    good = os.path.join(work, "good.rillpack")
    runner.outcome(runner.rust, ["create", "--manifest", fixture["manifest"], "--model", fixture["model"],
                                 "--output", good], env)

    def verify_args(path: str) -> list[str]:
        return ["verify", "--pack", path, "--key-id", key_id, "--public-key-hex", public_key]

    def case(name: str, path: str) -> None:
        runner.compare(name, verify_args(path))

    # Baseline: the unmodified pack must verify in both tools.
    case("zip:baseline", good)

    # Missing / extra entries.
    missing = os.path.join(work, "zip-missing.rillpack")
    drop_entry(good, "manifest.json", missing)
    case("zip:missing-manifest", missing)
    missing_sig = os.path.join(work, "zip-missing-sig.rillpack")
    drop_entry(good, "META-INF/signature.ed25519", missing_sig)
    case("zip:missing-signature", missing_sig)
    extra = os.path.join(work, "zip-extra.rillpack")
    write_zip(extra, read_zip(good) + [("evil.json", b"{}")])
    case("zip:extra-entry", extra)
    traversal = os.path.join(work, "zip-traversal.rillpack")
    write_zip(traversal, read_zip(good) + [("../evil.json", b"{}")])
    case("zip:path-traversal", traversal)
    absolute = os.path.join(work, "zip-absolute.rillpack")
    write_zip(absolute, read_zip(good) + [("/etc/passwd", b"x")])
    case("zip:absolute-path", absolute)
    backslash = os.path.join(work, "zip-backslash.rillpack")
    write_zip(backslash, read_zip(good) + [("dir\\evil.json", b"x")])
    case("zip:backslash-path", backslash)
    directory = os.path.join(work, "zip-directory.rillpack")
    write_zip(directory, read_zip(good) + [("docs/", b"")])
    case("zip:directory-entry", directory)
    duplicate = os.path.join(work, "zip-duplicate.rillpack")
    shutil.copyfile(good, duplicate)
    _append_duplicate(duplicate, None, _local_record(good, "model.json"), "model.json")
    case("zip:duplicate-entry", duplicate)

    # Size / count limits.
    nine = os.path.join(work, "zip-nine.rillpack")
    write_zip(nine, read_zip(good) + [(f"extra{i}.json", b"{}") for i in range(5)])
    case("zip:too-many-files", nine)
    oversized = os.path.join(work, "zip-oversized.rillpack")
    replace_entry(good, "model.json", b"x" * (256 * 1024 + 1), oversized)
    case("zip:file-too-large", oversized)
    ratio = os.path.join(work, "zip-ratio.rillpack")
    replace_entry(good, "model.json", b"0" * (200 * 1024), ratio)
    case("zip:compression-ratio", ratio)
    total = os.path.join(work, "zip-total.rillpack")
    big_payload = json.dumps({"a": "y" * (250 * 1024)}).encode()
    replace_entry(good, "model.json", big_payload, total)
    case("zip:total-size", total)

    # Header consistency.
    local_name = os.path.join(work, "zip-local-name.rillpack")
    shutil.copyfile(good, local_name)
    patch_local(local_name, "model.json", 30, "16s", b"modem.json\0\0\0\0")
    case("zip:local-header-name-mismatch", local_name)
    local_method = os.path.join(work, "zip-local-method.rillpack")
    shutil.copyfile(good, local_method)
    patch_local(local_method, "model.json", 8, "<H", 0)
    case("zip:local-header-method-mismatch", local_method)
    local_sizes = os.path.join(work, "zip-local-sizes.rillpack")
    shutil.copyfile(good, local_sizes)
    patch_local(local_sizes, "model.json", 22, "<I", 3)
    case("zip:local-header-size-mismatch", local_sizes)
    crc = os.path.join(work, "zip-crc.rillpack")
    shutil.copyfile(good, crc)
    patch_central(crc, "model.json", 16, "<I", 0xDEADBEEF)
    patch_local(crc, "model.json", 14, "<I", 0xDEADBEEF)
    case("zip:crc-mismatch", crc)
    encrypted = os.path.join(work, "zip-encrypted.rillpack")
    shutil.copyfile(good, encrypted)
    patch_central(encrypted, "model.json", 8, "<H", 0x0001)
    case("zip:encrypted-entry", encrypted)
    method = os.path.join(work, "zip-method.rillpack")
    shutil.copyfile(good, method)
    patch_central(method, "model.json", 10, "<H", 12)
    case("zip:unsupported-method", method)

    # End record structure.
    truncated = os.path.join(work, "zip-truncated.rillpack")
    with open(good, "rb") as handle:
        data = handle.read()
    with open(truncated, "wb") as handle:
        handle.write(data[: len(data) // 2])
    case("zip:truncated", truncated)
    eocd_bad_offset = os.path.join(work, "zip-bad-cd-offset.rillpack")
    with open(good, "rb") as handle:
        data = bytearray(handle.read())
    eocd = data.rfind(b"\x50\x4b\x05\x06")
    struct.pack_into("<I", data, eocd + 16, 0xFFFFFF00)
    with open(eocd_bad_offset, "wb") as handle:
        handle.write(data)
    case("zip:central-directory-out-of-range", eocd_bad_offset)
    eocd_bad_size = os.path.join(work, "zip-bad-cd-size.rillpack")
    with open(good, "rb") as handle:
        data = bytearray(handle.read())
    eocd = data.rfind(b"\x50\x4b\x05\x06")
    struct.pack_into("<I", data, eocd + 12, 0xFFFFFF00)
    with open(eocd_bad_size, "wb") as handle:
        handle.write(data)
    case("zip:central-directory-size-out-of-range", eocd_bad_size)
    eocd_count = os.path.join(work, "zip-bad-count.rillpack")
    with open(good, "rb") as handle:
        data = bytearray(handle.read())
    eocd = data.rfind(b"\x50\x4b\x05\x06")
    struct.pack_into("<H", data, eocd + 10, 0xFFFF)
    struct.pack_into("<H", data, eocd + 8, 0xFFFF)
    with open(eocd_count, "wb") as handle:
        handle.write(data)
    case("zip:entry-count-overflow", eocd_count)
    zip64 = os.path.join(work, "zip64.rillpack")
    with open(good, "rb") as handle:
        data = bytearray(handle.read())
    eocd = data.rfind(b"\x50\x4b\x05\x06")
    struct.pack_into("<I", data, eocd + 16, 0xFFFFFFFF)
    with open(zip64, "wb") as handle:
        handle.write(data)
    case("zip:zip64-marker", zip64)
    eocd_comment = os.path.join(work, "zip-eocd-in-comment.rillpack")
    with open(good, "rb") as handle:
        data = bytearray(handle.read())
    data += b"\x50\x4b\x05\x06" + b"\x00" * 18
    with open(eocd_comment, "wb") as handle:
        handle.write(data)
    case("zip:eocd-signature-in-trailing-data", eocd_comment)
    trailing = os.path.join(work, "zip-trailing.rillpack")
    with open(good, "rb") as handle:
        data = handle.read()
    with open(trailing, "wb") as handle:
        handle.write(data + b"APPLICATION-DATA")
    case("zip:trailing-data-after-eocd", trailing)
    empty = os.path.join(work, "zip-empty.rillpack")
    with open(empty, "wb") as handle:
        handle.write(b"")
    case("zip:empty-file", empty)
    not_zip = os.path.join(work, "zip-not-a-zip.rillpack")
    with open(not_zip, "wb") as handle:
        handle.write(b"PK\x03\x04" + b"\x00" * 40)
    case("zip:not-a-zip", not_zip)


def _local_record(pack: str, target: str) -> bytes:
    with open(pack, "rb") as handle:
        data = handle.read()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for info in archive.infolist():
            if info.filename == target:
                end = info.header_offset + 30 + len(info.filename) + info.compress_size
                if info.flag_bits & 0x08:
                    end += 16
                return data[info.header_offset:end]
    raise RuntimeError(f"{target} not found")


def suite_signature(runner: Runner, work: str, fixture: dict) -> None:
    """Ed25519 and checksum contract, including historical packs (RL-09)."""
    seed = "0707070707070707070707070707070707070707070707070707070707070707"
    env = {"RILL_SIGNING_KEY_HEX": seed}
    key_id = fixture["key_id"]
    public_key = fixture["public_key"]
    good = os.path.join(work, "sig.rillpack")
    runner.outcome(runner.rust, ["create", "--manifest", fixture["manifest"], "--model", fixture["model"],
                                 "--output", good], env)

    def case(name: str, path: str, kid: str = key_id, pub: str = public_key) -> None:
        runner.compare(name, ["verify", "--pack", path, "--key-id", kid, "--public-key-hex", pub])

    case("sig:baseline", good)
    case("sig:wrong-public-key", good, key_id, "00" * 32)
    case("sig:wrong-key-id", good, "wrong-key")
    case("sig:short-public-key", good, key_id, "abcd")

    truncated_sig = os.path.join(work, "sig-truncated.rillpack")
    replace_entry(good, "META-INF/signature.ed25519", b"\x00" * 63, truncated_sig)
    case("sig:truncated-signature", truncated_sig)
    zero_sig = os.path.join(work, "sig-zero.rillpack")
    replace_entry(good, "META-INF/signature.ed25519", b"\x00" * 64, zero_sig)
    case("sig:zero-signature", zero_sig)
    flipped = os.path.join(work, "sig-flipped.rillpack")
    original = entries_of(good)["META-INF/signature.ed25519"]
    replace_entry(good, "META-INF/signature.ed25519", bytes([original[0] ^ 0x01]) + original[1:], flipped)
    case("sig:tampered-signature", flipped)
    tampered_model = os.path.join(work, "sig-tampered-model.rillpack")
    replace_entry(good, "model.json", b'{"tampered":true}', tampered_model)
    case("sig:tampered-payload", tampered_model)
    tampered_manifest = os.path.join(work, "sig-tampered-manifest.rillpack")
    manifest = json.loads(entries_of(good)["manifest.json"])
    manifest["version"] = "9.9.9"
    replace_entry(good, "manifest.json", json.dumps(manifest).encode(), tampered_manifest)
    case("sig:tampered-manifest", tampered_manifest)
    checksum_extra = os.path.join(work, "sig-checksum-extra.rillpack")
    checksums = json.loads(entries_of(good)["checksums.json"])
    checksums["files"]["META-INF/signature.ed25519"] = "00" * 32
    replace_entry(good, "checksums.json", json.dumps(checksums).encode(), checksum_extra)
    case("sig:checksum-coverage-extra", checksum_extra)
    checksum_missing = os.path.join(work, "sig-checksum-missing.rillpack")
    checksums = json.loads(entries_of(good)["checksums.json"])
    del checksums["files"]["model.json"]
    replace_entry(good, "checksums.json", json.dumps(checksums).encode(), checksum_missing)
    case("sig:checksum-coverage-missing", checksum_missing)
    checksum_wrong = os.path.join(work, "sig-checksum-wrong.rillpack")
    checksums = json.loads(entries_of(good)["checksums.json"])
    checksums["files"]["model.json"] = "11" * 32
    replace_entry(good, "checksums.json", json.dumps(checksums).encode(), checksum_wrong)
    case("sig:checksum-mismatch", checksum_wrong)
    checksum_schema = os.path.join(work, "sig-checksum-schema.rillpack")
    checksums = json.loads(entries_of(good)["checksums.json"])
    checksums["schemaVersion"] = 2
    replace_entry(good, "checksums.json", json.dumps(checksums).encode(), checksum_schema)
    case("sig:checksum-schema-version", checksum_schema)
    checksum_dup = os.path.join(work, "sig-checksum-duplicate.rillpack")
    replace_entry(good, "checksums.json",
                  b'{"schemaVersion":1,"schemaVersion":1,"files":{"manifest.json":"00","model.json":"00"}}',
                  checksum_dup)
    case("sig:checksum-duplicate-field", checksum_dup)
    checksum_not_object = os.path.join(work, "sig-checksum-array.rillpack")
    replace_entry(good, "checksums.json", b"[]", checksum_not_object)
    case("sig:checksum-not-an-object", checksum_not_object)
    checksum_unknown = os.path.join(work, "sig-checksum-unknown.rillpack")
    checksums = json.loads(entries_of(good)["checksums.json"])
    checksums["extra"] = 1
    replace_entry(good, "checksums.json", json.dumps(checksums).encode(), checksum_unknown)
    case("sig:checksum-unknown-field", checksum_unknown)
    signature_object = os.path.join(work, "sig-signature-object.rillpack")
    replace_entry(good, "META-INF/signature.ed25519", b'{"sig":"00"}', signature_object)
    case("sig:signature-not-bytes", signature_object)


def suite_historical(runner: Runner, assets: str | None, key_id: str | None, public_key: str | None) -> None:
    if not assets or not key_id or not public_key:
        raise SystemExit("contract tests: --assets/--key-id/--public-key-hex are required for the historical suite")
    packs = sorted(
        os.path.join(assets, name) for name in os.listdir(assets)
        if name.endswith(".rillpack") or name.endswith(".rillhandler")
    )
    if not packs:
        raise SystemExit(f"contract tests: no signed packs found in {assets}")
    for pack in packs:
        name = f"asset:{os.path.basename(pack)}"
        if pack.endswith(".rillpack"):
            args = ["verify", "--pack", pack]
        else:
            args = ["inspect-handler", "--handler", pack]
        runner.compare(name, args + ["--key-id", key_id, "--public-key-hex", public_key])
        # A tampered copy of a shipped asset must be rejected by both.
        tampered = pack + ".tampered"
        shutil.copyfile(pack, tampered)
        target = "model.json" if pack.endswith(".rillpack") else "handler.wasm"
        try:
            replace_entry(pack, target, b"tampered", tampered)
        except Exception:  # pragma: no cover - fixture must contain the payload
            raise
        runner.compare(f"{name}:tampered", args[:-1] + [tampered] + ["--key-id", key_id,
                                                                    "--public-key-hex", public_key])
        os.unlink(tampered)


def derive_public_key(zig_binary: str, seed: str) -> str:
    keygen = os.path.join(os.path.dirname(os.path.abspath(zig_binary)), "keygen")
    if not os.access(keygen, os.X_OK):
        raise SystemExit(f"contract tests: keygen probe missing next to {zig_binary}")
    completed = subprocess.run([keygen, seed], stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
    if completed.returncode != 0:
        raise SystemExit(f"contract tests: keygen failed: {completed.stderr.decode()}")
    return completed.stdout.decode().strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rust", required=True)
    parser.add_argument("--zig", required=True)
    parser.add_argument("--work")
    parser.add_argument("--json")
    parser.add_argument("--assets")
    parser.add_argument("--key-id")
    parser.add_argument("--test-key-id", default="test-key")
    parser.add_argument("--test-seed",
                        default="0707070707070707070707070707070707070707070707070707070707070707")
    parser.add_argument("--public-key-hex")
    parser.add_argument("--root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    options = parser.parse_args()

    root = options.root
    fixture = {
        "manifest": os.path.join(root, "models/example-default/manifest.json"),
        "model": os.path.join(root, "models/example-default/model.json"),
        "handler_manifest": os.path.join(root, "handlers/echo-handler/manifest.json"),
        "module": os.path.join(root, "crates/rill-runtime/tests/fixtures/handler-v1-component.wasm"),
        # Packs built by the suite are signed with the test seed; the published
        # key is only used for the historical assets.
        "key_id": json.load(open(os.path.join(root, "models/example-default/manifest.json"),
                                 encoding="utf-8"))["publisherKeyId"],
        "public_key": derive_public_key(options.zig, options.test_seed),
    }
    for label in ("manifest", "model", "handler_manifest", "module"):
        if not os.path.isfile(fixture[label]):
            raise SystemExit(f"contract tests: missing fixture {fixture[label]}")
    for label, path in (("rust", options.rust), ("zig", options.zig)):
        if not os.access(path, os.X_OK):
            raise SystemExit(f"contract tests: {label} binary {path} is not executable")
    if not options.public_key_hex and options.assets:
        raise SystemExit("contract tests: --public-key-hex is required with --assets")

    work = options.work or tempfile.mkdtemp(prefix="rill-pack-contract-")
    os.makedirs(work, exist_ok=True)
    runner = Runner(os.path.abspath(options.rust), os.path.abspath(options.zig), work)

    suite_cli(runner, work, fixture)
    suite_pack_structure(runner, work, fixture)
    suite_json(runner, work, fixture)
    suite_semver(runner, work, fixture)
    suite_zip(runner, work, fixture)
    suite_signature(runner, work, fixture)
    suite_historical(runner, options.assets, options.key_id or "rillml-examples-2026-001",
                     options.public_key_hex or "")

    failures = [result for result in runner.results if not result.ok and not result.documented]
    documented = [result for result in runner.results if not result.ok and result.documented]
    for result in documented:
        print(f"XFAIL {result.name}: {DOCUMENTED_DIFFERENCES[result.name]}")
        print(f"      {result.detail}")
    for result in failures:
        print(f"FAIL  {result.name}: {result.detail}")
    print(f"\ncontract summary: {len(runner.results) - len(failures) - len(documented)} passed, "
          f"{len(failures)} failed, {len(documented)} documented differences, 0 skipped")

    if options.json:
        with open(options.json, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "work": work,
                    "total": len(runner.results),
                    "failed": len(failures),
                    "documented": len(documented),
                    "cases": [
                        {"name": r.name, "ok": r.ok, "documented": r.documented, "detail": r.detail}
                        for r in runner.results
                    ],
                },
                handle,
                indent=2,
                sort_keys=True,
            )
            handle.write("\n")
    return 0 if not failures else 1


if __name__ == "__main__":
    sys.exit(main())
