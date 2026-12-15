#!/usr/bin/env python3
"""Independent v6 no-probe validation/holdout track for the v8.3 candidates.

The v8.3 global protocol authorizes probes, so it cannot be passed to the old
v6 evaluator together with --no-probes.  This runner creates a separate
``domain=validation, allow_probes=false`` protocol and a separate seed registry.
It never rewrites the original protocol, final freeze, manifests or reports.

The evaluated model/configuration/initial-state assets remain the frozen v8.3
assets.  Only the evaluation-protocol identity belongs to this secondary track.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


DOMAINS = ("test", "ood", "counterfactuals", "episodes")
FREEZE_KEYS = (
    "binary_sha256", "model_sha256", "configuration_sha256",
    "training_manifest_sha256", "protocol_sha256", "initial_state_sha256",
)


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_new(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")


def validate_no_probe_protocol(doc: dict) -> None:
    require(doc.get("domain") == "validation" and
            doc.get("allow_probes") is False and
            doc.get("no_probes") is True,
            "no-probe protocol must be domain=validation, allow_probes=false, no_probes=true")
    require(doc.get("schema") == "rillml-evaluation-protocol-v1",
            "unexpected no-probe protocol schema")


def project_freeze(original: dict, actual: dict, protocol_sha256: str) -> dict:
    require(set(original) == set(FREEZE_KEYS), "original freeze keys mismatch")
    require(set(actual) == set(FREEZE_KEYS) - {"protocol_sha256"},
            "actual non-protocol freeze keys mismatch")
    result = {}
    for key in FREEZE_KEYS:
        value = protocol_sha256 if key == "protocol_sha256" else actual[key]
        require(isinstance(value, str) and len(value) == 64 and
                all(char in "0123456789abcdef" for char in value),
                f"{key}: invalid SHA-256")
        if key != "protocol_sha256":
            require(value == original[key],
                    f"{key} differs from original v8.3 freeze")
        result[key] = value
    return result


class NoProbeTrack:
    def __init__(self, root: Path, pack: Path, source_root: Path):
        self.root = root.resolve()
        self.pack = pack.resolve()
        self.source_root = source_root.resolve()
        self.tools = self.pack / "baseline_v71/tools"
        self.registry = self.root / "registry"
        self.private = self.root / "private"
        self.reports = self.root / "reports"
        self.specs = self.root / "specs"
        sys.path.insert(0, str(self.tools))
        import evaluation_v6 as v6  # noqa: PLC0415
        import corpus_v4 as corpus  # noqa: PLC0415
        self.v6 = v6
        self.corpus = corpus

    def paths(self, domain: str, attempt: int = 1) -> dict[str, Path]:
        require(type(attempt) is int and attempt >= 1, "attempt must be positive")
        suffix = "" if attempt == 1 else f"-attempt{attempt}"
        if domain == "validation":
            return {
                "out": self.private / f"validation{suffix}",
                "binding": self.registry / f"validation-binding{suffix}.json",
                "complete": self.registry / f"validation-complete{suffix}.json",
            }
        if domain == "holdout":
            return {
                "out": self.private / f"holdout{suffix}",
                "binding": self.registry / f"holdout-binding{suffix}.json",
                "complete": self.registry / f"holdout-complete{suffix}.json",
            }
        raise ValueError("domain must be validation or holdout")

    def latest_complete(self, domain: str) -> dict:
        candidates = []
        for path in self.registry.glob(f"{domain}-complete*.json"):
            doc = read_json(path)
            candidates.append((path, doc))
        require(candidates, f"no complete {domain} generation")
        path, doc = max(candidates, key=lambda item: item[0].name)
        require(doc.get("status") == "complete", "invalid completion record")
        return doc

    def protocol(self) -> tuple[Path, dict]:
        path = self.root / "protocol.json"
        require(path.is_file(), "no-probe protocol is not initialized")
        doc = read_json(path)
        validate_no_probe_protocol(doc)
        return path, doc

    def initialize(self, original_protocol: Path) -> None:
        require(not (self.root / "protocol.json").exists(),
                "no-probe track is already initialized")
        source = read_json(original_protocol)
        require(source.get("allow_probes") is True,
                "source global protocol must be the original probe-enabled registration")
        protocol = {
            "schema": "rillml-evaluation-protocol-v1",
            "domain": "validation",
            "allow_probes": False,
            "no_probes": True,
            "mode": "frozen_v83_candidate_no_probe_evaluation",
            "sourceGlobalProtocolSha256": sha256(original_protocol),
            "track": "independent-v6-no-probe-v1",
            "seedPolicy": "fresh validation and holdout seeds in a separate registry; no reuse of consumed v6/v8 seeds",
            "metrics": "unmodified baseline_v71 v6 data generation, evaluator and online phase formulas",
            "qualification": "nonblind synthetic until independent OS isolation and durable evidence are separately verified",
            "selection": "frozen v8.3 finalists reused; no retraining, reselection or holdout-driven modification in this track",
        }
        write_new(self.root / "protocol.json", protocol)
        self.registry.mkdir(parents=True, exist_ok=True)
        write_new(self.registry / "track.json", {
            "schema": "rillml-v83-v6-noprobe-track-v1",
            "sourceGlobalProtocolSha256": sha256(original_protocol),
            "protocolSha256": sha256(self.root / "protocol.json"),
            "originalFinalFreezeSha256": sha256(
                self.source_root / "registry/final-freeze.json"),
            "scope": "secondary no-probe v6 validation/holdout only; does not alter the original three-domain freeze",
        })

    def _used_seeds_and_prior_static(self):
        """Reserve old seeds and retain old static near-duplicate coverage."""
        used = set()
        previous = []
        original_registry = self.source_root / "registry/v6-registry.json"
        entries = read_json(original_registry)
        require(isinstance(entries, list), "original v6 registry must be a list")
        for entry in entries:
            used.update(entry.get("seeds", []))
            if entry.get("status") != "complete":
                continue
            for filename, digest in entry.get("static_files", {}).items():
                rows, raw = self.corpus.load(filename)
                require(self.corpus.sha(raw) == digest,
                        f"original registered static data changed: {filename}")
                previous.extend(rows)

        # v8 static rows use a different schema and are checked by v8's own
        # near-duplicate gate.  Their seeds still must not be reused by v6.
        v8_registry = self.source_root / "registry/v8-registry.json"
        if v8_registry.is_file():
            for entry in read_json(v8_registry):
                seeds = entry.get("seeds", {})
                if isinstance(seeds, dict):
                    for values in seeds.values():
                        used.update(values)
                elif isinstance(seeds, list):
                    used.update(seeds)
        neural_registry = self.source_root / "registry/neural-registry.json"
        if neural_registry.is_file():
            for entry in read_json(neural_registry):
                seeds = entry.get("seeds", {})
                if isinstance(seeds, dict):
                    for values in seeds.values():
                        used.update(values)
                elif isinstance(seeds, list):
                    used.update(seeds)
        return used, previous

    def generate(self, domain: str, attempt: int = 1) -> dict:
        protocol_path, _ = self.protocol()
        paths = self.paths(domain, attempt)
        require(not paths["binding"].exists() and not paths["complete"].exists(),
                f"{domain} reservation/completion already exists for this attempt")
        require(not paths["out"].exists(), f"{domain} output already exists")
        require(attempt == 1 or any(
            self.paths(domain, previous)["binding"].exists()
            for previous in range(1, attempt)),
            "retry attempt requires the earlier failed reservation")
        if domain == "holdout":
            require(self.latest_complete("validation")["protocol_sha256"] ==
                    sha256(protocol_path),
                    "holdout requires completed no-probe validation with the same protocol")
            freeze = self.freeze()
        else:
            freeze = None
        self.private.mkdir(parents=True, exist_ok=True)
        self.registry.mkdir(parents=True, exist_ok=True)
        registry = self.registry / "v6-registry.json"

        # Reserve before generation.  A failed attempt remains consumed.
        write_new(paths["binding"], {
            "schema": "rillml-v6-noprobe-reservation-v1",
            "domain": domain,
            "status": "reserved",
            "protocol_sha256": sha256(protocol_path),
            "output": str(paths["out"]),
            "createdAt": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })

        old_blocked = set(self.v6.BLOCKED)
        inherited_registry = self.registry / "inherited-v6-registry.json"
        if not inherited_registry.exists():
            original_entries = read_json(self.source_root / "registry/v6-registry.json")
            write_new(inherited_registry, original_entries)
        # The old generator reads one registry.  Preserve the original entries
        # and append this track's reservations so failed attempts also consume
        # their seeds without modifying the original registry.
        combined_registry = self.registry / "combined-v6-registry.json"
        original_entries = read_json(inherited_registry)
        original_count = len(original_entries)
        local_entries = read_json(registry) if registry.exists() else []
        combined_registry.write_text(json.dumps(
            original_entries + local_entries, indent=2) + "\n", encoding="utf-8")
        try:
            used, previous = self._used_seeds_and_prior_static()
            self.v6.BLOCKED = old_blocked | used
            result = self.v6.reserve_and_generate(
                ("validation",) if domain == "validation" else self.v6.DOMAINS[1:],
                paths["out"], combined_registry, freeze)
        finally:
            # Preserve any new reservation even when data generation fails;
            # keep the local registry separate from the inherited originals.
            if combined_registry.exists():
                all_entries = read_json(combined_registry)
                registry.write_text(json.dumps(
                    all_entries[original_count:], indent=2) + "\n", encoding="utf-8")
            self.v6.BLOCKED = old_blocked

        manifest = paths["out"] / "manifest.json"
        manifest_doc = read_json(manifest)
        if domain == "validation":
            combined = self.v6.public_rows() + previous + self.corpus.load(
                paths["out"] / "validation.jsonl")[0]
        else:
            combined = self.v6.public_rows() + previous
            for name in ("test", "ood"):
                combined += self.corpus.load(paths["out"] / f"{name}.jsonl")[0]
        self.corpus.validate(combined)
        self.v6.near_effective(combined)

        completion = {
            "schema": "rillml-v6-noprobe-completion-v1",
            "domain": domain,
            "status": "complete",
            "protocol": str(protocol_path),
            "protocol_sha256": sha256(protocol_path),
            "manifest": str(manifest),
            "manifest_sha256": sha256(manifest),
            "seed_domains": manifest_doc["seed_domains"],
            "reservation": str(paths["binding"]),
            "result": result,
        }
        write_new(paths["complete"], completion)
        if domain == "validation":
            write_new(self.registry / "validation-seed-binding.json", {
                "schema": "rillml-v6-noprobe-validation-seeds-v1",
                "protocol_sha256": sha256(protocol_path),
                "manifest_sha256": sha256(manifest),
                "validationSeeds": manifest_doc["seed_domains"]["validation"],
            })
        return completion

    def candidates(self) -> dict:
        source = self.source_root / "specs-final.json"
        value = read_json(source)
        require(isinstance(value, dict) and len(value) == 8,
                "expected the eight original v8.3 finalists")
        return value

    def fast_spec(self, candidate: str) -> dict:
        entry = self.candidates()[candidate]
        spec_path = Path(entry["fast"])
        spec = read_json(spec_path)
        required_files = {"binary", "model", "configuration",
                          "training_manifest", "initial_state", "protocol"}
        require(set(spec.get("files", {})) >= required_files,
                "fast spec is missing frozen asset paths")
        require(isinstance(spec.get("argv"), list) and spec["argv"],
                "fast spec is missing adapter argv")
        return spec

    def projected_original_freeze(self) -> dict:
        doc = read_json(self.source_root / "registry/v6-freeze.json")
        require(set(doc) == set(self.candidates()),
                "original v6 projection/finalist mismatch")
        return doc

    def freeze(self) -> dict:
        protocol_sha = sha256(self.root / "protocol.json")
        original = self.projected_original_freeze()
        frozen = {}
        for candidate, expected in original.items():
            spec = self.fast_spec(candidate)
            files = spec["files"]
            actual = {
                "binary_sha256": sha256(Path(files["binary"])),
                "model_sha256": sha256(Path(files["model"])),
                "configuration_sha256": sha256(Path(files["configuration"])),
                "training_manifest_sha256": sha256(Path(files["training_manifest"])),
                "initial_state_sha256": sha256(Path(files["initial_state"])),
            }
            frozen[candidate] = project_freeze(expected, actual, protocol_sha)
        return frozen

    def write_freeze(self) -> Path:
        path = self.registry / "v6-freeze.json"
        require(not path.exists(), "no-probe v6 freeze already exists")
        write_new(path, self.freeze())
        write_new(self.registry / "freeze-binding.json", {
            "schema": "rillml-v6-noprobe-freeze-binding-v1",
            "protocol_sha256": sha256(self.root / "protocol.json"),
            "freeze_sha256": sha256(path),
            "originalV6FreezeSha256": sha256(
                self.source_root / "registry/v6-freeze.json"),
            "assetPolicy": "five non-protocol identities exactly match the original v8.3 projection",
            "candidates": sorted(self.candidates()),
        })
        return path

    def run(self, domain: str, candidates: list[str] | None,
            workers: int, timeout: float) -> int:
        protocol_path, _ = self.protocol()
        completion = self.latest_complete(domain)
        manifest = Path(completion["manifest"])
        manifest_sha = completion["manifest_sha256"]
        require(sha256(manifest) == manifest_sha, "manifest bytes changed")
        selected = candidates or sorted(self.candidates())
        require(set(selected) <= set(self.candidates()), "unknown candidate")

        jobs = []
        input_domains = ([("validation", "validation.jsonl")]
                         if domain == "validation"
                         else [(name, name + ".jsonl") for name in DOMAINS])
        for candidate in selected:
            spec = self.fast_spec(candidate)
            files = spec["files"]
            for input_domain, filename in input_domains:
                stem = f"{candidate}-{input_domain}"
                output = self.reports / domain / f"{stem}.json"
                log = self.root / "logs" / domain / f"{stem}.log"
                retry = 1
                while log.exists():
                    retry += 1
                    log = self.root / "logs" / domain / f"{stem}.retry{retry}.log"
                work = self.root / "work" / domain / stem
                if output.exists():
                    print(stem, "exists", flush=True)
                    continue
                require(not work.exists() or not any(work.iterdir()),
                        f"nonempty stale work directory: {work}")
                work.mkdir(parents=True, exist_ok=True)
                output.parent.mkdir(parents=True, exist_ok=True)
                log.parent.mkdir(parents=True, exist_ok=True)
                argv = [
                    sys.executable, "-B", str(self.tools / "evaluate_v6.py"),
                    input_domain, str(manifest.parent / filename),
                    "--manifest", str(manifest), "--manifest-sha256", manifest_sha,
                    "--candidate", candidate,
                    "--binary", files["binary"], "--model", files["model"],
                    "--configuration", files["configuration"],
                    "--training-manifest", files["training_manifest"],
                    "--protocol", str(protocol_path),
                    "--initial-state", files["initial_state"],
                    "--workdir", str(work), "--output", str(output),
                    "--timeout", str(timeout), "--no-probes",
                ]
                launcher_argv = list(spec["argv"])
                if "--profile" not in launcher_argv:
                    launcher_argv += ["--profile", "fast"]
                for arg in launcher_argv:
                    argv.append(f"--adapter-arg={arg}")
                jobs.append((stem, argv, self.tools, log))

        # Keep execution sequential by default: each Rust process owns a state
        # directory, and concurrent transport runs previously contaminated
        # latency measurements.  `workers` is intentionally bounded to 1 here.
        require(workers == 1, "this evidence runner supports --workers 1 only")
        failed = []
        for stem, argv, cwd, log in jobs:
            started = time.monotonic()
            with log.open("xb") as stream:
                stream.write(("COMMAND " + " ".join(argv) + "\n").encode())
                stream.flush()
                proc = subprocess.run(argv, cwd=cwd, stdout=stream,
                                      stderr=subprocess.STDOUT, check=False)
            print(stem, proc.returncode,
                  f"{time.monotonic() - started:.1f}s", flush=True)
            if proc.returncode:
                failed.append(stem)
                break
        return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83-noprobe"))
    parser.add_argument("--source-root", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83"))
    parser.add_argument("--pack", type=Path,
                        default=Path("/Users/yunshu/Documents/GitHub/.rillml-v83/pack/RillML_1.9_Intelligence_Expansion_Pack_v8.3"))
    sub = parser.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init")
    init.add_argument("--original-protocol", type=Path)

    generate = sub.add_parser("generate")
    generate.add_argument("domain", choices=("validation", "holdout"))
    generate.add_argument("--attempt", type=int, default=1)

    freeze = sub.add_parser("freeze")

    run = sub.add_parser("run")
    run.add_argument("domain", choices=("validation", "holdout"))
    run.add_argument("--candidate", action="append")
    run.add_argument("--workers", type=int, default=1)
    run.add_argument("--timeout", type=float, default=30)

    verify = sub.add_parser("verify-reports")
    verify.add_argument("domain", choices=("validation", "holdout"))
    verify.add_argument("--candidate", action="append")

    args = parser.parse_args()
    track = NoProbeTrack(args.root, args.pack, args.source_root)

    if args.command == "init":
        original = args.original_protocol or args.source_root / "protocol.json"
        track.initialize(original)
        print(json.dumps({"protocolSha256": sha256(track.root / "protocol.json")}))
        return 0
    if args.command == "generate":
        print(json.dumps(track.generate(args.domain, args.attempt),
                         indent=2, sort_keys=True))
        return 0
    if args.command == "freeze":
        print(track.write_freeze())
        return 0
    if args.command == "run":
        return track.run(args.domain, args.candidate, args.workers, args.timeout)

    import importlib.util  # noqa: PLC0415
    summary_path = Path(__file__).with_name("rillml-v6-noprobe-summary.py")
    spec = importlib.util.spec_from_file_location(
        "rillml_v6_noprobe_summary", summary_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    result = module.verify_reports(track, args.domain, args.candidate)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
    return 0 if result["status"] == "PASS" else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, OSError, KeyError, TypeError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
