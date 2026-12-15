#!/usr/bin/env python3
"""Reproducible H10 training/evidence driver; never reads evaluation oracles.

The trainer performs all fitting and Core restore checks. This wrapper only
records argv, UTC timestamps, exit codes, logs and artifact digests, and later
aggregates reports emitted by the unmodified package evaluate_v6.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import zipfile


SEED_COUNT = 5
ASSET_KEYS = {
    "binary_sha256", "model_sha256", "configuration_sha256",
    "training_manifest_sha256", "protocol_sha256", "initial_state_sha256",
}
SHARED_ASSET_KEYS = ("binary_sha256", "configuration_sha256", "protocol_sha256")
HEX = set("0123456789abcdef")


class ValidationError(ValueError):
    """A comparison or evidence binding cannot be established."""


def utcnow() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    def no_duplicate_keys(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValidationError(f"duplicate JSON key {key!r} in {path}")
            result[key] = value
        return result

    try:
        return json.loads(path.read_text(encoding="utf-8"),
                         object_pairs_hook=no_duplicate_keys,
                         parse_constant=lambda value: (_ for _ in ()).throw(
                             ValidationError(f"non-finite JSON number {value} in {path}")))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValidationError(f"cannot read JSON {path}: {exc}") from exc


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def sha256_value(value: object, label: str) -> str:
    require(isinstance(value, str) and len(value) == 64 and set(value) <= HEX,
            f"{label} must be a lowercase SHA-256 digest")
    return value


def integer(value: object, label: str, minimum: int = 0) -> int:
    require(type(value) is int and value >= minimum,
            f"{label} must be an integer >= {minimum}")
    return value


def equal_number(actual: object, expected: object, label: str) -> None:
    require(type(actual) in (int, float) and math.isfinite(actual) and
            type(expected) in (int, float) and math.isfinite(expected) and
            actual == expected,
            f"{label} mismatch: {actual!r} != {expected!r}")


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def run_recorded(argv: list[str], cwd: Path, evidence: Path,
                 env: dict[str, str] | None = None) -> dict:
    if evidence.exists():
        raise SystemExit(f"evidence record already exists: {evidence}")
    evidence.mkdir(parents=True)
    started = utcnow()
    with (evidence / "stdout.log").open("xb") as out, \
         (evidence / "stderr.log").open("xb") as err:
        proc = subprocess.run(argv, cwd=cwd, stdout=out, stderr=err, env=env)
    record = {
        "schema": "rillml-command-evidence-v1",
        "argv": argv,
        "cwd": str(cwd),
        "startedAt": started,
        "endedAt": utcnow(),
        "exitCode": proc.returncode,
        "stdoutSha256": sha256(evidence / "stdout.log"),
        "stderrSha256": sha256(evidence / "stderr.log"),
    }
    write_json(evidence / "execution.json", record)
    return record


def dirty_patch_digest(value: dict, label: str) -> str | None:
    digests = []
    for key in ("sourceDirtyPatchSha256", "dirtyPatchSha256"):
        if key in value:
            digests.append(sha256_value(value[key], f"{label}.{key}"))
    require(len(set(digests)) <= 1,
            f"{label}: sourceDirtyPatchSha256 differs from dirtyPatchSha256")
    return digests[0] if digests else None


def source_identity(path: Path) -> dict:
    value = read_json(path)
    source_sha = value.get("sourceSha")
    require(isinstance(source_sha, str) and len(source_sha) == 40 and
            set(source_sha) <= HEX | set("ABCDEF"),
            "sourceSha must be a 40-hex git object id")
    require(value.get("head") == source_sha,
            f"sourceSha/head mismatch in {path}")
    dirty = value.get("sourceDirty")
    require(type(dirty) is bool, "sourceDirty must be a boolean")
    if "claimedCleanCommit" in value:
        require(value["claimedCleanCommit"] is (not dirty),
                "claimedCleanCommit contradicts sourceDirty")
    if dirty:
        dirty_patch_digest(value, str(path))
    else:
        require(value.get("claimedCleanCommit") is True,
                "clean source identity must explicitly set claimedCleanCommit=true")
        for key in ("sourceDirtyPatchSha256", "dirtyPatchSha256"):
            require(not value.get(key), f"clean source identity cannot carry {key}")
    return value


def train(args: argparse.Namespace) -> int:
    work = args.work.resolve()
    identity = source_identity(args.source_identity.resolve())
    model_dir = work / "rounds" / args.round / args.label / "model"
    evidence = work / "rounds" / args.round / args.label / "command"
    argv = [
        str(args.trainer.resolve()), "--output-dir", str(model_dir),
        "--label", f"{args.round}-{args.label}",
        "--source-sha", identity["sourceSha"],
        "--epochs", str(args.epochs), "--learning-rate", str(args.learning_rate),
        "--l2", str(args.l2), "--data-mode", args.data_mode,
    ]
    if identity["sourceDirty"]:
        argv.append("--source-dirty")
    if args.adagrad:
        argv.append("--adagrad")
    if args.huber_delta is not None:
        argv += ["--huber-delta", str(args.huber_delta)]
    if args.residual_heuristic:
        argv.append("--residual-heuristic")
    if args.validation:
        argv += ["--validation", str(args.validation.resolve())]
    for path in args.input:
        argv += ["--input", str(path.resolve())]
    if args.cold_start:
        argv.append("--cold-start")
    record = run_recorded(argv, args.cwd.resolve(), evidence)
    result = dict(record)
    result["sourceIdentity"] = identity
    result["modelDir"] = str(model_dir)
    if record["exitCode"] == 0:
        manifest_path = model_dir / "training-manifest.json"
        state_path = model_dir / "student-state.json"
        manifest = json.loads(manifest_path.read_text())
        actual_state = sha256(state_path)
        if manifest["stateSha256"] != actual_state:
            raise SystemExit("trainer state digest does not match manifest")
        result["trainingManifestSha256"] = sha256(manifest_path)
        result["stateSha256"] = actual_state
        result["learningUpdates"] = manifest["learningUpdates"]
        result["restore"] = manifest["restore"]
        result["validation"] = manifest.get("validation")
        stdout = (evidence / "stdout.log").read_text()
        try:
            reported = json.loads(stdout)
            if reported["stateSha256"] != actual_state:
                raise SystemExit("trainer stdout state digest mismatch")
        except json.JSONDecodeError as exc:
            raise SystemExit(f"trainer stdout is not the manifest JSON: {exc}") from exc
    write_json(work / "rounds" / args.round / args.label / "result.json", result)
    print(json.dumps({k: result.get(k) for k in (
        "exitCode", "trainingManifestSha256", "stateSha256",
        "learningUpdates", "validation")}, indent=2))
    return record["exitCode"]


def validate_seed_list(values: object, label: str) -> list[str]:
    require(isinstance(values, list) and len(values) == SEED_COUNT,
            f"{label} must contain exactly {SEED_COUNT} seeds")
    result = []
    for value in values:
        require(type(value) is int and 0 <= value < 2 ** 63,
                f"{label} contains a non-integer or out-of-range seed")
        result.append(str(value))
    require(len(set(result)) == SEED_COUNT, f"{label} contains duplicate seeds")
    return result


def preregistered_seeds(path: Path) -> list[str]:
    doc = read_json(path)
    declarations = []
    if "validationSeeds" in doc:
        declarations.append(("validationSeeds", doc["validationSeeds"]))
    if isinstance(doc.get("seed_domains"), dict) and "validation" in doc["seed_domains"]:
        declarations.append(("seed_domains.validation", doc["seed_domains"]["validation"]))
    if isinstance(doc.get("validation"), dict) and "seeds" in doc["validation"]:
        declarations.append(("validation.seeds", doc["validation"]["seeds"]))
    require(declarations,
            "preregistration has no explicit validationSeeds / seed_domains.validation / validation.seeds")
    expected = None
    for label, values in declarations:
        seeds = validate_seed_list(values, label)
        if expected is None:
            expected = seeds
        else:
            require(set(seeds) == set(expected),
                    f"conflicting seed declarations in preregistration: {label}")
    assert expected is not None
    return expected


def verify_validation_manifest(path: Path, expected_sha: str,
                               input_path: Path | None) -> tuple[list[str], dict]:
    actual_sha = sha256(path)
    require(actual_sha == expected_sha,
            f"Validation manifest bytes hash {actual_sha} != report {expected_sha}")
    doc = read_json(path)
    require(doc.get("schema") == "fresh-evaluation-v6" and
            doc.get("kind") == "validation",
            "Validation manifest schema/kind mismatch")
    domains = doc.get("seed_domains")
    require(isinstance(domains, dict) and set(domains) == {"validation"},
            "Validation manifest must contain only the validation seed domain")
    seeds = validate_seed_list(domains["validation"], "manifest seed_domains.validation")
    files = doc.get("files")
    require(isinstance(files, dict) and "validation.jsonl" in files,
            "Validation manifest lacks validation.jsonl file identity")
    entry = files["validation.jsonl"]
    require(isinstance(entry, dict), "validation.jsonl manifest entry must be an object")
    sha256_value(entry.get("sha256"), "validation.jsonl sha256")
    integer(entry.get("bytes"), "validation.jsonl bytes")
    integer(entry.get("rows"), "validation.jsonl rows", minimum=1)
    details = {
        "path": str(path.resolve()), "sha256": actual_sha,
        "rows": entry["rows"], "bytes": entry["bytes"],
        "inputSha256": entry["sha256"], "inputBytesVerified": False,
        "inputRowsVerified": False,
    }
    if input_path is not None:
        raw = input_path.read_bytes()
        require(len(raw) == entry["bytes"], "validation input byte count mismatch")
        require(hashlib.sha256(raw).hexdigest() == entry["sha256"],
                "validation input SHA-256 mismatch")
        rows = sum(1 for line in raw.splitlines() if line.strip())
        require(rows == entry["rows"],
                f"validation input row count {rows} != manifest {entry['rows']}")
        details.update(inputBytesVerified=True, inputRowsVerified=True,
                       inputPath=str(input_path.resolve()))
    return seeds, details


def finite_metric(row: dict, key: str, label: str) -> float:
    value = row.get(key)
    require(type(value) in (int, float) and math.isfinite(value),
            f"{label}.{key} must be finite")
    return value


def summarize_report(path: Path, expected_seeds: list[str] | None,
                     expected_manifest: str | None, expected_round: str | None) -> tuple[dict, dict]:
    doc = read_json(path)
    label = str(path)
    require(isinstance(doc, dict), f"{label}: report must be an object")
    require(doc.get("domain") == "validation",
            f"refusing non-validation report: {path} ({doc.get('domain')})")
    require(doc.get("allow_probes") is False,
            f"{path}: validation report must record allow_probes=false")
    require(isinstance(doc.get("qualification"), str) and doc["qualification"].strip(),
            f"{path}: validation report qualification is missing")
    candidate = doc.get("candidate")
    require(isinstance(candidate, str) and candidate.strip() and len(candidate) <= 128 and
            candidate not in (".", "..") and "/" not in candidate and "\\" not in candidate,
            f"{path}: candidate name is invalid")
    manifest = sha256_value(doc.get("manifest_sha256"), f"{path}: manifest_sha256")
    if expected_manifest is not None:
        require(manifest == expected_manifest,
                f"{path}: manifest {manifest} != comparison manifest {expected_manifest}")
    artifacts = doc.get("artifact_hashes")
    require(isinstance(artifacts, dict) and set(artifacts) == ASSET_KEYS,
            f"{path}: artifact_hashes must contain exactly the six frozen asset digests")
    for key in ASSET_KEYS:
        sha256_value(artifacts[key], f"{path}: {key}")
    reports = doc.get("report")
    require(isinstance(reports, dict), f"{path}: report must be an object")
    require(len(reports) == SEED_COUNT,
            f"{path}: expected {SEED_COUNT} seed reports, found {len(reports)}")
    seeds = []
    for seed in reports:
        require(isinstance(seed, str) and seed.isdigit() and str(int(seed)) == seed and
                0 <= int(seed) < 2 ** 63,
                f"{path}: invalid numeric seed key {seed!r}")
        seeds.append(seed)
    require(len(set(seeds)) == SEED_COUNT, f"{path}: duplicate seed identity")
    if expected_seeds is not None:
        missing = sorted(set(expected_seeds) - set(seeds), key=int)
        extra = sorted(set(seeds) - set(expected_seeds), key=int)
        require(not missing and not extra,
                f"{path}: seed identity mismatch; missing={missing}, extra={extra}")
    ordered = sorted(seeds, key=int)
    rows = []
    for seed in ordered:
        row = reports[seed]
        require(isinstance(row, dict), f"{path}: seed {seed} report must be an object")
        for key in ("scenes", "multi_count", "selected_count", "rejections",
                    "admission_violations", "sla_timeouts", "no_legal", "all_legal_negative"):
            integer(row.get(key), f"{path}: seed {seed}.{key}")
        scenes = row["scenes"]
        require(scenes > 0 and row["selected_count"] <= scenes and
                row["rejections"] <= scenes and row["multi_count"] <= scenes,
                f"{path}: seed {seed} count exceeds scenes")
        for key in ("mean_regret", "mean_utility", "coverage"):
            value = finite_metric(row, key, f"{path}: seed {seed}")
            require(value >= 0, f"{path}: seed {seed}.{key} must be non-negative")
        if row["multi_count"]:
            multi_regret = finite_metric(row, "multi_regret", f"{path}: seed {seed}")
            require(multi_regret >= 0,
                    f"{path}: seed {seed}.multi_regret must be non-negative")
        else:
            require(row.get("multi_regret") is None,
                    f"{path}: seed {seed} multi_regret must be null when multi_count=0")
        equal_number(row["coverage"], row["selected_count"] / scenes,
                     f"{path}: seed {seed} coverage")
        identity = row.get("identity_probe")
        require(isinstance(identity, dict), f"{path}: seed {seed} lacks identity_probe")
        integer(identity.get("changed"), f"{path}: seed {seed}.identity changed")
        integer(identity.get("invalid"), f"{path}: seed {seed}.identity invalid")
        integer(identity.get("scenes"), f"{path}: seed {seed}.identity scenes")
        require(identity["scenes"] == scenes,
                f"{path}: seed {seed} identity probe scene count mismatch")
        rows.append(row)

    scenes = sum(r["scenes"] for r in rows)
    multi = sum(r["multi_count"] for r in rows)
    selected = sum(r["selected_count"] for r in rows)
    summary = {
        "reportPath": str(path.resolve()),
        "reportSha256": sha256(path),
        "candidate": candidate,
        "round": doc.get("round") if doc.get("round") is not None else expected_round,
        "manifestSha256": manifest,
        "artifactHashes": artifacts,
        "seedCount": len(seeds),
        "seedSetSha256": hashlib.sha256("\n".join(ordered).encode()).hexdigest(),
        "scenes": scenes,
        "meanRegret": sum(r["scenes"] * r["mean_regret"] for r in rows) / scenes,
        "meanUtility": sum(r["scenes"] * r["mean_utility"] for r in rows) / scenes,
        "multiRegret": (sum(r["multi_count"] * (r["multi_regret"] if r["multi_count"] else 0.0)
                            for r in rows) / multi) if multi else None,
        "multiCount": multi,
        "coverage": selected / scenes,
        "selectedCount": selected,
        "rejections": sum(r["rejections"] for r in rows),
        "admissionViolations": sum(r["admission_violations"] for r in rows),
        "slaTimeouts": sum(r["sla_timeouts"] for r in rows),
        "noLegal": sum(r["no_legal"] for r in rows),
        "allLegalNegative": sum(r["all_legal_negative"] for r in rows),
        "identityProbeChanged": sum(r["identity_probe"]["changed"] for r in rows),
        "identityProbeInvalid": sum(r["identity_probe"]["invalid"] for r in rows),
        "bySeed": {f"seed-{index}": {
            "meanRegret": r["mean_regret"],
            "multiRegret": r["multi_regret"],
            "coverage": r["coverage"],
            "admissionViolations": r["admission_violations"],
            "rejections": r["rejections"],
            "slaTimeouts": r["sla_timeouts"],
        } for index, r in enumerate(rows, 1)},
        "qualification": doc.get("qualification"),
    }
    context = {"path": path, "candidate": candidate, "round": summary["round"],
               "manifest": manifest, "artifacts": artifacts, "seeds": ordered,
               "reportSha256": summary["reportSha256"]}
    return summary, context


def aggregate(args: argparse.Namespace) -> int:
    """Aggregate exact evaluator fields without recomputing route policy."""
    report_path = args.report.resolve()
    files = sorted(report_path.glob("*.json")) if report_path.is_dir() else [report_path]
    require(files, "no JSON validation reports found")
    prereg_seeds = (preregistered_seeds(args.preregistration.resolve())
                    if args.preregistration else None)
    expected_seeds = prereg_seeds
    expected_manifest = None
    if args.manifest_sha256:
        expected_manifest = sha256_value(args.manifest_sha256, "--manifest-sha256")
    manifest_details = None
    require(args.input is None or args.manifest is not None,
            "--input requires --manifest and --manifest-sha256")
    if args.manifest:
        require(expected_manifest is not None,
                "--manifest requires --manifest-sha256 so report and bytes can be bound")
        manifest_seeds, manifest_details = verify_validation_manifest(
            args.manifest.resolve(), expected_manifest,
            args.input.resolve() if args.input else None)
        if prereg_seeds is not None:
            require(set(manifest_seeds) == set(prereg_seeds),
                    "preregistered seed identity differs from Validation manifest")
        expected_seeds = manifest_seeds

    candidates = {}
    seen_paths = set()
    comparison_manifest = expected_manifest
    comparison_seed_digest = None
    comparison_round = args.round
    round_binding_required = args.round is not None
    comparison_scene_shape = None
    shared = {}
    skipped_references = []
    for path in files:
        require(path.resolve() not in seen_paths, f"report listed twice: {path}")
        seen_paths.add(path.resolve())
        doc = read_json(path)
        if doc.get("kind") == "evaluator_reference_not_rust_candidate":
            skipped_references.append(str(path.resolve()))
            continue
        summary, context = summarize_report(
            path, expected_seeds, comparison_manifest, args.round)
        name = summary["candidate"]
        require(name not in candidates,
                f"duplicate candidate {name!r}: {candidates.get(name, {}).get('reportPath')} and {path}")
        if comparison_manifest is None:
            comparison_manifest = summary["manifestSha256"]
        if comparison_seed_digest is None:
            comparison_seed_digest = summary["seedSetSha256"]
        require(summary["seedSetSha256"] == comparison_seed_digest,
                f"{path}: seed identity differs from another candidate")
        for key in SHARED_ASSET_KEYS:
            if key not in shared:
                shared[key] = summary["artifactHashes"][key]
            require(summary["artifactHashes"][key] == shared[key],
                    f"{path}: shared {key} differs across comparison candidates")
        round_name = summary["round"]
        if round_name is not None:
            round_binding_required = True
        if comparison_round is None:
            comparison_round = round_name
        elif round_name is not None:
            require(isinstance(round_name, str) and round_name and
                    round_name == comparison_round,
                    f"{path}: round {round_name!r} mixed with {comparison_round!r}")
        if round_binding_required:
            require(round_name == comparison_round,
                    f"{path}: missing explicit training round binding")
        scene_shape = [(key, row["scenes"], row["multi_count"])
                       for key, row in zip(context["seeds"],
                                           [doc["report"][s] for s in context["seeds"]])]
        if comparison_scene_shape is None:
            comparison_scene_shape = scene_shape
        else:
            require(scene_shape == comparison_scene_shape,
                    f"{path}: per-seed scene/multi-action denominators differ across candidates")
        if manifest_details is not None:
            require(summary["scenes"] == manifest_details["rows"],
                    f"{path}: scene total {summary['scenes']} != Validation manifest rows {manifest_details['rows']}")
        candidates[name] = summary

    require(candidates, "no learned-candidate validation reports found")
    round_verified = round_binding_required and comparison_round is not None and all(
        c["round"] == comparison_round for c in candidates.values())
    unverified = []
    if prereg_seeds is None:
        unverified.append("preRegisteredSeedIdentity (no --preregistration supplied)")
    if manifest_details is None:
        unverified.append("validationManifestBytes (no --manifest and --manifest-sha256)")
    if args.input is None:
        unverified.append("validationInputBytesAndRows (no --input)")
    if not round_verified:
        unverified.append("singleTrainingRound (no --round or report round binding)")
    unverified.extend([
        "trainingInputsAndBudget (use verify-comparison evidence index)",
        "trainingManifestModelPackAndActualAssetBytes (use verify-comparison evidence index)",
        "sourceShaDirtyPatchAgainstGitAndSnapshot (recorded fields only unless separately reverified)",
    ])
    output = {
        "schema": "rillml-validation-aggregate-v2",
        "candidates": candidates,
        "comparison": {
            "round": comparison_round,
            "manifestSha256": comparison_manifest,
            "seedSetSha256": comparison_seed_digest,
            "seedCount": SEED_COUNT,
            "sharedArtifactHashes": shared,
            "preRegisteredSeedIdentityVerified": prereg_seeds is not None,
            "manifestSeedIdentityVerified": manifest_details is not None,
            "singleRoundVerified": round_verified,
            "referenceReportsSkipped": skipped_references,
        },
        "validationManifest": manifest_details,
        "verification": {
            "reportConsistency": "PASS",
            "unverified": unverified,
        },
        "note": "weighted directly from unmodified evaluate_v6.py per-seed output; no oracle access; PASS here is report consistency only unless listed checks are verified",
    }
    if args.output.exists():
        raise ValidationError(f"output exists: {args.output}")
    write_json(args.output, output)
    print(json.dumps(output, indent=2))
    return 0


def evidence_path(index_path: Path, value: object, label: str) -> Path:
    require(isinstance(value, str) and value, f"{label} path must be a non-empty string")
    path = Path(value)
    return (path if path.is_absolute() else index_path.parent / path).resolve()


def hash_equals(path: Path, expected: str, label: str) -> str:
    actual = sha256(path)
    require(actual == expected, f"{label} SHA-256 mismatch: {actual} != {expected}")
    return actual


def read_training_inputs(paths: list[Path], declared: list, label: str) -> list[dict]:
    require(isinstance(declared, list) and len(paths) == len(declared),
            f"{label}: supplied input count/order must match the training manifest")
    verified = []
    for index, (path, item) in enumerate(zip(paths, declared), 1):
        require(isinstance(item, dict), f"{label}: input entry must be an object")
        expected_digest = sha256_value(item.get("sha256"), f"{label}: input sha256")
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        require(digest == expected_digest,
                f"{label}: input {index} bytes/order mismatch at {path} ({digest})")
        rows = [line for line in raw.splitlines() if line.strip()]
        values = []
        for line_number, line in enumerate(rows, 1):
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValidationError(f"{label}: malformed JSON input {path}:{line_number}: {exc}") from exc
            require(isinstance(value, dict), f"{label}: input row must be an object")
            values.append(value)
        count = len(rows)
        integer(item.get("rows"), f"{label}: input rows")
        integer(item.get("records"), f"{label}: input records")
        integer(item.get("bytes"), f"{label}: input bytes")
        require(item["rows"] == item["records"] == count,
                f"{label}: {path} row/record count != actual {count}")
        require(item["bytes"] == len(raw), f"{label}: {path} byte count mismatch")
        sources = item.get("sources")
        require(isinstance(sources, dict), f"{label}: input sources must be an object")
        actual_sources = {}
        weight_sum = 0.0
        for value in values:
            source = value.get("source")
            require(isinstance(source, str), f"{label}: input row lacks source")
            actual_sources[source] = actual_sources.get(source, 0) + 1
            weight = value.get("weight")
            require(type(weight) in (int, float) and math.isfinite(weight) and weight >= 0,
                    f"{label}: input row has invalid weight")
            weight_sum += weight
        require(actual_sources == sources,
                f"{label}: {path} source row counts differ from training manifest")
        if "weightSum" in item:
            equal_number(item["weightSum"], weight_sum, f"{label}: {path} weightSum")
        verified.append({"path": str(path), "sha256": digest, "bytes": len(raw),
                         "rows": count, "weightSum": weight_sum})
    return verified


def verify_model_pack(path: Path, artifacts: dict, training_manifest_sha: str,
                      configuration_sha: str, state_sha: str, label: str) -> dict:
    hash_equals(path, artifacts["model_sha256"], f"{label} model pack")
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        require("manifest.json" in names and "learner-state.json" in names and
                "checksums.json" in names, f"{label}: incomplete preview model pack")
        model = json.loads(archive.read("manifest.json"))
        checksums = json.loads(archive.read("checksums.json"))
        state_bytes = archive.read("learner-state.json")
        manifest_bytes = archive.read("manifest.json")
    require(model.get("trainingManifestSha256") == training_manifest_sha,
            f"{label}: model pack trainingManifestSha256 mismatch")
    require(model.get("configurationSha256") == configuration_sha,
            f"{label}: model pack configurationSha256 mismatch")
    require(model.get("modelStateSha256") == state_sha,
            f"{label}: model pack modelStateSha256 mismatch")
    require(hashlib.sha256(state_bytes).hexdigest() == state_sha,
            f"{label}: packed learner state bytes mismatch")
    files = checksums.get("files")
    require(isinstance(files, dict), f"{label}: pack checksums.files missing")
    require(files.get("learner-state.json") == state_sha,
            f"{label}: pack checksums learner-state mismatch")
    require(files.get("manifest.json") == hashlib.sha256(manifest_bytes).hexdigest(),
            f"{label}: pack checksums manifest mismatch")
    return {"sha256": artifacts["model_sha256"], "modelStateSha256": state_sha,
            "modelIdentity": f"{model.get('id')}:{model.get('version')}",
            "featureCount": model.get("featureCount"),
            "featureSchemaHash": model.get("featureSchemaHash")}


def verify_comparison(args: argparse.Namespace) -> int:
    index_path = args.index.resolve()
    index = read_json(index_path)
    require(index.get("schema") == "rillml-validation-evidence-index-v1",
            "evidence index schema mismatch")
    round_name = index.get("round")
    require(isinstance(round_name, str) and round_name, "evidence index round is required")
    manifest_sha = sha256_value(index.get("manifestSha256"), "index manifestSha256")
    prereg_path = (evidence_path(index_path, index["preregistration"], "preregistration")
                   if "preregistration" in index else args.preregistration)
    prereg_seeds = preregistered_seeds(prereg_path) if prereg_path else None
    require(prereg_seeds is not None, "preregistration with explicit seeds is required")
    require("validationManifest" in index and "validationInput" in index,
            "validationManifest and validationInput bytes are required for complete verification")
    manifest_details = None
    manifest_path = evidence_path(index_path, index["validationManifest"], "validationManifest")
    input_path = evidence_path(index_path, index["validationInput"], "validationInput")
    expected_seeds, manifest_details = verify_validation_manifest(
        manifest_path, manifest_sha, input_path)
    require(set(expected_seeds) == set(prereg_seeds),
            "preregistered seeds differ from Validation manifest")
    require("frozenCandidates" in index,
            "frozenCandidates mapping is required to bind each round/candidate identity")
    frozen_path = evidence_path(index_path, index["frozenCandidates"], "frozenCandidates")
    frozen_doc = read_json(frozen_path)
    require(frozen_doc.get("schema") == "rillml-validation-candidate-freeze-v1" and
            isinstance(frozen_doc.get("candidates"), dict),
            "frozenCandidates schema/candidates invalid")
    require(frozen_doc.get("manifestSha256") == manifest_sha,
            "frozen candidate mapping belongs to a different Validation manifest")
    freeze_round = index.get("freezeRound", round_name)
    require(isinstance(freeze_round, str) and freeze_round,
            "freezeRound must be a non-empty string when supplied")

    shared_binary = evidence_path(index_path, index["binary"], "binary")
    shared_protocol = evidence_path(index_path, index["protocol"], "protocol")
    source_identity_path = (evidence_path(index_path, index["sourceIdentity"], "sourceIdentity")
                            if "sourceIdentity" in index else None)
    shared_identity = source_identity(source_identity_path) if source_identity_path else None
    comparison_identity = None
    candidates_doc = index.get("candidates")
    require(isinstance(candidates_doc, dict) and len(candidates_doc) >= 2,
            "evidence index must contain at least two named comparison candidates")
    require(set(candidates_doc) == set(args.candidate) if args.candidate else True,
            "--candidate selection must exactly match index candidate names")

    candidates = {}
    budgets = {}
    input_signatures = []
    input_totals = []
    shared_assets = {}
    seed_digest = None
    scene_shape = None
    for name, evidence in sorted(candidates_doc.items()):
        require(isinstance(name, str) and name, "candidate index name invalid")
        require(isinstance(evidence, dict), f"{name}: evidence entry must be object")
        require(evidence.get("round", round_name) == round_name,
                f"{name}: training round differs from comparison round")
        require("reportSha256" in evidence,
                f"{name}: reportSha256 is required to pin the exact evaluated report")
        report_path = evidence_path(index_path, evidence["report"], f"{name} report")
        hash_equals(report_path, sha256_value(evidence["reportSha256"],
                                              f"{name} reportSha256"), f"{name} report")
        report_doc = read_json(report_path)
        summary, context = summarize_report(
            report_path, expected_seeds, manifest_sha, round_name)
        require(summary["scenes"] == manifest_details["rows"],
                f"{name}: scene total != Validation manifest rows")
        require(summary["candidate"] == name,
                f"{name}: index name differs from report candidate {summary['candidate']!r}")
        require(summary["admissionViolations"] == 0 and
                summary["identityProbeChanged"] == 0 and
                summary["identityProbeInvalid"] == 0 and
                summary["slaTimeouts"] == 0,
                f"{name}: candidate has admission/identity/SLA qualification failure")
        if seed_digest is None:
            seed_digest = summary["seedSetSha256"]
        require(summary["seedSetSha256"] == seed_digest,
                f"{name}: seed identity differs across comparison")
        current_shape = [(seed, report_doc["report"][seed]["scenes"],
                          report_doc["report"][seed]["multi_count"])
                         for seed in context["seeds"]]
        if scene_shape is None:
            scene_shape = current_shape
        else:
            require(current_shape == scene_shape,
                    f"{name}: per-seed scene/multi-action denominators differ")
        for key in SHARED_ASSET_KEYS:
            if key not in shared_assets:
                shared_assets[key] = summary["artifactHashes"][key]
            require(summary["artifactHashes"][key] == shared_assets[key],
                    f"{name}: shared {key} differs across comparison")
        frozen_key = f"{freeze_round}:{name}"
        frozen_assets = frozen_doc["candidates"].get(frozen_key)
        require(isinstance(frozen_assets, dict) and set(frozen_assets) == ASSET_KEYS,
                f"{name}: no complete frozen identity for {frozen_key}")
        for key in ASSET_KEYS:
            sha256_value(frozen_assets[key], f"{frozen_key}: {key}")
            require(summary["artifactHashes"][key] == frozen_assets[key],
                    f"{name}: {key} differs from frozen identity {frozen_key}")

        binary_path = (evidence_path(index_path, evidence["binary"], f"{name} binary")
                       if "binary" in evidence else shared_binary)
        protocol_path = (evidence_path(index_path, evidence["protocol"], f"{name} protocol")
                         if "protocol" in evidence else shared_protocol)
        hash_equals(binary_path, summary["artifactHashes"]["binary_sha256"], f"{name} binary")
        hash_equals(protocol_path, summary["artifactHashes"]["protocol_sha256"], f"{name} protocol")
        protocol = read_json(protocol_path)
        require(protocol.get("domain") == "validation" and
                protocol.get("allow_probes") is False,
                f"{name}: protocol is not no-probe validation")

        tm_path = evidence_path(index_path, evidence["trainingManifest"], f"{name} trainingManifest")
        tm_sha = hash_equals(tm_path, summary["artifactHashes"]["training_manifest_sha256"],
                             f"{name} training manifest")
        tm = read_json(tm_path)
        require(tm.get("schema") == "rillml-training-manifest-v1",
                f"{name}: training manifest schema mismatch")
        require(tm.get("label") == f"{round_name}-{name}",
                f"{name}: training label {tm.get('label')!r} does not bind round/candidate")
        config_path = evidence_path(index_path, evidence["configuration"], f"{name} configuration")
        config_sha = hash_equals(config_path, summary["artifactHashes"]["configuration_sha256"],
                                 f"{name} configuration")
        config = read_json(config_path)
        initial_path = evidence_path(index_path, evidence["initialEvidence"],
                                      f"{name} initialEvidence")
        initial_sha = hash_equals(initial_path, summary["artifactHashes"]["initial_state_sha256"],
                                  f"{name} initial evidence")
        initial = read_json(initial_path)
        require(initial.get("learning_updates") == tm.get("learningUpdates"),
                f"{name}: initial evidence learning_updates != training manifest")

        state_path = evidence_path(index_path, evidence["studentState"], f"{name} studentState")
        state_sha = sha256_value(tm.get("stateSha256"), f"{name} stateSha256")
        hash_equals(state_path, state_sha, f"{name} student state")
        restore = tm.get("restore")
        require(isinstance(restore, dict) and restore.get("validated") is True and
                restore.get("semanticallyIdentical") is True and
                restore.get("stateSha256") == state_sha and
                restore.get("learningUpdates") == tm.get("learningUpdates"),
                f"{name}: training restore evidence invalid")
        pack_path = evidence_path(index_path, evidence["modelPack"], f"{name} modelPack")
        pack = verify_model_pack(pack_path, summary["artifactHashes"], tm_sha,
                                 config_sha, state_sha, name)
        if "modelManifest" in evidence:
            model_manifest_path = evidence_path(index_path, evidence["modelManifest"],
                                                f"{name} modelManifest")
            model_manifest = read_json(model_manifest_path)
            with zipfile.ZipFile(pack_path) as archive:
                require(model_manifest == json.loads(archive.read("manifest.json")),
                        f"{name}: external model manifest differs from packed manifest")
        require(config.get("featureCount") == tm.get("featureCount") and
                config.get("residualHeuristic") == tm.get("optimizer", {}).get("residualHeuristic"),
                f"{name}: configuration feature/residual settings differ from training manifest")
        require(initial.get("model_identity") == pack["modelIdentity"],
                f"{name}: initial evidence model identity differs from model pack")

        result_path = evidence_path(index_path, evidence["result"], f"{name} result")
        result = read_json(result_path)
        integer(result.get("exitCode"), f"{name} result exitCode")
        require(result["exitCode"] == 0, f"{name}: training command did not exit 0")
        require("commandEvidence" in evidence,
                f"{name}: commandEvidence execution.json is required")
        execution_path = evidence_path(index_path, evidence["commandEvidence"],
                                       f"{name} commandEvidence")
        execution = read_json(execution_path)
        require(execution.get("schema") == "rillml-command-evidence-v1" and
                execution.get("exitCode") == result["exitCode"],
                f"{name}: command execution record/exitCode mismatch")
        command_dir = execution_path.parent
        for stream in ("stdout", "stderr"):
            log_path = command_dir / f"{stream}.log"
            hash_equals(log_path, sha256_value(execution.get(f"{stream}Sha256"),
                                                f"{name} {stream}Sha256"),
                        f"{name} command {stream}")
        require(result.get("trainingManifestSha256") == tm_sha,
                f"{name}: result trainingManifestSha256 mismatch")
        require(result.get("stateSha256") == state_sha and
                result.get("learningUpdates") == tm.get("learningUpdates"),
                f"{name}: result state/update count mismatch")
        result_restore = result.get("restore")
        require(isinstance(result_restore, dict) and
                result_restore.get("stateSha256") == state_sha and
                result_restore.get("validated") is True and
                result_restore.get("semanticallyIdentical") is True,
                f"{name}: result restore evidence mismatch")

        identity_path = (evidence_path(index_path, evidence["sourceIdentity"],
                                       f"{name} sourceIdentity")
                         if "sourceIdentity" in evidence else source_identity_path)
        require(identity_path is not None,
                f"{name}: sourceIdentity is required at index or candidate level")
        identity = source_identity(identity_path)
        recorded_identity = result.get("sourceIdentity")
        require(isinstance(recorded_identity, dict), f"{name}: result sourceIdentity missing")
        require(recorded_identity.get("sourceSha") == tm.get("sourceSha") and
                recorded_identity.get("sourceDirty") == tm.get("sourceDirty"),
                f"{name}: result/training source identity mismatch")
        require(type(tm.get("sourceDirty")) is bool, f"{name}: sourceDirty must be boolean")
        require(recorded_identity.get("head") in (None, tm.get("sourceSha")),
                f"{name}: result source HEAD differs from sourceSha")
        recorded_patch = dirty_patch_digest(recorded_identity, f"{name} result sourceIdentity")
        recorded_clean = recorded_identity.get("claimedCleanCommit")
        identity_patch = dirty_patch_digest(identity, f"{name} sourceIdentity")
        if tm["sourceDirty"]:
            require(recorded_clean is not True,
                    f"{name}: result claims a clean commit for dirty source")
            require(identity_patch == recorded_patch,
                    f"{name}: source/result dirty patch identity differs")
        else:
            require(recorded_clean is True and recorded_patch is None,
                    f"{name}: clean result must claim clean=true and carry no dirty patch")
        identity_key = (tm["sourceSha"], tm["sourceDirty"], identity_patch)
        if comparison_identity is None:
            comparison_identity = identity_key
        else:
            require(identity_key == comparison_identity,
                    f"{name}: source SHA/dirty patch differs across same-round candidates")
        require(identity["sourceSha"] == tm.get("sourceSha"),
                f"{name}: source SHA differs from training manifest")
        require(identity["sourceDirty"] == tm.get("sourceDirty"),
                f"{name}: sourceDirty differs from training manifest")
        if recorded_patch is not None:
            require(identity_patch == recorded_patch,
                    f"{name}: result dirty patch is absent from or differs through source identity")

        epochs = integer(tm.get("epochs"), f"{name} epochs", minimum=1)
        updates = integer(tm.get("learningUpdates"), f"{name} learningUpdates")
        initial_updates = integer(tm.get("initialLearningUpdates"),
                                  f"{name} initialLearningUpdates")
        totals = tm.get("inputTotals")
        require(isinstance(totals, dict), f"{name}: inputTotals missing")
        input_paths = [evidence_path(index_path, p, f"{name} input")
                       for p in evidence.get("inputs", [])]
        input_rows = 0
        input_bytes = 0
        verified_inputs = []
        if tm.get("coldStart") is True:
            require(not input_paths and updates == initial_updates,
                    f"{name}: cold-start candidate cannot supply inputs or updates")
        else:
            verified_inputs = read_training_inputs(input_paths, tm.get("inputs"), name)
            input_rows = sum(item["rows"] for item in verified_inputs)
            input_bytes = sum(item["bytes"] for item in verified_inputs)
            require(totals.get("rows") == input_rows and
                    totals.get("records") == input_rows and
                    totals.get("bytes") == input_bytes,
                    f"{name}: input totals differ from actual input bytes/rows")
            expected_updates = initial_updates + epochs * input_rows
            require(totals.get("sampleUpdates") == epochs * input_rows and
                    updates == expected_updates,
                    f"{name}: learning updates != initial + epochs * rows")
        for key in ("rows", "records", "bytes", "sampleUpdates"):
            integer(totals.get(key), f"{name} inputTotals.{key}")
        require(totals.get("epochs") == epochs, f"{name}: inputTotals.epochs mismatch")
        optimizer = tm.get("optimizer")
        require(isinstance(optimizer, dict), f"{name}: optimizer missing")
        parameters = tm.get("parameters")
        require(isinstance(parameters, dict), f"{name}: parameters missing")
        for key in ("learningRate", "l2", "huberDelta", "adagrad", "residualHeuristic"):
            require(key in optimizer, f"{name}: optimizer.{key} missing")
            require(parameters.get(key) == optimizer[key],
                    f"{name}: parameters.{key} differs from optimizer")
        require(parameters.get("epochs") == epochs, f"{name}: parameters.epochs mismatch")
        budget = {"epochs": epochs, "initialLearningUpdates": initial_updates,
                  **{key: optimizer[key] for key in
                     ("learningRate", "l2", "huberDelta", "adagrad", "residualHeuristic")}}
        budget_key = json.dumps(budget, sort_keys=True, allow_nan=False)
        if budgets:
            require(budget_key in budgets, f"{name}: training budget differs from another candidate")
        budgets[budget_key] = name
        input_signatures.append(verified_inputs)
        input_totals.append({"candidate": name, "rows": input_rows,
                             "bytes": input_bytes, "learningUpdates": updates,
                             "inputs": len(input_paths)})
        candidates[name] = summary

    equal_sample_budget = len({(item["rows"], item["learningUpdates"])
                               for item in input_totals}) == 1
    equal_input_shape = len({json.dumps(
        [(item["rows"], item["weightSum"]) for item in rows],
        sort_keys=True) for rows in input_signatures}) == 1
    identical_input_bytes = len({json.dumps(
        [item["sha256"] for item in rows]) for rows in input_signatures}) == 1
    comparison_kind = index.get("comparisonKind", "budgeted-comparison")
    require(comparison_kind in ("budgeted-comparison", "equal-budget-pair", "ablation"),
            "comparisonKind must be budgeted-comparison, equal-budget-pair or ablation")
    if args.require_equal_sample_budget or comparison_kind == "equal-budget-pair":
        require(equal_sample_budget and equal_input_shape,
                "equal-budget comparison requires equal ordered input rows/weights and updates")
    if args.require_identical_input_bytes:
        require(identical_input_bytes,
                "candidate input byte identities differ")
    output = {
        "schema": "rillml-validation-comparison-verification-v1",
        "result": "PASS_RECORDED_REPORT_TRAINING_INPUT_AND_ASSET_BYTES",
        "round": round_name,
        "manifestSha256": manifest_sha,
        "seedSetSha256": seed_digest,
        "sharedArtifactHashes": shared_assets,
        "validationManifest": manifest_details,
        "sourceIdentityIndependentlyCheckedAgainstGit": False,
        "candidates": candidates,
        "training": input_totals,
        "comparisonKind": comparison_kind,
        "equalSampleAndUpdateBudget": equal_sample_budget,
        "equalOrderedInputRowsAndWeights": equal_input_shape,
        "identicalInputBytes": identical_input_bytes,
        "preRegistrationBeforeValidationGenerationIndependentlyEstablished": False,
        "note": "Verifies supplied evidence bytes and cross-document arithmetic. Does not execute Rust learner, validate signatures, prove pre-registration timing, regenerate private Validation data, or prove dirty source equivalence to a Git patch.",
    }
    if args.output.exists():
        raise ValidationError(f"output exists: {args.output}")
    write_json(args.output, output)
    print(json.dumps({"result": output["result"], "candidates": sorted(candidates),
                      "output": str(args.output)}, indent=2))
    return 0


def main() -> int:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--work", type=Path, required=True)
    t.add_argument("--trainer", type=Path, required=True)
    t.add_argument("--source-identity", type=Path, required=True)
    t.add_argument("--cwd", type=Path, required=True)
    t.add_argument("--round", required=True)
    t.add_argument("--label", required=True)
    t.add_argument("--input", type=Path, action="append", default=[])
    t.add_argument("--validation", type=Path)
    t.add_argument("--cold-start", action="store_true")
    t.add_argument("--epochs", type=int, default=1)
    t.add_argument("--learning-rate", type=float, default=0.05)
    t.add_argument("--l2", type=float, default=0.0)
    t.add_argument("--huber-delta", type=float)
    t.add_argument("--adagrad", action="store_true")
    t.add_argument("--residual-heuristic", action="store_true")
    t.add_argument("--data-mode", default="auto", choices=["auto", "routing", "math-control"])
    t.set_defaults(func=train)
    a = sub.add_parser("aggregate")
    a.add_argument("--report", type=Path, required=True)
    a.add_argument("--output", type=Path, required=True)
    a.add_argument("--preregistration", type=Path)
    a.add_argument("--manifest", type=Path)
    a.add_argument("--manifest-sha256")
    a.add_argument("--input", type=Path)
    a.add_argument("--round")
    a.set_defaults(func=aggregate)
    v = sub.add_parser("verify-comparison")
    v.add_argument("--index", type=Path, required=True)
    v.add_argument("--output", type=Path, required=True)
    v.add_argument("--preregistration", type=Path)
    v.add_argument("--candidate", action="append")
    v.add_argument("--require-equal-sample-budget", action="store_true")
    v.add_argument("--require-identical-input-bytes", action="store_true")
    v.set_defaults(func=verify_comparison)
    args = p.parse_args()
    try:
        return args.func(args)
    except (ValidationError, OSError, zipfile.BadZipFile, KeyError, TypeError,
            ValueError) as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
