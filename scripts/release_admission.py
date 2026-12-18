#!/usr/bin/env python3
"""Pure-Python release admission gate for the ``CI / Release`` pipeline.

The ``release-admission`` job runs at the root of the release tree on every
``workflow_dispatch`` (manual dispatch included), so the pipeline itself is the
final authority — it does not rely on ``auto-release.yml`` (which a human can
bypass by dispatching ``workflow_dispatch`` directly).

It enforces, for the exact tag commit SHA (never "latest success"):

* a successful ``CI / Release`` push run on that SHA;
* a successful ``Security audit`` run on that SHA;
* a successful ``Cross-Platform Verification`` run on that SHA whenever the
  commit touched cross-platform-relevant paths (Cargo/source/crates/scripts/
  workflows/release config). Only a genuinely docs-only commit may admit a
  missing Cross-Platform run;
* no *successful* Release run already exists for the tag (successful release
  assets are immutable — a re-dispatch must never mutate them);
* no *active* Release run is already in flight for the tag (avoid racing a
  concurrent release).

Any gate that is missing, queued, in_progress, failed, cancelled or timed out
where success is required is a HARD FAIL for the admission, which fails the job
and therefore blocks the whole release tree.

The decision logic is a pure function so ``scripts/tests/test_release_admission.py``
can cover every branch without mocking GitHub; the ``main()`` wrapper only
gathers the observable facts through ``gh``.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Optional

# Path prefixes that make a commit "cross-platform-relevant". This is the union
# of the Cross-Platform workflow push trigger (cross-platform.yml) and the
# release-trigger set; any of these changing while the Cross-Platform run
# is missing is a HARD FAIL, never a guessed "doc-only".
CROSS_PLATFORM_RELEVANT_PREFIXES = (
    "Cargo.toml",
    "Cargo.lock",
    "src/",
    "crates/",
    "handlers/",
    "models/",
    "scripts/",
    "smoke-test/",
    "Dockerfile",
    ".github/workflows/",
    "release-plan.toml",
)


@dataclass(frozen=True)
class AdmissionDecision:
    """Whether a release for the tag is admitted, and why."""

    admitted: bool
    reasons: list[str] = field(default_factory=list)


def classify_cross_platform_relevance(changed_files: list[str]) -> bool:
    """Return True if any changed file is cross-platform relevant."""
    for path in changed_files:
        for prefix in CROSS_PLATFORM_RELEVANT_PREFIXES:
            if path == prefix or path.startswith(prefix):
                return True
    return False


# A gate status is "success" only when a completed+success run exists for the
# exact SHA; "missing" when no run exists at all; "failed" when only failed /
# cancelled / timed_out runs exist; "in_progress" when a queued/in_progress run
# exists but nothing has completed yet (success or failure).
def is_main_push_run(run: dict, tag_sha: str) -> bool:
    """Accept only an actual main-branch push at the exact release SHA."""
    return (
        run.get("event") == "push"
        and run.get("headBranch") == "main"
        and run.get("headSha") == tag_sha
    )


def _aggregate_run_status(runs: list[dict]) -> str:
    """Return the gate status of the most recent run for the SHA.

    "Any success" was too wide: an older green run masked a newer failed or
    cancelled retry on the same commit. The latest run wins, so a re-run that
    fails re-blocks the release until it passes again.
    """
    if not runs:
        return "missing"
    ordered = sorted(
        runs,
        key=lambda run: (
            str(run.get("createdAt") or ""),
            int(run.get("databaseId") or 0),
        ),
        reverse=True,
    )
    latest = ordered[0]
    if latest.get("status") != "completed":
        return "in_progress"
    return "success" if latest.get("conclusion") == "success" else "failed"


def evaluate_admission(
    *,
    tag_sha: str,
    ci_status: str,
    cross_status: str,
    cross_relevant: bool,
    security_status: str,
    has_successful_release: bool,
    has_active_release: bool,
    has_successful_publish_attempt: bool = False,
) -> AdmissionDecision:
    """Apply the admission policy and return the resulting decision."""
    reasons: list[str] = []

    if has_successful_release or has_successful_publish_attempt:
        reasons.append(
            "a successful Release/PUBLISH attempt already exists for this tag; "
            "successful release assets are immutable and must not be mutated — "
            "a partial-failure retry requires a new controlled dispatch"
        )
    if has_active_release:
        reasons.append(
            "a Release run is already active for this tag; refusing to run a "
            "concurrent release"
        )

    # Same-SHA push CI gate.
    if ci_status != "success":
        reasons.append(
            f"CI / Release push gate on {tag_sha} is {ci_status} (must be completed+success)"
        )

    # Same-SHA Security audit gate.
    if security_status != "success":
        reasons.append(
            f"Security audit gate on {tag_sha} is {security_status} (must be completed+success)"
        )

    # Cross-Platform Verification gate. A missing run is only tolerated for a
    # genuinely docs-only commit; never guessed.
    if cross_relevant:
        if cross_status != "success":
            reasons.append(
                f"Cross-Platform Verification gate on {tag_sha} is {cross_status} "
                "(must be completed+success; the commit touched cross-platform-relevant paths)"
            )
    else:
        if cross_status == "missing":
            pass  # docs-only: a Cross-Platform run is not required
        elif cross_status != "success":
            reasons.append(
                f"Cross-Platform Verification run on {tag_sha} is {cross_status}"
            )

    return AdmissionDecision(admitted=not reasons, reasons=reasons)


def _gh_run_list(workflow: str, fields: list[str], limit: int = 100) -> list[dict]:
    """Query ``gh run list`` and parse the JSON result."""
    cmd = [
        "gh", "run", "list",
        "--workflow", workflow,
        "--json", ",".join(fields),
        "--limit", str(limit),
    ]
    out = subprocess.run(cmd, check=True, capture_output=True, text=True)
    return json.loads(out.stdout)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True, help="release tag, e.g. v1.2.0-rc.2")
    parser.add_argument("--tag-sha", required=True, help="commit SHA the tag points at")
    parser.add_argument(
        "--current-run-id",
        default=None,
        help="the pipeline run invoking this gate (excluded from active-release checks)",
    )
    parser.add_argument("--github-output", default=None)
    parser.add_argument(
        "--json",
        action="store_true",
        help="emit the decision as JSON on stdout (for tests and CI logs)",
    )
    args = parser.parse_args()

    repo = subprocess.run(
        ["gh", "repo", "view", "--json", "nameWithOwner", "--jq", ".nameWithOwner"],
        check=True, capture_output=True, text=True,
    ).stdout.strip()

    # Files changed by the tag commit — used to decide cross-platform relevance
    # (never guess "doc-only").
    files = subprocess.run(
        ["gh", "api", f"repos/{repo}/commits/{args.tag_sha}",
         "--jq", ".files[].filename"],
        check=True, capture_output=True, text=True,
    ).stdout.splitlines()
    cross_relevant = classify_cross_platform_relevance(files)

    # Same-SHA runs for the three mandatory gates.
    # Only real main-branch push runs are same-SHA release evidence. A PR
    # merge-ref, workflow_dispatch verification run or fork must never satisfy
    # the final main admission gate even when its head SHA text matches.
    ci_runs = [
        r for r in _gh_run_list(
            "CI / Release",
            ["headSha", "headBranch", "event", "status", "conclusion", "createdAt", "databaseId"],
        )
        if is_main_push_run(r, args.tag_sha)
    ]
    cross_runs = [
        r for r in _gh_run_list(
            "Cross-Platform Verification",
            ["headSha", "headBranch", "event", "status", "conclusion", "createdAt", "databaseId"],
        )
        if is_main_push_run(r, args.tag_sha)
    ]
    security_runs = [
        r for r in _gh_run_list(
            "Security audit",
            ["headSha", "headBranch", "event", "status", "conclusion", "createdAt", "databaseId"],
        )
        if is_main_push_run(r, args.tag_sha)
    ]

    # Prior Release runs for this tag (immutability / concurrency checks).
    release_titles = {f"Release {args.tag}", f"Prepare {args.tag}"}
    release_runs = [
        r for r in _gh_run_list(
            "CI / Release", ["displayTitle", "status", "conclusion", "databaseId"]
        )
        if r.get("displayTitle") in release_titles
    ]
    current_run_id = args.current_run_id
    successful_release = any(
        r.get("displayTitle") == f"Release {args.tag}"
        and r["conclusion"] == "success"
        for r in release_runs
    )
    # Re-running a successful PUBLISH job inside the same workflow run starts
    # a new attempt but keeps the same run ID. Explicitly query the job API so
    # excluding the current run from concurrency checks cannot hide that prior
    # successful public side effects already happened.
    publish_job_success = False
    if current_run_id is not None:
        jobs = json.loads(subprocess.check_output(
            ["gh", "api", f"repos/{repo}/actions/runs/{current_run_id}/jobs?per_page=100"],
            text=True,
        )).get("jobs", [])
        publish_job_success = any(
            j.get("name") == "PUBLISH approved prepared bytes"
            and j.get("conclusion") == "success"
            for j in jobs
        )
    active_release = any(
        r["status"] in ("queued", "in_progress")
        and (current_run_id is None or str(r.get("databaseId")) != current_run_id)
        for r in release_runs
    )

    decision = evaluate_admission(
        tag_sha=args.tag_sha,
        ci_status=_aggregate_run_status(ci_runs),
        cross_status=_aggregate_run_status(cross_runs),
        cross_relevant=cross_relevant,
        security_status=_aggregate_run_status(security_runs),
        has_successful_release=successful_release,
        has_active_release=active_release,
        has_successful_publish_attempt=publish_job_success,
    )

    if args.json:
        print(json.dumps({
            "admitted": decision.admitted,
            "reasons": decision.reasons,
            "cross_relevant": cross_relevant,
        }))
    else:
        for reason in decision.reasons:
            print(f"::error::{reason}", file=sys.stderr)
        if decision.admitted:
            print(f"Release {args.tag} admitted at {args.tag_sha} (CI/cross-platform/security same-SHA gates passed)")

    if args.github_output is not None:
        admitted = "true" if decision.admitted else "false"
        with open(args.github_output, "a", encoding="utf-8") as handle:
            handle.write(f"admitted={admitted}\n")

    return 0 if decision.admitted else 1


if __name__ == "__main__":
    raise SystemExit(main())
