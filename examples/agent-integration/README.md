# Agent integration example: real `rill-adaptive serve`

This directory contains a **preview/local-development** Python standard-library
client and a deterministic task host for the real Rust
`rill-adaptive` JSON-lines process.

It does not implement a model, reward oracle, learner, evaluator, MCP server,
network service, LLM client or tool sandbox. The simulated part is the agent
task host: abstract actions, permissions, execution outcomes and failure
injection. Runtime decisions, learning, durable snapshots, locking, queries and
restarts are performed by the actual binary.

No production key or credential is included. Use only explicitly authorized
test model packs and **public** verification keys. `client_name` and
`partition` are logical labels, not authentication.

## Files

- `rillml_client.py`: process owner, bounded JSONL transport, request-ID
  correlation, evidence validation, per-process scope state, query/reconcile
  helpers, restart supervision, optional traces and independent state audit.
- `simulated_agent.py`: AG-A–F host scenarios and JSON report.
- `test_agent_integration.py`: offline wire/CLI tests plus opt-in real-process
  cold smoke.
- `host_embedding_projection.py`: optional synthetic 32-dimensional host
  embedding/context to canonical 24-feature projection adapter. It is **not**
  a neural encoder or external embedding-service integration.
- `SKILL.md`: instructions for a development agent using this example.

## 1. Build and inspect the actual CLI

From the repository root:

```bash
cargo build -p rill-runtime --bin rill-adaptive
./target/debug/rill-adaptive --help
./target/debug/rill-adaptive serve --help
./target/debug/rill-adaptive initial-evidence --help
```

The help currently exposes:

```text
rill-adaptive serve --state <STATE> --model <MODEL> \
  [--model-trust-key <ID=HEX>]... \
  --configuration <CONFIGURATION> \
  [--client-name <CLIENT_NAME>] [--partition <PARTITION>] \
  [--handler <HANDLER>] [--handler-trust-key <ID=HEX>]... \
  [--evidence-log <EVIDENCE_LOG>] [--allow-request-scope] \
  [--logical-clock] [--logical-epoch-ms <LOGICAL_EPOCH_MS>]
```

`handshake`, `health`, `initialize`, `predict`, `decide`, `feedback`, `cancel`,
`query`, `inspect` and `diagnostics` are the exposed methods. There is no
`capabilities`, `reset`, rollback or promotion RPC. `restart` is implemented by
this client as stop/start, not by Rust.

Per-request `scope` is disabled unless the process is launched with
`--allow-request-scope`. It is trusted-host addressing for a shared private
state file, **not authentication or authorization**. Mutually untrusted agents
must still use separate processes and state directories. `advance-epoch` is a
separate offline administrative command requiring
`--confirm-test-epoch-advance`; it preserves the learned weights but fences all
decisions from the previous epoch.

`initial-evidence` prints the initial evidence for a scope without creating a
state file. It is not a health/handshake RPC and does not verify an existing
state file.

## 2. Test assets and public trust key

You need:

1. A compiled `rill-adaptive` binary.
2. A signed `.previewpack` supported by this exact binary.
3. Its matching JSON configuration (`featureCount`, `ttlMs`, limits, ...).
4. The publisher key ID and **Ed25519 public verification key**, supplied as
   `ID=64_HEX_CHARACTERS`.
5. For AG-A/E and the real smoke, JSONL rows containing `scenario` and the
   selected action's `oracle` observation. A public development episode file
   can be used; it is not fresh holdout/test evidence.

For a local development candidate, the key ID is often `dev-preview-test`.
Obtain its public key from the candidate's published test metadata or from
the operator. Do **not** put `RILL_PREVIEW_SIGNING_KEY_HEX` or any signing seed
in the agent environment. The client never invokes `sign-model`, `sign-handler`
or `public-key`.

Example environment values are intentionally placeholders:

```bash
export RILL_ADAPTIVE_BIN="$PWD/target/debug/rill-adaptive"
export RILL_AGENT_MODEL=/absolute/path/to/model.previewpack
export RILL_AGENT_CONFIG=/absolute/path/to/configuration.json
export RILL_AGENT_MODEL_TRUST_KEY='dev-preview-test=REPLACE_WITH_64_HEX_PUBLIC_KEY'
export RILL_AGENT_EPISODES=/absolute/path/to/development-episodes.jsonl
```

For the packaged `paired-residual` development candidate used during
implementation verification, the matching public key was read from that
candidate's `public-key.txt`; it is not copied here because committed examples
must not depend on `/tmp` assets.

If a signed handler pack is required by your test distribution, add
`--handler /path/to/handler.previewpack` and one or more
`--handler-trust-key ID=HEX`. Without `--handler`, current Rust prints a warning
and runs native shared-learner mode.

## 3. Run the minimal client

The CLI creates and initializes the state on first start. Use a **new empty
state path for a cold-scope test**. Existing state is restored and must match
the signed model/configuration identity; this example never deletes or resets
it.

```bash
python3 examples/agent-integration/rillml_client.py \
  --binary "$RILL_ADAPTIVE_BIN" \
  --model "$RILL_AGENT_MODEL" \
  --configuration "$RILL_AGENT_CONFIG" \
  --model-trust-key "$RILL_AGENT_MODEL_TRUST_KEY" \
  --state /absolute/path/to/new/private/state.json \
  --client-name local-dev-agent --partition model-route \
  --stderr-log /absolute/path/to/runtime.stderr.log \
  --trace /absolute/path/to/client.trace.jsonl \
  inspect
```

Other subcommands:

```bash
# view.json may be a host view or a corpus row with scenario/candidates.
python3 examples/agent-integration/rillml_client.py ... predict --view view.json
# Omit --request-id for a new logical decision. The client allocates a durable
# r-<epoch>-<sequence>-<scope> correlation ID and returns it as request_id.
python3 examples/agent-integration/rillml_client.py ... decide \
  --view view.json --now-ms 0 --probe-allowed
# Host decided not to execute the selected action: cancel instead of leaving
# a pending reservation until TTL. Cancellation is durable and cannot learn.
python3 examples/agent-integration/rillml_client.py ... cancel \
  --decision-id d-1-1 --action-id fast --now-ms 10 --request-id cancel-0001
python3 examples/agent-integration/rillml_client.py ... query \
  --decision-id d-1-1
python3 examples/agent-integration/rillml_client.py ... query \
  --correlation-id r-1-1-<scope-namespace>
python3 examples/agent-integration/rillml_client.py ... feedback \
  --decision-id d-1-1 --action-id fast --reward 0.26824542 --now-ms 10 \
  --outcome-time-ms 10 --outcome outcome.json --request-id feedback-0001
python3 examples/agent-integration/rillml_client.py ... diagnostics
python3 examples/agent-integration/rillml_client.py ... restart
```

For the default wall-clock runtime, feedback `--now-ms` remains a required
compatibility/delivery field. New hosts should also pass
`--outcome-time-ms` as the actual observed completion time in Unix
milliseconds; the Runtime validates it against trusted receive time and binds
it to the stable feedback event. If it is omitted, the legacy server-derived
wall-clock outcome time and old wire behavior are retained; the client cannot
infer that server timestamp from `now_ms`. For the test logical clock, start
client and server with `--logical-clock`; `now_ms` is relative to the fixed
`--logical-epoch-ms` (default `1800000000000`), and omitting
`outcome_time_ms` preserves the existing evaluator mapping where `now_ms`
serves as both delivery and synthetic observation time. Keep all values in
the same clock track and do not change them on an identical request-ID retry.
Do not send episode-relative zero to a wall-clock process as Unix time, and do
not mix tracks across restart.

`outcome.json` uses host snake_case:

```json
{
  "quality": 0.592266,
  "actual_cost": 0.139826,
  "actual_latency": 0.213963,
  "sla_timeout": false
}
```

Only supply an outcome for the action actually executed by the host. Missing
observation means **no feedback**, not zero reward. Never read or send oracle
results for non-selected candidates in a real evaluation.

### Python embedding

```python
from pathlib import Path
from rillml_client import RillAdaptiveClient, outcome_reward

argv = [
    binary,
    "--model", model,
    "--configuration", configuration,
    "--model-trust-key", "dev-preview-test=" + public_hex,
]
with RillAdaptiveClient(
    argv,
    state=Path("/private/agent/state.json"),
    client_name="my-agent",
    partition="model-route",
    timeout=20,
) as runtime:
    evidence = runtime.inspect()
    decision = runtime.decide(view, probe_allowed=False)
    if decision["decision_id"] is not None:
        action = decision["action_id"]
        # Host executes action and obtains real observations here.
        outcome = observe(action)
        features = selected_features(view, action)
        reward = outcome_reward(outcome, features)  # only for routing-v4 utility
        receipt = runtime.feedback(
            decision["decision_id"], action, reward,
            now_ms, outcome, request_id="stable-feedback-event-0001",
        )
```

`outcome_reward` is only the v4 routing utility:

```text
quality * reliability - cost_weight * actual_cost
        - latency_weight * actual_latency
        - 0.7 * max(0, quality_target - quality)
```

For another reward spec, the host must use its own versioned, pre-registered
mapping and feature/reward identity. Do not reuse routing weights for real
tool performance or reasoning quality.

### Host-provided embedding projection

If the host already has a 32-dimensional synthetic/context vector,
`host_embedding_projection.py` shows the adapter boundary: raw vectors stay in
the host, the projected canonical 24-dimensional view is sent to the Runtime,
and the signed model manifest binds `encoderId`, `encoderVersion` and
`projectionHash`. Change the projection only as an explicit model/state
migration; reusing a state file with a different projection fails closed with
`state_identity_mismatch`.

```bash
python3 examples/agent-integration/host_embedding_projection.py \
  --binary "$RILL_ADAPTIVE_BIN" --model "$RILL_AGENT_MODEL" \
  --configuration "$RILL_AGENT_CONFIG" \
  --model-trust-key "$RILL_AGENT_MODEL_TRUST_KEY" \
  --state /absolute/path/to/new/projection-state.json \
  --output /absolute/path/to/projection-report.json
```

The default raw values are synthetic. The example does not download or invoke
an embedding model and makes no claim about semantic retrieval quality.

## Actual wire mapping

Requests are newline-delimited UTF-8 JSON objects with `request_id` and
`method`. Successful responses are exactly `{request_id, result}`; errors are
`{request_id, error:{code,message,retryable}}`. The client validates the
envelope and matches IDs.

| Operation | Host helper input | Actual result |
|---|---|---|
| `inspect` | optional `scope` | camelCase EvidenceState, normalized to snake_case |
| `initialize` | required other `scope` when addressing another partition | EvidenceState for the explicitly initialized scope |
| `handshake` | optional `scope` | protocol/capability/model/schema/reward/feature identity and scope |
| `health` | optional `scope` | scope-specific revision/epoch/digest, pending, reclaimable records and pressure |
| `diagnostics` | optional `scope` | camelCase bounded ledger/optimizer diagnostics |
| `predict` | `view` | bare action ID string or `null`; no decision ID |
| `decide` | `view`, optional `now_ms`, `probe_allowed` | snake_case `action_id`, `decision_id`, `state`, `decision_mode` |
| `feedback` | `decision_id`, `action_id`, `reward`, `now_ms`, `outcome` | snake_case receipt; nested `state` is EvidenceState |
| `query` | `decision_id` and/or `correlation_id` | `status`, `decisionId`, `actionId`, `state` |

`view` on the wire is:

```json
{
  "scenarioId": "opaque-host-task-id",
  "candidates": [
    {"id": "fast", "allowed": true, "features": [0.0]}
  ]
}
```

The example's vectors must satisfy the signed model's schema. The bundled
development candidate expects 24 finite values in `[0,1]` and canonical
interaction features. The runtime also rejects allowed candidates whose
advertised cost/latency exceeds their budget; host permission filtering must
happen **before** `decide`, and the selected action must be rechecked before
execution.

## Evidence, epoch and revision

Normalized evidence contains:

- `model_identity`
- `decision_epoch`
- `state_revision`
- `learning_updates`
- `durable_sha256`
- `next_decide_request_sequence`

`next_decide_request_sequence` is the durable per-scope Decide authorization
high-water successor. It survives restart and does not roll back when the
bounded request index prunes old entries. An administrative epoch fence resets
it together with the epoch. Client-side sequence reservation can be ahead of
this committed value after a definite rejection; that difference is intentional
and prevents reuse after transport uncertainty.

`durable_sha256` is the runtime's canonical **partition** digest, including the
learner/optimizer and retained decision ledger. It is **not** the SHA-256 of
the whole state file. `read_scope_audit()` independently reads the selected
partition and reports optimizer samples, a weight-array digest, pending count,
request-index count and a separate `state_file_sha256`. It does not validate
the Rust checksum or replace product diagnostics.

Within one client scope, the helper rejects model identity changes, backwards
epoch/revision, and a changed digest at the same epoch/revision. These are
local consistency checks, not a distributed concurrency protocol. Serialize
all requests for a process; do not run multiple Runtime processes against the
same state file.

Ordinary learning does not advance the epoch. The offline
`rill-adaptive advance-epoch --state ... --client-name ... --partition ...
--confirm-test-epoch-advance` command performs a durable epoch fence. It
clears retained decision/request reconciliation state and advances the epoch,
but deliberately preserves the learner and optimizer. A late feedback for the
old `d-<old-epoch>-<sequence>` is rejected with `stale_epoch_or_sequence`.
Reset/promotion/rollback are not exposed as host RPCs. Cancellation is available
through `cancel` for an unexpired pending decision whose action matches; it is
durable and idempotent by request ID, prevents late feedback from learning, and
cannot cancel a committed, expired or already-cancelled decision.

## Unknown outcomes and idempotency

A timeout, EOF, malformed/oversized frame or request-ID mismatch after sending
a mutating request means **Unknown**, not “rejected”. The client:

1. kills and discards the possibly desynchronized process;
2. retains the original method/payload and stable request ID;
3. requires restart and reconciliation before new decide/feedback work.

Recovery runbook:

1. `restart()` (or explicitly start a new process on the same state).
2. For feedback, `query(decision_id=...)` in the **original scope and epoch**:
   - `committed` is not sufficient by itself. Supply the original decision,
     action, reward, structured outcome and stable outcome time through
     `reconcile_feedback`. It verifies available query fields and replays the
     same feedback request ID; Rust checks its authoritative request hash and
     exact committed event. A different reward/outcome/time/action/epoch is a
     conflict and is **not** acknowledged.
   - `pending`: replay the identical stable payload and feedback request ID
     once. The reconciliation helper reuses the original `now_ms`/outcome time
     saved in memory or the ID/hash journal, so a later retry timestamp does not
     silently become a different logical event.
   - `expired`, `cancelled`, `unknown`, `rejected*`, pruned or other status:
     stop and use the host's incident/fallback path; do not invent success.
3. For decide, `query(correlation_id=original_decide_request_id)`:
   - `pending` can be replayed with the identical view, probe permission, time
     and request ID only to recover the original receipt. This is **not**
     permission for the host to execute the tool again. Execute only if the
     host's own idempotent execution log proves the action was never performed
     and current permissions/TTL still allow it.
   - `committed`, `cancelled`, `expired`, `rejected*` and pruned records are
     history only. `reconcile_decide` raises `DecisionNotRedeemable` by default
     and never treats them as new execution authorization.
   - `deferred` proves the original no-action decision committed. Do not create
     a replacement decision; apply the host's defer/fallback path.
   - `unknown` is ambiguous: uncommitted, never processed, or pruned. **Do not
     send a new request ID and do not automatically create a replacement
     decision.** Query/reconcile only with the original correlation ID, then
     use deterministic fallback or stop.
4. Request identity is scoped by `(client identity, partition, request_id)`
   and includes method plus stable semantics (scope, view/probe permission,
   decision/action/reward/time/outcome). Reusing an ID with different content
   is rejected locally while remembered and by Rust while retained. The Rust
   request hash remains authoritative; the Python hash is not a compatibility
   promise for Rust's canonical serialization.
5. **Decide request IDs are correlation identities, not execution permits.**
   New IDs must use `r-<current-epoch>-<sequence>-<scope-namespace>`; sequence
   numbers may jump but may not go backwards below the durable high-water mark
   once their index entry is gone. The client allocates and persistently
   reserves them before sending. An exact retained ID may be retried with its
   original payload. Old opaque IDs and evicted IDs cannot start a new Decide.
   `decision_id` identifies a Runtime decision and is the only identity used
   for feedback; `request_id` identifies the request/correlation. Feedback's
   outer envelope ID and its inner `request_id` must be identical, and a
   committed feedback ID cannot be reused to confirm another decision. A new
   feedback request ID is not an idempotent retry of the original stable event.
   These Preview rules do not change Stable Runtime interfaces.

External tool execution is not part of the Runtime transaction. If the host
crashes after performing a tool action but before feedback, query the decision,
recover the actual observation from the host's own idempotent execution log,
and then send feedback. Never execute the selected tool a second time merely
because the Runtime response was lost.

Request/decision caches are bounded (`max_requests=2048`,
`max_decisions_per_scope=512` by default). Pending decisions and all Unknown
recovery records are pinned and are not evicted merely to hit the numerical
cache bound; a process with too many unresolved records fails closed for new
mutations. Terminal request entries are evicted oldest-first and therefore
must not be treated as permanent deduplication beyond the declared window.

Set `request_journal_path` (CLI `--request-journal`) for a small durable
ID/hash/epoch/action/time record across **client** restarts. It deliberately
does **not** contain views, features, reward, structured outcomes or a full
payload outbox. After losing that in-memory state, or without the journal, the
host must supply the original decision ID, action, reward/outcome, times and
stable request ID from its own durable task/execution record. If the original
stable request is unavailable, reconcile fails closed and never invents a new
ID or executes automatically. Runtime query by decision ID is historical and
does not return the complete original request payload or request hash.

Client traces rotate at 8 MiB with two backups by default
(`trace_max_bytes`, `trace_backups`). They can still contain task IDs, actions
and outcomes; protect them accordingly. The Runtime evidence log is separate
and is not rotated by this setting.

## Fallback and permissions

The host owns task context, candidate IDs, feature normalization, permissions,
budgets, execution and fallback. `SafeFallbackPolicy` is an **explicit host-side
policy**, not the Runtime default and not a model/learner change. Request state
is part of the safety decision:

- `not_requested` / `not_sent`: no request crossed the wire; host fallback may
  be considered after current permission/budget checks;
- `transport_unavailable`: the process/Runtime was explicitly unavailable
  before a send attempt; this is not an unknown commit;
- `sent_unknown`: a write was attempted but timeout/EOF/framing made the result
  ambiguous; reconcile first and **stop**, never automatic host replacement;
- `unknown_commit`, `commit_failure_unknown`, `history_unavailable`,
  `decision_not_redeemable`: **stop** and follow reconciliation/incident flow.

A definite Runtime defer is classified from `policy.deferReason` and per-action
score/block evidence:

- hard constraint, host admission/budget/permission denial: **stop**;
- SLA/risk block or other risk rejection: **stop**;
- unknown commit, pruned history or non-redeemable decision: **stop**;
- non-positive/advisory score rejection: **stop by default**.

Candidate-level blocks are retained separately in `blocked_candidates`.
A host may override only the last, advisory category by passing
`advisory_override=True` plus a separate `host-advisory-risk-override`
authorization (`policy_id`, `approved_by`, `approved=True`) and evidence with a
nonempty `reason`. The returned host record retains that authorization/evidence
and the reason. **The override applies only to the advisory rejection itself**:
blocked candidates stay excluded, even if they are the cheapest or if other
candidates merely had non-positive scores. Risk, SLA, hard constraints, unknown
commits and historical decisions can never be overridden. Unclassified defers
fail closed.

Before the actual tool side effect, call `recheck_execution()` with the current
view and **current** `executable`, `budget`, `execution_authorized` and
`runtime_receipt`/`blocked_actions`; for an advisory override also pass the
current `override_authorization` and `override_evidence`. Missing current
evidence, withdrawal of authorization, loss of `allowed`/executable status,
insufficient budget, or a changed risk/hard-constraint block set returns `stop`.
The check is intentionally separate from fallback selection; omitting current
inputs or passing planning-time values again is not a current revalidation.
`AG-SAFE` and offline unit tests exercise these rules and the real all-forbidden
defer path; no real tool is executed.

The request journal records `send_state`. New mutations are pinned before the
first write; a crash after the `sending` transition is treated as ambiguous.
Legacy pending records without `send_state` also fail closed as possibly sent.
Only a durable `pending + not_sent` record may be recovered as definitely
unsent. This local journal state does not replace Runtime reconciliation.

A fallback action that was not returned by `decide` has **no runtime decision
ID/request ID** and must not be sent as if it were a Runtime-selected action.
The host result explicitly sets `runtime_feedback_allowed=False`; do not fabricate
feedback, learning updates, `decision_id`, `request_id` or `feedback` receipts.
Use a separately versioned host execution/accounting record instead. Do not
call `predict` to obtain an exploration permit; `probe_allowed` is required for
decide exploration and the Runtime applies its own probe schedule and limits.

## Run AG-A–F

```bash
WORK=/absolute/path/to/new/private/agent-run
mkdir -p "$WORK"   # $WORK itself may exist; --workdir below must still be new/empty
python3 examples/agent-integration/simulated_agent.py \
  --binary "$RILL_ADAPTIVE_BIN" \
  --model "$RILL_AGENT_MODEL" \
  --configuration "$RILL_AGENT_CONFIG" \
  --model-trust-key "$RILL_AGENT_MODEL_TRUST_KEY" \
  --episodes "$RILL_AGENT_EPISODES" \
  --workdir "$WORK/state-and-logs" \
  --probe-allowed \
  --output "$WORK/report.json"
```

`--workdir` must be new/empty. `--output` must be a new file in an existing
directory, such as `$WORK/report.json` above; it is not placed inside the
newly created case state directory in this example.

Run one case with `--case AG-A` (repeat for multiple). Default time is the
test logical clock, so the AG-D expiry branch advances logical time without
sleeping. `--wall-clock` uses real short waits and marks the long TTL-expiry
branch BLOCKED rather than pretending logical time is Unix time.

Case coverage:

| Case | Implemented checks |
|---|---|
| AG-A | cold signed model, allowed selection, selected-action public observation, scalar reward, exactly one learning update, optimizer/weight/ledger corroboration |
| AG-B | abstract tool IDs, order independence, unknown/disabled filtering, no execution of disallowed actions |
| AG-C | abstract light/medium/deep-style relabeling, budget filtering, all-forbidden defer; no real reasoning-effect claim |
| AG-D | simulated failure, duplicate outcome no second update, valid late feedback, missing/pending across restart, logical expiry and rejection without commit, after-persist kill/Unknown decide/feedback reconciliation |
| AG-E | two batches in one scope, real stop/start, identical evidence and independent partition state, subsequent valid feedback |
| AG-F | two scopes, separate files and serial shared-file ownership, independent learning/digests and restart isolation; cross-scope and cross-epoch rejection marked BLOCKED |

An overall `BLOCKED` exit is `1`, as is `FAIL`; the JSON report retains every
check and blocker. A PASS in this synthetic host suite is **not** a model
quality, regret, real-tool, real-LLM, security, multi-tenant or production
validation. It also does not replace the full G16–G19 gates.

## Public episode runner (not the formal evaluator)

`tools/rillml-run-public-episodes.py` runs packaged **public development**
episodes through `tools/rillml-eval-adapter.py`. It is not the frozen v6
evaluation or independent holdout entry point. There is no implicit `/tmp`
pack root:

```bash
python3 tools/rillml-run-public-episodes.py \
  --pack-dir '/absolute/path/to/RillML 1.9 Candidate Closeout Pack v7.1' \
  --initial-state /absolute/path/to/initial-evidence.json \
  --runtime "$RILL_ADAPTIVE_BIN" \
  --model "$RILL_AGENT_MODEL" \
  --model-trust-key "$RILL_AGENT_MODEL_TRUST_KEY" \
  --configuration "$RILL_AGENT_CONFIG" \
  --workdir /absolute/path/to/new-empty-workdir \
  --output /absolute/path/to/public-report.json
```

`RILLML_PACK_DIR` may supply the pack root instead. The runner validates
`corpus/manifest.json`, episode bytes and available `SHA256SUMS.txt` tool
hashes; resolves asset paths; and passes every argument as an argv list with
no shell. `--workdir` must be absent or empty, and `--output` must be a new
file outside that workdir. The report records actual asset/adapter hashes.
Paths containing spaces are supported; Windows requires its normal Python
executable and absolute asset paths.

## Smoke test

Offline tests:

```bash
cd examples/agent-integration
python3 -m unittest -v test_agent_integration.py
python3 -m py_compile rillml_client.py simulated_agent.py test_agent_integration.py
python3 rillml_client.py --help
python3 simulated_agent.py --help
```

Real cold-process test with the environment variables above:

```bash
cd examples/agent-integration
python3 -m unittest -v test_agent_integration.py
```

If any required `RILL_AGENT_*` variable is absent, the real test is skipped and
only offline tests run. The real test creates a temporary state, performs one
decide/feedback/duplicate/restart and independent audit, then leaves the
temporary directory for the OS to clean. It does not hardcode `/tmp` paths.

For a manual one-case run, use a fresh `--workdir` and inspect
`*.client-trace.jsonl`, `*.runtime-evidence.jsonl`, `*.stderr.log`,
`*-state.json*`, `processes` and `independentStateAudit` in the report. Record
binary/model/configuration SHA-256 separately for qualification evidence;
this client does not claim those hashes prove a release or blind evaluation.

## Ownership and security limits

- One Runtime process per state file; Rust's exclusive lock is not a multi-
  tenant authorization system.
- Mutually untrusted agents should use separate processes, state directories,
  OS accounts/permissions and signed assets. Do not share a state file merely
  because the engine can hold multiple scopes.
- The optional evidence log and client trace may contain task IDs, features,
  action IDs and outcomes. Protect them as potentially sensitive local data.
- This is not a sandbox: the Runtime can read the paths and write the state/
  log paths given by the launcher. The host remains responsible for least
  privilege, filesystem permissions, tool authorization and data handling.
- No network, MCP, third-party framework, remote access or production safety
  claim is implemented. L3 (real development-agent use) and L4 (third-party
  framework/MCP) remain separate optional statuses.

## Current product API gaps

1. Handshake/health expose the fixed adaptive profile, not a general dynamic
   capability-negotiation protocol.
2. Per-request scope is opt-in trusted-host addressing and is not authenticated;
   there is no per-scope ACL. Use OS/process isolation for untrusted tenants.
3. Epoch advance, explicit `mark-good`, signed-candidate `promote` and
   `rollback` are offline test-administration CLI commands guarded by
   `--confirm-test-admin` (epoch advance has its own explicit guard); they are
   not host RPCs. Reset remains unimplemented; cancel is a host RPC, not an
   administrative command. Administration requires exclusive state ownership:
   stop serving before invoking it.
4. Correlation-only query resolves the retained decision/action and ledger
   status when available; it does not return the full outcome or request hash.
   Unknown still cannot distinguish uncommitted from pruned.
5. Unknown correlation `unknown` cannot distinguish uncommitted/never seen
   from pruned after the retention window; safe automatic decide retry is
   therefore impossible in that branch.
6. Query alone does not lazily mark pending records expired; expiry is applied
   during decide/feedback processing.
7. There is no general agent-feature schema negotiation beyond the signed
  model/configuration identity and the current fixed v4 validation.
