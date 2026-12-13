---
name: rillml-local-agent-host
description: Use the real local rill-adaptive preview process for permission-checked agent decisions, observed feedback, restart recovery and AG-A–F integration smoke. Invoke when working in examples/agent-integration with an authorized signed test model. Not a production, network, MCP or model-quality skill.
---

# RillML local agent host skill

This is a repository example, not an installed plugin or a claim that any
third-party Agent framework is integrated. Read `README.md` and inspect
`rill-adaptive serve --help` before changing commands.

## Preconditions

- Work only with an explicitly authorized development/test binary and signed
  model pack.
- Have the matching configuration and **public** `ID=HEX` model trust key.
- Never provide a signing seed, production private key, API token or network
  credential to this host.
- Use a new private state path for cold-start verification. Never delete an
  existing state to make a test pass.
- Keep one Runtime process per state file. For mutually untrusted agents, use
  separate processes, state directories and OS permissions; `client_name` is
  not authentication.
- The current fixed v4 routing schema needs 24 normalized features and correct
  interaction terms. For another task/reward, establish a compatible versioned
  schema and reward mapping rather than relabeling routing history.

Environment:

```bash
export RILL_ADAPTIVE_BIN=/absolute/path/to/rill-adaptive
export RILL_AGENT_MODEL=/absolute/path/to/model.previewpack
export RILL_AGENT_CONFIG=/absolute/path/to/configuration.json
export RILL_AGENT_MODEL_TRUST_KEY='dev-preview-test=REPLACE_WITH_PUBLIC_64_HEX'
export RILL_AGENT_EPISODES=/absolute/path/to/development-episodes.jsonl
```

## Safe workflow

1. Verify CLI and offline tests:

   ```bash
   cd examples/agent-integration
   python3 -m py_compile rillml_client.py simulated_agent.py test_agent_integration.py
   python3 rillml_client.py --help
   python3 simulated_agent.py --help
   python3 -m unittest -v test_agent_integration.py
   ```

2. Start/inspect one fixed scope:

   ```bash
   python3 rillml_client.py \
     --binary "$RILL_ADAPTIVE_BIN" \
     --model "$RILL_AGENT_MODEL" \
     --configuration "$RILL_AGENT_CONFIG" \
     --model-trust-key "$RILL_AGENT_MODEL_TRUST_KEY" \
     --state /absolute/path/to/new/state.json \
     --client-name my-dev-agent --partition my-scope \
     inspect
   ```

3. Filter candidates using host permissions **before** decide. Include only
   opaque action IDs and bounded features. Revalidate the returned action
   before executing it. `not_requested`/`not_sent` and explicit pre-send
   `transport_unavailable` may use deterministic host fallback; `sent_unknown`,
   unknown commit, unavailable history and non-redeemable decisions require
   reconciliation/stop, never automatic replacement. A real defer/error fails
   closed for hard constraints, risk and unknown commits. Only a classified
   advisory non-positive rejection may be overridden with explicit host
   authorization and a recorded reason; the override never re-enables a
   risk/SLA/hard-constraint-blocked candidate. Immediately before execution,
   call `recheck_execution()` with current executable set, budget, execution
   authorization and block diagnostics; missing/changed evidence or insufficient
   budget means stop. Never invent a decision/request ID or Runtime feedback.

4. Execute only the selected action. Record actual quality/cost/latency/SLA
   observations. Missing observation means no feedback; do not send zeroes.
   For routing-v4 only, compute reward with `outcome_reward` or the documented
   formula. Do not use non-selected oracle outcomes.

5. Send feedback with the Runtime `decision_id`, selected `action_id`, current
   epoch/context and a stable feedback request ID. In default wall-clock mode
   pass `outcome_time_ms` for the actual Unix-ms observation completion time;
   `now_ms` remains the compatibility/delivery value. If `outcome_time_ms` is
   omitted, legacy server wall-clock time is used and cannot be inferred from
   `now_ms`. Test logical clock requires both server and client
   `--logical-clock` and a fixed epoch base; omitting outcome time preserves
   evaluator `now_ms` semantics. Retry the identical stable event.

6. Check normalized evidence: model identity, epoch, revision, learning
   updates and durable partition hash. Distinguish `durable_sha256` from the
   whole-file SHA-256 reported by the audit helper. Use `diagnostics` and
   `read_scope_audit()` for optimizer samples/weights/ledger corroboration.

7. On normal restart, stop the process and reopen the same state. Compare
   inspect evidence before/after and, where useful, independent partition
   audit. Do not call this an epoch advance or reset.

## Unknown-response rule

A timeout, EOF, bad frame or lost response after decide/feedback is **Unknown**.
Do not use a new request ID and do not blindly retry.

1. Kill/discard the connection and restart on the same state, in the original
   scope/epoch. Enable `--request-journal` for IDs/hashes across client restart;
   it is not a full payload outbox. Without the original durable task record,
   reconciliation fails closed: never invent a new request ID or replacement
   decision.
2. Feedback: call `reconcile_feedback` with the original decision/action,
   reward, outcome, times and request ID.
   - committed: verify scope/epoch/decision/action and stable event content,
     then replay the same request ID for Rust hash confirmation. Bare
     `committed` or a different reward/outcome/time is not acknowledgement.
   - pending: replay the identical stable event with the same request ID.
   - cancelled/expired/unknown/pruned/rejected: stop; no host fallback after
     an unknown commit or historical non-redemption, no success claim and no
     late learning.
3. Decide: query by the original `correlation_id` (the decide request ID).
   - pending: replay the identical view/probe/time with that same request ID
     only to recover the original receipt. This is not permission to execute
     the tool twice; consult the host idempotency/execution record and current
     permissions/TTL first.
   - committed/cancelled/expired/rejected/pruned: history only, never new
     execution authorization; `reconcile_decide` refuses them by default.
   - `deferred`: the original no-action decision committed; apply the classified
     host fallback policy, never a replacement Runtime decision.
   - `unknown`: ambiguous between uncommitted and pruned; query/reconcile only
     the original ID, then stop. Do not use fallback to erase the uncertainty.
4. Request/decision caches and traces are bounded; pending/Unknown records are
   pinned. Do not treat cache eviction as permanent dedup beyond Runtime
   retention. External tool execution is not transactional with Runtime
   feedback. Use the host's idempotent execution log; never repeat a real tool
   side effect just to resolve Runtime uncertainty.

## Simulation command

From the repository root:

```bash
WORK=/absolute/path/to/new/private/agent-run
mkdir -p "$WORK"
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

Use `--case AG-A` etc. for focused runs. Default logical time is test-only.
Use `--wall-clock` for real time; long TTL expiry is then reported BLOCKED
unless separately exercised with actual waiting. `--skip-crash` marks the
kill/Unknown branch skipped/blocked rather than passed.

Interpretation:

- AG-A/E public episode observations can validate real routing integration.
- AG-B/C/D/F abstract outcomes validate host/protocol semantics only; they do
  not prove real tool, reasoning-model or multi-tenant behavior.
- AG-F exercises disabled scope overrides by default, explicit trusted-host
  cross-scope addressing with `--allow-request-scope`, cross-scope feedback
  rejection and the offline epoch fence. These are not authentication/ACL
  evidence; use separate OS/process/state ownership for untrusted agents.
- Handshake/health are fixed-profile, scope-specific read-only RPCs, not a
  general capability-negotiation system. Epoch advance is an offline
  `advance-epoch --confirm-test-epoch-advance` command, not a host RPC.
- PASS here is synthetic-host engineering evidence, not model quality,
  blind evaluation, production readiness, real user benefit or L3/L4 success.

## Evidence to retain

Save the report, client trace, Runtime evidence log, stderr, state-file hash,
independent audit, process start/stop history, and SHA-256 of the actual
binary/model pack/configuration. Protect task/action/outcome logs as sensitive
local data. Do not modify `tools/rillml-eval-adapter.py`, the evaluator or the
Runtime from this example to make a scenario pass.
