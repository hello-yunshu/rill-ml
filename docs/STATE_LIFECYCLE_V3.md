# Runtime v3 state lifecycle

The v3 Preview runtime keeps the handler state and the delayed-decision ledger
under one checksum. A successful handler call is the only point at which the
current state generation advances:

```text
candidate → validate → snapshot → activate → observe health → promote
                                      └────── rollback previous-good
```

`StatefulRuntimeSnapshotV3` contains a sorted list of every
`(clientIdentityName, partitionKey)` namespace, including its active state,
candidate, previous-good state, and pending/completed ledger. The checksum
covers that complete payload; no process-global cache or side table is used.
It is written atomically by `preview-serve`. A truncated file, checksum
mismatch, duplicate namespace, unsupported schema, oversized state, or ledger
capacity violation rejects startup; the previous file is not replaced.
The ledger records pending decisions and completed outcomes, so feedback after
restart is either applied exactly once or rejected with a stable v3 error.

Migration is intentionally copy-on-write. A `StatefulStateMigratorV1` receives
the old schema and returns a new schema plus bytes. The runtime validates the
returned schema and checksum before activation and retains the old snapshot as
`previous-good`. No migration hook may mutate its input in place.

The v3 API remains Preview until candidate and public-release conformance both
pass. Stable v1/v2 state and IPC semantics are not silently redirected to v3.

## Operational boundary

`RuntimeDiagnosticsV1` is the consumer-facing, clock-injected diagnostic
snapshot. It reports health (`healthy`, `resource_pressure`, or
`failed_closed`), reason codes, state/snapshot/ledger usage, generation and
rollback availability. IPC frames, snapshots, state and completed decision
history are hard bounded; saturation rejects the operation and preserves the
prior state. Reset, candidate promotion and rollback are scoped APIs and clear
delayed decisions whose generation belongs to the replaced state.

Every v3 request carries `partitionKey`. The namespace is exactly
`(clientIdentity.name, partitionKey)`; `clientIdentity.version` is descriptive
metadata and never selects a second learner state. Resource limits include
`maxPartitions`, `maxTotalStateBytes`, per-partition state bytes, and
per-partition pending/completed decision capacities.

## Adaptive feedback ordering and rollback facts

Preview adaptive local values and risk statistics persist the decision
`(epoch, sequence)` that last updated them. A later-arriving older decision is
still retained as its own committed observation and may train the long-term
shared learner, but it does not overwrite newer local reward/risk estimates or
advance drift/recovery ordering. Zero ordering fields in older snapshots are a
legacy representation; the next committed observation supplies the real epoch
and sequence. Epoch fencing invalidates old execution identities, while the
combination of epoch and sequence prevents restored pre-rollback knowledge
from rejecting the first legitimate feedback of the new epoch.

`probe_window`, `probes_in_window`, `decisions_seen` and request replay
boundaries are external execution/authorization facts. They are not restored
from a previous-good policy checkpoint. Promotion, rollback and restart cannot
refund an already consumed probe or reuse a retired execution identity. Model
weights, optimizer state, learned policy values and recovery heuristics are the
rollbackable policy knowledge; actual observations and request history remain
subject to the ledger's bounded retention rules.

## Adaptive temporal profiles

The signed configuration selects one temporal profile:

| Profile | Risk half-life | Stale threshold | Late/recovery shared-learner boost | Qualification |
|---|---:|---:|---:|---|
| `evaluationV6` (default) | 1,600 ms | 1,600 ms | 1.5 | Frozen synthetic evaluation behavior. |
| `agentToolCallsV1` | 60,000 ms | 300,000 ms | 1.0 | Hypothesis for ordinary agent tool calls; pending real consumer data. |
| `longRunningTasksV1` | 900,000 ms | 3,600,000 ms | 1.0 | Hypothesis for minute-scale tasks; pending real consumer data. |
| `customV1` | Required `riskHalfLifeMs` | Required `staleAfterMs` | Required `lateFeedbackBoost` | Explicit bounded configuration; no preset override mixing. |

The allowed ranges are 1–86,400,000 ms for risk half-life, 1–604,800,000 ms
for stale threshold, and 0.0–2.0 inclusive for the learning boost. These are
caller-clocked event-time scales, not wall-clock background jobs. They do not
change episode time, rewards, host permissions, the 16-probe/256-step cap or
any acceptance threshold. Preset names and their three numeric values are
validated together; programmatic callers cannot keep a preset name while
silently overriding one number. `evaluationV6` preserves the original numeric
behavior. The public `delayed` event-time diagnostic found identical outcomes
for boosts 1.5 and 1.0 over five seeds, so it supplies no evidence for retaining
1.5 as a real-agent default; the two real-agent presets use 1.0 pending data.
Real-agent presets are starting configuration values, not proven optima.
`ttlMs` remains an explicit signed value and must be at least `staleAfterMs`.
Accordingly, use at least 300,000 ms with `agentToolCallsV1` and 3,600,000 ms
with `longRunningTasksV1` (or a deliberately larger host-specific bound); the
legacy 5,000 ms default remains valid for `evaluationV6`, but is rejected with
the longer real-agent profiles instead of silently expiring valid late work.
A zero `lateFeedbackBoost` validates and durably commits the real observation,
and can still advance local values/risk/ordering, but leaves shared weights,
optimizer and `learning_updates` unchanged. In that case feedback status is
`accepted_no_update`; `observationStatus=committed` reports durable feedback
acceptance, not model learning. Query observations separately expose
`learningUpdate`, `riskUpdate` and `localValueUpdate`.
`valueMode` remains `shared`, `actionEwma`, `contextEwma` or the experimental
`blendedEwma`; `recoveryOpportunisticProbe` is also an experiment flag and must
not be treated as validated default behavior. `actionEwma`/`contextEwma` and the
fast positive-recovery alpha path are likewise explicit options, not a new
proven global default.
