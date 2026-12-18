#!/usr/bin/env python3
"""OpenWrt Performance Manager 事件回放与状态核查（RillML 1.10 v1.6，私有真实数据）。

只读取受权私有目录（默认 ``/tmp/private-v16``，含 ``openwrt_events.jsonl``、
``openwrt_state.jsonl``），只把聚合结果写到仓库外的
``/tmp/rillml-real-v16/openwrt_report.json``。仓库内不含真实事件、派生明细或
参数；合成夹具由 ``test_openwrt.py`` 自建。

约束（见 ``/tmp/private-v16/README.md`` 与 ``/tmp/pack-v16/v16/REAL.md``）：

* 按 boot 分桶逐事件回放，boot 之间的 ``t_ms`` 不可比较；boot 内乱序事件拒绝。
* 完整对象去重；commit / conservative.action 不重复计为独立试验。
* 执行成功、未回滚、零置信度、持平电量、超时都不是奖励。
* reward 缺失保持 null，绝不补零；状态文件缺失的字段显式标记 unavailable。
* 状态与事件分次采集，无唯一事务关联，不做 IPS/DR/反事实收益估计。

用法::

    python3 openwrt_replay.py [--data-dir DIR] [--out FILE]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from collections import Counter
from pathlib import Path

SCHEMA_VERSION = "1.0"
DEFAULT_DATA_DIR = Path("/tmp/private-v16")
DEFAULT_OUT = Path("/tmp/rillml-real-v16/openwrt_report.json")

REFRESH_EVENT = "topology.refresh"
INVALIDATE_EVENT = "rill.runtime-decisions-invalidated"
COMMIT_EVENT = "transaction.commit"
ACTION_EVENT = "conservative.action"
ROLLBACK_EVENTS = {"transaction.rollback", "conservative.rollback", "rollback"}
KNOWN_EVENTS = {REFRESH_EVENT, INVALIDATE_EVENT, COMMIT_EVENT, ACTION_EVENT} | ROLLBACK_EVENTS

REWARD_FIELDS = ("reward", "rewards", "reward_value", "rewardValue")
LEARNING_FIELDS = ("learningParams", "learning_params", "weights", "modelDigest")
LEARNING_EVENT_HINTS = ("learn", "reward", "train", "optimizer")

SOURCE_SCHEMA_VERSION_EXPECTED = 3

# 受控插桩回放：合成学习器与唯一奖励入口。参数仅为占位符，不对应任何真实模型。
CONTROLLED_LEARNING_PARAMS = {"weight": 0.25, "bias": -0.125}
CONTROLLED_LEARNING_RATE = 0.5
CONTROLLED_WEIGHT_DECAY = 0.05
CONTROLLED_FEATURE = 1.0


# --------------------------------------------------------------------------- #
# 读取、去重与基础统计
# --------------------------------------------------------------------------- #


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
    return rows


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def identity_key(event):
    return (
        event.get("boot"),
        event.get("t_ms"),
        event.get("event"),
        event.get("candidate"),
        event.get("action"),
        event.get("state"),
        event.get("topologyGeneration"),
    )


def dedupe_events(events):
    """完整对象去重；同时报告同一身份但载荷不同的冲突。"""
    seen = {}
    unique = []
    duplicates = 0
    conflicts = []
    for event in events:
        key = canonical(event)
        if key in seen:
            duplicates += 1
            continue
        seen[key] = event
        unique.append(event)
    by_identity = {}
    for event in unique:
        by_identity.setdefault(identity_key(event), []).append(event)
    for key, group in by_identity.items():
        payloads = {canonical(event) for event in group}
        if len(payloads) > 1:
            conflicts.append(
                {
                    "kind": "conflicting_duplicate_identity",
                    "boot": key[0],
                    "t_ms": key[1],
                    "event": key[2],
                    "candidate": key[3],
                    "variants": len(payloads),
                }
            )
    return {"events": unique, "duplicates": duplicates, "conflicts": conflicts}


def describe(values):
    """时间差摘要；空列表显式 unavailable。"""
    if not values:
        return {"count": 0, "available": False}
    ordered = sorted(values)
    return {
        "count": len(ordered),
        "available": True,
        "min_ms": ordered[0],
        "median_ms": statistics.median(ordered),
        "max_ms": ordered[-1],
        "mean_ms": round(statistics.fmean(ordered), 3),
    }


def reward_summary(event):
    """返回 (present, value)。缺失保持 None，绝不补零。"""
    for field in REWARD_FIELDS:
        if field in event:
            return True, event[field]
    return False, None


# --------------------------------------------------------------------------- #
# 受控插桩回放（reward 入口计数 + 只对学习参数取哈希）
# --------------------------------------------------------------------------- #


def learning_params_digest(params):
    """只对学习参数求 SHA-256，不包含计数器、状态、拓扑或时间戳。"""
    return hashlib.sha256(canonical(params).encode("utf-8")).hexdigest()


def fresh_learning_params():
    return dict(CONTROLLED_LEARNING_PARAMS)


class InstrumentedRewardEntry:
    """受控回放的唯一奖励入口（合成学习器）。

    缺失奖励不进入本入口（``reward_entry_calls`` 保持不变）；合法数值奖励每次进入
    恰好执行一次参数更新。前后哈希只覆盖学习参数 ``weight``/``bias``。
    """

    def __init__(self):
        self.params = fresh_learning_params()
        self.reward_entry_calls = 0
        self.updates_applied = 0
        self.skipped_missing = 0
        self.skipped_invalid = 0
        self.skipped_duplicate = 0
        self._seen_feedback = set()

    def digest(self):
        return learning_params_digest(self.params)

    def submit(self, value, feature=CONTROLLED_FEATURE):
        self.reward_entry_calls += 1
        weight = self.params["weight"]
        bias = self.params["bias"]
        self.params["weight"] = (
            weight * (1.0 - CONTROLLED_WEIGHT_DECAY)
            + CONTROLLED_LEARNING_RATE * value * feature
        )
        self.params["bias"] = bias * (1.0 - CONTROLLED_WEIGHT_DECAY) + CONTROLLED_LEARNING_RATE * value
        self.updates_applied += 1
        return True


def dispatch_feedback(entry, event, feature=CONTROLLED_FEATURE):
    """分发一条反馈到奖励入口；缺失奖励零调用，非数值与重复反馈也不调用。"""
    present, value = reward_summary(event)
    if not present or value is None:
        entry.skipped_missing += 1
        return "skipped_missing"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        entry.skipped_invalid += 1
        return "skipped_invalid"
    feedback_id = event.get("feedback_id") or event.get("feedbackId")
    if feedback_id is not None:
        if feedback_id in entry._seen_feedback:
            entry.skipped_duplicate += 1
            return "skipped_duplicate"
        entry._seen_feedback.add(feedback_id)
    entry.submit(value, feature)
    return "updated"


SYNTHETIC_SOURCE = "controlled_replay: synthetic fixture driven"
REAL_SEQUENCE_SOURCE = "controlled_replay: private snapshot event sequence driven"


def run_controlled_replay(events=None, feature=CONTROLLED_FEATURE):
    """受控回放：同一奖励入口分别由合成夹具与真实事件序列驱动，两者均标注为受控。"""
    scenarios = []

    def run(name, source, driver):
        entry = InstrumentedRewardEntry()
        before = entry.digest()
        for event in driver:
            dispatch_feedback(entry, event, feature)
        after = entry.digest()
        scenarios.append(
            {
                "scenario": name,
                "source": source,
                "events": len(driver),
                "reward_entry_calls": entry.reward_entry_calls,
                "updates_applied": entry.updates_applied,
                "skipped_missing": entry.skipped_missing,
                "skipped_invalid": entry.skipped_invalid,
                "skipped_duplicate": entry.skipped_duplicate,
                "learning_params_sha256_before": before,
                "learning_params_sha256_after": after,
                "learning_params_unchanged": before == after,
            }
        )

    run("missing_reward_absent", SYNTHETIC_SOURCE, [{"event": ACTION_EVENT}])
    run("missing_reward_null", SYNTHETIC_SOURCE, [{"event": ACTION_EVENT, "reward": None}])
    run("explicit_zero_reward", SYNTHETIC_SOURCE, [{"event": ACTION_EVENT, "reward": 0}])
    run(
        "duplicate_explicit_zero_reward",
        SYNTHETIC_SOURCE,
        [
            {"event": ACTION_EVENT, "reward": 0, "feedback_id": "f1"},
            {"event": ACTION_EVENT, "reward": 0, "feedback_id": "f1"},
        ],
    )
    run("positive_reward", SYNTHETIC_SOURCE, [{"event": ACTION_EVENT, "reward": 2.5}])
    run(
        "missing_then_explicit_zero",
        SYNTHETIC_SOURCE,
        [{"event": ACTION_EVENT}, {"event": ACTION_EVENT, "reward": 0}],
    )
    if events:
        episodes = [event for event in events if event.get("event") == ACTION_EVENT]
        run("real_event_sequence", REAL_SEQUENCE_SOURCE, episodes)

    by_name = {item["scenario"]: item for item in scenarios}
    checks = {
        "missing_reward_zero_calls": (
            by_name["missing_reward_absent"]["reward_entry_calls"] == 0
            and by_name["missing_reward_null"]["reward_entry_calls"] == 0
        ),
        "missing_reward_params_unchanged": (
            by_name["missing_reward_absent"]["learning_params_unchanged"]
            and by_name["missing_reward_null"]["learning_params_unchanged"]
        ),
        "explicit_zero_entry_called_once": (
            by_name["explicit_zero_reward"]["reward_entry_calls"] == 1
        ),
        "explicit_zero_exactly_one_update": (
            by_name["explicit_zero_reward"]["updates_applied"] == 1
        ),
        "duplicate_zero_no_extra_update": (
            by_name["duplicate_explicit_zero_reward"]["updates_applied"] == 1
        ),
    }
    return {
        "label": "controlled_replay_instrumented",
        "is_controlled_replay": True,
        "not_real_device_state": True,
        "entry": "InstrumentedRewardEntry（唯一奖励入口）",
        "learner": "合成线性学习器（lr=%.2f, decay=%.2f），参数仅为占位符"
        % (CONTROLLED_LEARNING_RATE, CONTROLLED_WEIGHT_DECAY),
        "hash_scope": "仅学习参数 weight/bias；不含计数器、状态、拓扑、时间戳",
        "scenarios": scenarios,
        "checks": checks,
        "all_passed": all(checks.values()),
        "real_event_sequence_calls": (
            by_name["real_event_sequence"]["reward_entry_calls"]
            if "real_event_sequence" in by_name
            else None
        ),
        "note": "受控回放只证明奖励入口契约与参数哈希范围，不等同于真实设备学习状态",
    }


# --------------------------------------------------------------------------- #
# 按 boot 回放
# --------------------------------------------------------------------------- #


def replay_boot(boot, events):
    counters = Counter(
        {
            "topology_refresh": 0,
            "decision_invalidated": 0,
            "transaction_commit": 0,
            "conservative_action": 0,
            "applied": 0,
            "action_failed": 0,
            "rollback": 0,
            "orphan": 0,
            "unknown_event": 0,
            "rejected_out_of_order": 0,
            "unpaired_commit": 0,
        }
    )
    ambiguities = []
    pairs = []
    orphans = []
    pending = []
    refresh_times = []
    refresh_latencies = []
    invalidate_latencies = []
    commit_latencies = []
    observed_generations = []
    origin_counter = Counter()
    reward_fields = 0
    numeric_rewards = 0
    null_reward_episodes = 0
    last_t = None
    state = {"generation": None, "generation_source": None, "last_refresh_t": None}

    for index, event in enumerate(events):
        t_ms = event.get("t_ms")
        if not isinstance(t_ms, (int, float)):
            counters["unknown_event"] += 1
            orphans.append(
                {"boot": boot, "seq": index, "kind": "missing_t_ms", "event": event.get("event")}
            )
            continue
        if last_t is not None and t_ms < last_t:
            counters["rejected_out_of_order"] += 1
            ambiguities.append(
                {
                    "boot": boot,
                    "kind": "out_of_order_event_rejected",
                    "t_ms": t_ms,
                    "previous_t_ms": last_t,
                    "event": event.get("event"),
                    "detail": "boot 内时间倒退，事件被拒绝且不改变状态",
                }
            )
            continue
        last_t = t_ms
        origin_counter[str(event.get("origin"))] += 1
        kind = event.get("event")
        generation = event.get("topologyGeneration")
        if isinstance(generation, (int, float)):
            observed_generations.append(generation)

        if kind == REFRESH_EVENT:
            counters["topology_refresh"] += 1
            refresh_times.append(t_ms)
            state["last_refresh_t"] = t_ms
            if isinstance(generation, (int, float)):
                if state["generation"] is None:
                    state["generation"] = generation
                    state["generation_source"] = "refresh"
                else:
                    if generation < state["generation"]:
                        ambiguities.append(
                            {
                                "boot": boot,
                                "kind": "refresh_generation_regression",
                                "t_ms": t_ms,
                                "generation": generation,
                                "current": state["generation"],
                            }
                        )
                    elif generation > state["generation"] + 1:
                        ambiguities.append(
                            {
                                "boot": boot,
                                "kind": "refresh_generation_jump",
                                "t_ms": t_ms,
                                "generation": generation,
                                "current": state["generation"],
                            }
                        )
                    state["generation"] = max(state["generation"], generation)
            if pending:
                ambiguities.append(
                    {
                        "boot": boot,
                        "kind": "topology_refresh_with_pending_commit",
                        "t_ms": t_ms,
                        "pending": len(pending),
                    }
                )

        elif kind == INVALIDATE_EVENT:
            counters["decision_invalidated"] += 1
            if state["last_refresh_t"] is not None:
                invalidate_latencies.append(t_ms - state["last_refresh_t"])
            if pending:
                for record in pending:
                    refresh_latencies.append(t_ms - record["t_ms"])
                pending.clear()
            else:
                counters["orphan"] += 1
                orphans.append(
                    {
                        "boot": boot,
                        "t_ms": t_ms,
                        "kind": "invalidation_without_pending_decision",
                    }
                )

        elif kind == COMMIT_EVENT:
            counters["transaction_commit"] += 1
            if isinstance(generation, (int, float)):
                if state["generation"] is None:
                    state["generation"] = generation
                    state["generation_source"] = "commit_only"
                elif generation < state["generation"]:
                    ambiguities.append(
                        {
                            "boot": boot,
                            "kind": "commit_generation_behind_topology",
                            "t_ms": t_ms,
                            "generation": generation,
                            "current": state["generation"],
                        }
                    )
                elif generation > state["generation"] + 1:
                    ambiguities.append(
                        {
                            "boot": boot,
                            "kind": "commit_generation_jump",
                            "t_ms": t_ms,
                            "generation": generation,
                            "current": state["generation"],
                            "detail": "本 boot 无对应刷新事件，代次跳变无法解释",
                        }
                    )
                    state["generation"] = generation
                else:
                    state["generation"] = generation
            pending.append(
                {
                    "candidate": event.get("candidate"),
                    "t_ms": t_ms,
                    "generation": generation,
                    "seq": index,
                }
            )

        elif kind == ACTION_EVENT:
            counters["conservative_action"] += 1
            present, value = reward_summary(event)
            if present:
                reward_fields += 1
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    numeric_rewards += 1
            else:
                null_reward_episodes += 1
            if event.get("ok") is True:
                counters["applied"] += 1
            elif event.get("ok") is False:
                counters["action_failed"] += 1
            if event.get("state") in ("rolled_back", "rollback"):
                counters["rollback"] += 1

            match = None
            same_candidate = [
                record for record in pending if record["candidate"] == event.get("candidate")
            ]
            if same_candidate:
                match = same_candidate[-1]
            elif pending:
                match = pending[-1]
                ambiguities.append(
                    {
                        "boot": boot,
                        "kind": "action_candidate_mismatch",
                        "t_ms": t_ms,
                        "action_candidate": event.get("candidate"),
                        "commit_candidate": match["candidate"],
                    }
                )
            if match is None:
                counters["orphan"] += 1
                orphans.append(
                    {
                        "boot": boot,
                        "t_ms": t_ms,
                        "kind": "action_without_commit",
                        "candidate": event.get("candidate"),
                    }
                )
            else:
                pending.remove(match)
                commit_latencies.append(t_ms - match["t_ms"])
                pairs.append(
                    {
                        "boot": boot,
                        "candidate": event.get("candidate"),
                        "action": event.get("action"),
                        "commit_t_ms": match["t_ms"],
                        "applied_t_ms": t_ms,
                        "latency_ms": t_ms - match["t_ms"],
                        "commit_generation": match["generation"],
                        "action_state": event.get("state"),
                        "ok": event.get("ok"),
                        "reward": value if present else None,
                        "reward_present": present,
                    }
                )

        elif kind in ROLLBACK_EVENTS:
            counters["rollback"] += 1
            ambiguities.append(
                {
                    "boot": boot,
                    "kind": "rollback_event",
                    "t_ms": t_ms,
                    "detail": "本批次出现回滚事件，需人工核对配对",
                }
            )

        else:
            counters["unknown_event"] += 1
            counters["orphan"] += 1
            orphans.append(
                {"boot": boot, "t_ms": t_ms, "kind": "unknown_event", "event": kind}
            )

    counters["unpaired_commit"] = len(pending)
    if pending:
        for record in pending:
            ambiguities.append(
                {
                    "boot": boot,
                    "kind": "commit_without_action",
                    "t_ms": record["t_ms"],
                    "candidate": record["candidate"],
                }
            )

    # 同一时刻的提交与动作：配对顺序只由文件顺序决定，标记为歧义
    pair_by_t = {}
    for pair in pairs:
        if pair["latency_ms"] == 0:
            pair_by_t.setdefault(pair["commit_t_ms"], 0)
            pair_by_t[pair["commit_t_ms"]] += 1
    for t_ms, count in pair_by_t.items():
        ambiguities.append(
            {
                "boot": boot,
                "kind": "zero_latency_pair",
                "t_ms": t_ms,
                "pairs": count,
                "detail": "commit 与 action 同一时间戳，仅按文件顺序配对",
            }
        )

    refresh_gaps = [
        later - earlier for earlier, later in zip(refresh_times, refresh_times[1:])
    ]
    return {
        "boot": boot,
        "events": len(events),
        "origin_counts": dict(origin_counter),
        "first_t_ms": events[0].get("t_ms") if events else None,
        "last_t_ms": events[-1].get("t_ms") if events else None,
        "counters": dict(counters),
        "latencies": {
            "commit_to_applied": describe(commit_latencies),
            "pending_commit_to_invalidation": describe(refresh_latencies),
            "invalidation_since_refresh": describe(invalidate_latencies),
            "refresh_gap": describe(refresh_gaps),
        },
        "topology_generation": {
            "observed": observed_generations,
            "final": state["generation"],
            "source": state["generation_source"],
        },
        "pairs": pairs,
        "orphans": orphans,
        "ambiguities": ambiguities,
        "pending_at_end": len(pending),
        "reward": {
            "field_present": reward_fields,
            "numeric_rewards": numeric_rewards,
            "null_or_absent_episodes": null_reward_episodes,
        },
    }


def replay(events):
    boots = {}
    for event in events:
        boots.setdefault(event.get("boot"), []).append(event)
    per_boot = {}
    for boot in sorted(boots, key=lambda value: (str(value))):
        per_boot[str(boot)] = replay_boot(boot, boots[boot])
    return per_boot


# --------------------------------------------------------------------------- #
# 汇总、兼容矩阵与验收
# --------------------------------------------------------------------------- #


def compat_matrix(events):
    episodes = [event for event in events if event.get("event") == ACTION_EVENT]
    distributions = {
        "action": Counter(),
        "mode": Counter(),
        "source": Counter(),
        "confidence": Counter(),
        "learningStage": Counter(),
        "reason": Counter(),
    }
    tuples = Counter()
    by_boot = Counter()
    for episode in episodes:
        for field in distributions:
            distributions[field][str(episode.get(field))] += 1
        tuples[
            (
                episode.get("action"),
                episode.get("mode"),
                episode.get("source"),
                str(episode.get("confidence")),
                episode.get("learningStage"),
                episode.get("reason"),
            )
        ] += 1
        by_boot[str(episode.get("boot"))] += 1
    return {
        "episodes": len(episodes),
        "by_boot": dict(by_boot),
        "action": dict(distributions["action"]),
        "mode": dict(distributions["mode"]),
        "source": dict(distributions["source"]),
        "confidence": dict(distributions["confidence"]),
        "learningStage": dict(distributions["learningStage"]),
        "reason": dict(distributions["reason"]),
        "tuple_counts": [
            {
                "action": key[0],
                "mode": key[1],
                "source": key[2],
                "confidence": key[3],
                "learningStage": key[4],
                "reason": key[5],
                "count": count,
            }
            for key, count in sorted(tuples.items(), key=lambda item: -item[1])
        ],
    }


def analyze_state(rows):
    per_context = {}
    per_candidate = {}
    context_ambiguities = []
    for row in rows:
        context = row.get("context")
        candidate = row.get("candidate")
        context_entry = per_context.setdefault(
            context,
            {
                "validatedSamples": row.get("validatedSamples"),
                "candidates": [],
                "rows": 0,
            },
        )
        context_entry["rows"] += 1
        if row.get("validatedSamples") != context_entry["validatedSamples"]:
            context_ambiguities.append(
                {
                    "kind": "context_counter_conflict",
                    "context": context,
                    "values": [context_entry["validatedSamples"], row.get("validatedSamples")],
                }
            )
        if candidate not in context_entry["candidates"]:
            context_entry["candidates"].append(candidate)

        candidate_entry = per_candidate.setdefault(
            candidate,
            {
                "action": row.get("action"),
                "contexts": [],
                "attemptCount": 0,
                "successCount": 0,
                "failureCount": 0,
                "rollbackCount": 0,
                "validatedOutcomeCount": 0,
            },
        )
        candidate_entry["contexts"].append(context)
        for field in (
            "attemptCount",
            "successCount",
            "failureCount",
            "rollbackCount",
            "validatedOutcomeCount",
        ):
            value = row.get(field)
            if isinstance(value, (int, float)):
                candidate_entry[field] += value

    for candidate, entry in per_candidate.items():
        if len(set(entry["contexts"])) > 1:
            context_ambiguities.append(
                {
                    "kind": "candidate_spans_multiple_contexts",
                    "candidate": candidate,
                    "contexts": sorted(set(entry["contexts"])),
                    "detail": "candidate 与执行无法唯一关联，不能按行号或别名强连",
                }
            )
    repeated = [
        context for context, entry in per_context.items() if entry["rows"] > 1
    ]
    if repeated:
        context_ambiguities.append(
            {
                "kind": "context_level_counter_repeated_per_row",
                "contexts": repeated,
                "detail": "validatedSamples 属于上下文，不能逐行累加",
            }
        )
    context_ambiguities.append(
        {
            "kind": "no_transaction_link_to_events",
            "detail": "状态与事件分次采集，无 decision_id/transaction_id/feedback_id，禁止按别名强连",
        }
    )

    totals = {
        "contexts": len(per_context),
        "candidates": len(per_candidate),
        "rows": len(rows),
        "validatedSamples_once_per_context": sum(
            (entry["validatedSamples"] or 0) for entry in per_context.values()
        ),
        "attemptCount": sum(entry["attemptCount"] for entry in per_candidate.values()),
        "successCount": sum(entry["successCount"] for entry in per_candidate.values()),
        "failureCount": sum(entry["failureCount"] for entry in per_candidate.values()),
        "rollbackCount": sum(entry["rollbackCount"] for entry in per_candidate.values()),
        "validatedOutcomeCount": sum(
            entry["validatedOutcomeCount"] for entry in per_candidate.values()
        ),
    }
    return {
        "per_context": per_context,
        "per_candidate": per_candidate,
        "totals": totals,
        "ambiguities": context_ambiguities,
        "schema_version_present": any("schemaVersion" in row for row in rows),
        "schema_version_observed": next(
            (row["schemaVersion"] for row in rows if "schemaVersion" in row), None
        ),
    }


def acceptance(events, state_report, controlled=None):
    episodes = [event for event in events if event.get("event") == ACTION_EVENT]
    reward_fields = 0
    numeric = 0
    null_episodes = 0
    zero_values = 0
    for episode in episodes:
        present, value = reward_summary(episode)
        if not present:
            null_episodes += 1
            continue
        reward_fields += 1
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            numeric += 1
            if value == 0:
                zero_values += 1
    reward_updates = sum(
        1
        for event in events
        if any(hint in str(event.get("event", "")).lower() for hint in LEARNING_EVENT_HINTS)
        and event.get("event") != ACTION_EVENT
    )
    learning_event_hits = sum(
        1
        for event in events
        if any(hint in str(event.get("event", "")).lower() for hint in LEARNING_EVENT_HINTS)
    )
    learning_field_hits = sum(
        1 for event in events if any(field in event for field in LEARNING_FIELDS)
    )
    controlled = controlled or run_controlled_replay(events)

    schema_present = state_report["schema_version_present"]
    # 历史快照没有学习参数与调用轨迹：只能标 UNKNOWN，不能用“字段不存在”推导未变化。
    log_learning_status = "UNKNOWN"
    log_learning_detail = (
        "历史快照不含学习参数、优化器状态或参数更新调用轨迹（learning 字段命中 %d，"
        "learning 事件命中 %d）；缺失字段/事件不能推导“未变化”，历史学习参数状态不可判定"
        % (learning_field_hits, learning_event_hits)
    )
    checks = {
        "reward_is_null": reward_fields == 0,
        "valid_rewards": numeric,
        "reward_updates": reward_updates,
        "learning_params_unchanged": controlled["checks"]["missing_reward_params_unchanged"],
        "schema_version": state_report["schema_version_observed"] if schema_present else None,
    }
    failed = []
    if checks["valid_rewards"] != 0:
        failed.append("valid_rewards")
    if checks["reward_updates"] != 0:
        failed.append("reward_updates")
    if not checks["reward_is_null"]:
        failed.append("reward_is_null")
    if not controlled["all_passed"]:
        failed.append("controlled_replay")
    # 状态导出缺少 schemaVersion 时该期望既不能确认也不能证伪：记为 blocked，绝不伪造为 3。
    blocked = []
    if not schema_present:
        blocked.append("schema_version")
    elif checks["schema_version"] != SOURCE_SCHEMA_VERSION_EXPECTED:
        failed.append("schema_version")
    unknown = ["learning_params_from_logs"]
    status = "failed" if failed else ("blocked" if blocked else "passed")

    return {
        "reward_is_null": checks["reward_is_null"],
        "valid_rewards": checks["valid_rewards"],
        "reward_updates": checks["reward_updates"],
        "learning_params_unchanged": checks["learning_params_unchanged"],
        "learning_params_unchanged_source": "controlled_replay（受控回放，非历史日志推导）",
        "learning_params_logs": log_learning_status,
        "learning_params_logs_detail": log_learning_detail,
        "schema_version": checks["schema_version"],
        "schema_version_expected": SOURCE_SCHEMA_VERSION_EXPECTED,
        "schema_version_source": (
            "state export"
            if schema_present
            else "unavailable: openwrt_state.jsonl 未导出 schemaVersion 字段（README 所述 3 无法在本导出复核）"
        ),
        "learning_params_basis": (
            "受控回放：缺失奖励 0 次入口调用、参数哈希不变；显式数值零恰好 1 次更新。"
            "历史日志中的学习参数状态为 UNKNOWN（无参数与调用轨迹，不可判定）"
        ),
        "reward_evidence": {
            "episodes": len(episodes),
            "reward_field_present": reward_fields,
            "numeric_reward_values": numeric,
            "explicit_zero_values": zero_values,
            "null_or_absent": null_episodes,
            "note": "缺字段按 null 处理，绝不补零；显式 0 才计为有效数值零",
        },
        "checks": checks,
        "failed_checks": failed,
        "blocked_checks": blocked,
        "unknown_checks": unknown,
        "status": status,
        "all_passed": not failed,
    }


def build_report(events, state_rows, input_sha256=None, data_dir=None, runtime_seconds=None):
    deduped = dedupe_events(events)
    unique_events = deduped["events"]
    per_boot = replay(unique_events)

    totals = Counter()
    ambiguities = list(deduped["conflicts"])
    pairs = []
    orphans = []
    reward_evidence = Counter()
    for boot, payload in per_boot.items():
        for key, value in payload["counters"].items():
            totals[key] += value
        totals["events"] += payload["events"]
        ambiguities.extend(payload["ambiguities"])
        pairs.extend(payload["pairs"])
        orphans.extend(payload["orphans"])
        reward_evidence["field_present"] += payload["reward"]["field_present"]
        reward_evidence["numeric_rewards"] += payload["reward"]["numeric_rewards"]
        reward_evidence["null_or_absent_episodes"] += payload["reward"][
            "null_or_absent_episodes"
        ]

    totals["boots"] = len(per_boot)
    totals["commits_and_actions"] = totals["transaction_commit"] + totals["conservative_action"]
    totals["pairs"] = len(pairs)
    totals["duplicates_removed"] = deduped["duplicates"]

    state_report = analyze_state(state_rows)
    ambiguities.extend(state_report["ambiguities"])
    controlled = run_controlled_replay(unique_events)
    acceptance_report = acceptance(unique_events, state_report, controlled)

    ambiguous_kinds = Counter(item["kind"] for item in ambiguities)
    event_types = Counter(str(event.get("event")) for event in unique_events)
    origins = Counter(str(event.get("origin")) for event in unique_events)

    log_observation = {
        "source": "openwrt_events.jsonl（历史日志，只读）",
        "event_types": dict(event_types),
        "reward_evidence": dict(reward_evidence),
        "learning_field_hits": sum(
            1 for event in unique_events if any(field in event for field in LEARNING_FIELDS)
        ),
        "learning_event_hits": sum(
            1
            for event in unique_events
            if any(hint in str(event.get("event", "")).lower() for hint in LEARNING_EVENT_HINTS)
        ),
        "learning_params": "UNKNOWN",
        "learning_params_reason": (
            "历史日志没有学习参数、优化器状态或奖励调用轨迹；字段/事件缺失不能推导“未变化”"
        ),
        "note": "日志观察只说明记录里有什么，不能替代受控回放或真实设备状态",
    }
    device_state = {
        "source": "openwrt_state.jsonl（真实设备状态导出）",
        "schema_version_present": state_report["schema_version_present"],
        "schema_version": state_report["schema_version_observed"],
        "contexts": state_report["totals"]["contexts"],
        "candidates": state_report["totals"]["candidates"],
        "validatedSamples_once_per_context": state_report["totals"][
            "validatedSamples_once_per_context"
        ],
        "validatedOutcomeCount": state_report["totals"]["validatedOutcomeCount"],
        "attemptCount": state_report["totals"]["attemptCount"],
        "successCount": state_report["totals"]["successCount"],
        "learning_params": "unavailable（状态导出无学习参数）",
        "note": "真实设备状态只代表导出时刻的计数，不能替代日志观察或受控回放",
    }

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_by": "research/1.10-intelligence/realdata/openwrt_replay.py",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "runtime_seconds": runtime_seconds,
        "data_dir": str(data_dir) if data_dir else None,
        "input_sha256": input_sha256 or {},
        "dataset": {
            "events_raw": len(events),
            "events_unique": len(unique_events),
            "duplicates_removed": deduped["duplicates"],
            "boots": len(per_boot),
            "state_rows": len(state_rows),
            "event_types": dict(event_types),
            "origins": dict(origins),
        },
        "per_boot": per_boot,
        "totals": dict(totals),
        "pairs": pairs,
        "orphan_records": orphans,
        "ambiguities": ambiguities,
        "ambiguity_counts": dict(ambiguous_kinds),
        "reward_evidence": dict(reward_evidence),
        "compat_matrix": compat_matrix(unique_events),
        "state": state_report,
        "acceptance": acceptance_report,
        "evidence_sections": {
            "order": ["log_observation", "controlled_replay", "device_state"],
            "note": "三类证据分列，不得互相替代：日志观察说明记录内容，受控回放验证奖励入口契约，"
            "真实设备状态只代表导出时刻计数",
        },
        "log_observation": log_observation,
        "controlled_replay": controlled,
        "device_state": device_state,
        "independent_trials": {
            "value": None,
            "note": "commit 与 conservative.action 成对出现，不能重复计为独立试验；"
            "本批次无法从日志判定独立试验数",
        },
        "notes": [
            "按 boot 分桶回放，boot 之间 t_ms 不可比较；boot 内时间倒退的事件被拒绝。",
            "完整对象去重后回放；同一身份不同载荷记为冲突歧义。",
            "提交与动作按候选与文件顺序配对，零延迟配对标记为歧义。",
            "执行成功、未回滚、零置信度、持平电量、超时都不转换为奖励；reward 缺失保持 null。",
            "历史日志无学习参数与调用轨迹，学习参数状态显式标 UNKNOWN，禁止由字段缺失推导未变化。",
            "受控回放在唯一奖励入口计数，只对学习参数取前后哈希；缺失奖励 0 次调用，显式数值零恰好 1 次更新。",
            "状态与事件分次采集，无唯一事务关联，不做 IPS/DR/反事实收益估计。",
            "状态文件未导出 schemaVersion 字段，验收项显式标为 unavailable，不伪造为 3。",
        ],
    }


def format_totals_table(report):
    header = (
        f"{'boot':>5} {'events':>6} {'refresh':>7} {'invalid':>7} {'commit':>6} "
        f"{'action':>6} {'applied':>7} {'rollback':>8} {'orphan':>6} {'pending':>7}"
    )
    lines = [header, "-" * len(header)]
    for boot, payload in report["per_boot"].items():
        counters = payload["counters"]
        lines.append(
            f"{boot:>5} {payload['events']:>6} {counters['topology_refresh']:>7} "
            f"{counters['decision_invalidated']:>7} {counters['transaction_commit']:>6} "
            f"{counters['conservative_action']:>6} {counters['applied']:>7} "
            f"{counters['rollback']:>8} {counters['orphan']:>6} "
            f"{payload['pending_at_end']:>7}"
        )
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="回放 OpenWrt Performance Manager 私有事件与状态（聚合结果只写到仓库外）。"
    )
    parser.add_argument("--data-dir", default=str(DEFAULT_DATA_DIR))
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    args = parser.parse_args(argv)

    started = time.perf_counter()
    data_dir = Path(args.data_dir)
    events_path = data_dir / "openwrt_events.jsonl"
    state_path = data_dir / "openwrt_state.jsonl"
    if not events_path.is_file() or not state_path.is_file():
        parser.error(f"缺少输入：{events_path} 或 {state_path}")

    input_sha256 = {
        events_path.name: sha256_file(events_path),
        state_path.name: sha256_file(state_path),
    }
    events = read_jsonl(events_path)
    state_rows = read_jsonl(state_path)
    report = build_report(
        events,
        state_rows,
        input_sha256=input_sha256,
        data_dir=data_dir,
        runtime_seconds=None,
    )
    elapsed = time.perf_counter() - started
    report["runtime_seconds"] = round(elapsed, 3)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
        handle.write("\n")

    print("OpenWrt Performance Manager 私有事件回放")
    print(f"输入：{data_dir}  事件 {report['dataset']['events_raw']} 条，"
          f"去重后 {report['dataset']['events_unique']} 条，boot {report['dataset']['boots']} 个")
    print(format_totals_table(report))
    print()
    totals = report["totals"]
    print(
        "合计：refresh={topology_refresh} invalidated={decision_invalidated} "
        "commit={transaction_commit} action={conservative_action} applied={applied} "
        "rollback={rollback} orphan={orphan} 配对={pairs} 未配对提交={unpaired_commit} "
        "乱序拒绝={rejected_out_of_order}".format(**totals)
    )
    matrix = report["compat_matrix"]
    print(
        "兼容矩阵：episodes={} action={} mode={} source={} confidence={} "
        "learningStage={} reason={}".format(
            matrix["episodes"],
            matrix["action"],
            matrix["mode"],
            matrix["source"],
            matrix["confidence"],
            matrix["learningStage"],
            matrix["reason"],
        )
    )
    acceptance_report = report["acceptance"]
    print(
        "验收：reward_is_null={reward_is_null} valid_rewards={valid_rewards} "
        "reward_updates={reward_updates} learning_params_unchanged={learning_params_unchanged}"
        "（来源 {learning_params_unchanged_source}） learning_params_logs={learning_params_logs} "
        "schema_version={schema_version} status={status} all_passed={all_passed}".format(
            **acceptance_report
        )
    )
    controlled = report["controlled_replay"]
    print("受控回放：{} 场景 {}，checks={} all_passed={}".format(
        controlled["label"], len(controlled["scenarios"]),
        controlled["checks"], controlled["all_passed"],
    ))
    for scenario in controlled["scenarios"]:
        print(
            "  {scenario:<34} calls={reward_entry_calls:<3} updates={updates_applied:<3} "
            "before={learning_params_sha256_before:.12} after={learning_params_sha256_after:.12} "
            "unchanged={learning_params_unchanged}".format(**scenario)
        )
    print("歧义：", report["ambiguity_counts"] or "无")
    print(f"输出：{out_path}  耗时 {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
