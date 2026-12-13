//! Focused H05-H07 risk/recovery/frozen-policy reverse regressions.

use rill_ml::adaptive::{SharedLearnerConfigV1, SharedLearnerV1};
use rill_runtime::{
    AdaptiveCandidateV1, AdaptiveMethodV1, AdaptiveOutcomeV1, AdaptiveReplyV1,
    AdaptiveRuntimeConfigV1, AdaptiveRuntimeEngineV1, AdaptiveScopeV1, AdaptiveViewV1,
    DecisionReceiptV1, adaptive_decide_request_id, routing_feature_schema_v4,
};
use serde_json::Value;

fn config() -> AdaptiveRuntimeConfigV1 {
    let hash = routing_feature_schema_v4()
        .unwrap()
        .hash()
        .unwrap()
        .to_hex();
    let mut config =
        AdaptiveRuntimeConfigV1::new("h05-h07-test".into(), hash, "routing-utility-v4".into());
    config.residual_heuristic = true;
    config.configuration_sha256 = "ef".repeat(32);
    config.ttl_ms = 5_000;
    config
}

fn engine_with(config: AdaptiveRuntimeConfigV1) -> AdaptiveRuntimeEngineV1 {
    let learner = SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap();
    let engine = AdaptiveRuntimeEngineV1::new(config, learner).unwrap();
    let scope = scope();
    engine.initialize_scope(&scope, |_| Ok(())).unwrap();
    engine
}

fn scope() -> AdaptiveScopeV1 {
    AdaptiveScopeV1::new("host", "h05-h07").unwrap()
}

fn decide_rid(epoch: u64, sequence: u64) -> String {
    adaptive_decide_request_id(&scope(), epoch, sequence).unwrap()
}

fn features() -> Vec<f64> {
    let mut f = vec![
        0.4, 0.8, 1.0, 1.0, 0.3, 0.2, 0.2, 0.8, 0.5, 0.2, 0.2, 0.9, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
    ];
    refresh(&mut f);
    f
}

fn refresh(f: &mut [f64]) {
    let (d, q, _cb, _lb, t, cw, lw) = (f[0], f[1], f[2], f[3], f[4], f[5], f[6]);
    let (a, s, c, l, r) = (f[7], f[8], f[9], f[10], f[11]);
    f[12..].copy_from_slice(&[
        d * a,
        t * s,
        cw * c,
        lw * l,
        q * a,
        a * r,
        t * a,
        t * s * r,
        d * r,
        q * s,
        d * s,
        a * a,
    ]);
}

fn candidate(id: &str, f: Vec<f64>, allowed: bool) -> AdaptiveCandidateV1 {
    AdaptiveCandidateV1 {
        id: id.into(),
        allowed,
        features: f,
    }
}

fn one(id: &str) -> AdaptiveViewV1 {
    view("scenario", vec![candidate(id, features(), true)])
}

fn view(scenario: &str, candidates: Vec<AdaptiveCandidateV1>) -> AdaptiveViewV1 {
    AdaptiveViewV1 {
        scenario_id: scenario.into(),
        candidates,
    }
}

fn decide(
    engine: &AdaptiveRuntimeEngineV1,
    request_id: &str,
    now: u64,
    view: AdaptiveViewV1,
    probe: bool,
) -> DecisionReceiptV1 {
    match engine
        .handle(
            &scope(),
            request_id,
            AdaptiveMethodV1::Decide {
                view,
                probe_allowed: probe,
            },
            now,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Decision(receipt) => receipt,
        other => panic!("unexpected decide reply: {other:?}"),
    }
}

fn try_decide(
    engine: &AdaptiveRuntimeEngineV1,
    request_id: &str,
    now: u64,
    view: AdaptiveViewV1,
    probe: bool,
) -> Result<DecisionReceiptV1, rill_runtime::AdaptiveError> {
    engine
        .handle(
            &scope(),
            request_id,
            AdaptiveMethodV1::Decide {
                view,
                probe_allowed: probe,
            },
            now,
            |_| Ok(()),
        )
        .map(|reply| match reply {
            AdaptiveReplyV1::Decision(receipt) => receipt,
            other => panic!("unexpected decide reply: {other:?}"),
        })
}

fn outcome(latency: f64, timeout: bool) -> AdaptiveOutcomeV1 {
    AdaptiveOutcomeV1 {
        quality: 0.9,
        actual_cost: 0.2,
        actual_latency: latency,
        sla_timeout: timeout,
    }
}

#[allow(clippy::too_many_arguments)]
fn feedback(
    engine: &AdaptiveRuntimeEngineV1,
    request_id: &str,
    decision_id: &str,
    action_id: &str,
    reward: f64,
    outcome_time_ms: u64,
    received_ms: u64,
    outcome: AdaptiveOutcomeV1,
) -> rill_runtime::FeedbackReceiptV1 {
    match engine
        .handle(
            &scope(),
            request_id,
            AdaptiveMethodV1::Feedback {
                decision_id: decision_id.into(),
                action_id: action_id.into(),
                reward,
                outcome_time_ms,
                outcome,
                request_id: request_id.into(),
            },
            received_ms,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Feedback(receipt) => receipt,
        other => panic!("unexpected feedback reply: {other:?}"),
    }
}

#[allow(clippy::too_many_arguments)]
fn try_feedback(
    engine: &AdaptiveRuntimeEngineV1,
    request_id: &str,
    decision_id: &str,
    action_id: &str,
    reward: f64,
    outcome_time_ms: u64,
    received_ms: u64,
    outcome: AdaptiveOutcomeV1,
) -> Result<rill_runtime::FeedbackReceiptV1, rill_runtime::AdaptiveError> {
    engine
        .handle(
            &scope(),
            request_id,
            AdaptiveMethodV1::Feedback {
                decision_id: decision_id.into(),
                action_id: action_id.into(),
                reward,
                outcome_time_ms,
                outcome,
                request_id: request_id.into(),
            },
            received_ms,
            |_| Ok(()),
        )
        .map(|reply| match reply {
            AdaptiveReplyV1::Feedback(receipt) => receipt,
            other => panic!("unexpected feedback reply: {other:?}"),
        })
}

fn diagnostics(engine: &AdaptiveRuntimeEngineV1) -> Value {
    match engine
        .handle(
            &scope(),
            "diagnostics",
            AdaptiveMethodV1::Diagnostics,
            0,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Diagnostics(value) => value,
        _ => unreachable!(),
    }
}

fn query(engine: &AdaptiveRuntimeEngineV1, decision_id: &str) -> rill_runtime::QueryReceiptV1 {
    match engine
        .handle(
            &scope(),
            "query",
            AdaptiveMethodV1::Query {
                decision_id: Some(decision_id.into()),
                request_id: None,
            },
            0,
            |_| Ok(()),
        )
        .unwrap()
    {
        AdaptiveReplyV1::Query(receipt) => receipt,
        _ => unreachable!(),
    }
}

fn restore(
    engine: &AdaptiveRuntimeEngineV1,
    config: &AdaptiveRuntimeConfigV1,
) -> AdaptiveRuntimeEngineV1 {
    let bytes = serde_json::to_vec(&engine.export_snapshot().unwrap()).unwrap();
    let restored = AdaptiveRuntimeEngineV1::new(
        config.clone(),
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap(),
    )
    .unwrap();
    restored.restore_json(&bytes).unwrap();
    restored
}

fn risk_stat<'a>(diagnostics: &'a Value, action: &str) -> &'a Value {
    diagnostics["riskStats"]
        .as_array()
        .unwrap()
        .iter()
        .find(|stat| stat["actionId"] == action)
        .unwrap_or_else(|| panic!("missing risk stat for {action}: {diagnostics}"))
}

fn selected_policy_score<'a>(
    receipt: &'a DecisionReceiptV1,
    action: &str,
) -> &'a rill_runtime::DecisionRiskV1 {
    receipt
        .policy
        .as_ref()
        .unwrap()
        .scores
        .iter()
        .find(|score| score.action_id == action)
        .unwrap()
}

#[test]
fn h05_risk_is_atomic_and_survives_duplicates_cancel_expiry_out_of_order_and_restart() {
    let config = config();
    let engine = engine_with(config.clone());
    let first_request = decide_rid(1, 1);
    let first = decide(&engine, &first_request, 0, one("a"), false);
    let did1 = first.decision_id.unwrap();
    feedback(
        &engine,
        "feedback-1",
        &did1,
        "a",
        0.8,
        100,
        100,
        outcome(0.1, false),
    );
    assert_eq!(diagnostics(&engine)["riskObservationUpdates"], 1);

    let before_duplicate = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let duplicate = feedback(
        &engine,
        "feedback-1",
        &did1,
        "a",
        0.8,
        100,
        180,
        outcome(0.1, false),
    );
    assert_eq!(duplicate.state.learning_updates, 1);
    assert_eq!(diagnostics(&engine)["riskObservationUpdates"], 1);
    assert_eq!(
        serde_json::to_value(engine.export_snapshot().unwrap()).unwrap(),
        before_duplicate,
        "duplicate must not mutate risk, learner, ledger or revision"
    );
    let replay = try_decide(&engine, &first_request, 180, one("a"), false).unwrap_err();
    assert_eq!(replay.code, "decision_already_committed");

    let pending = decide(&engine, &decide_rid(1, 2), 100, one("a"), false);
    let cancel_did = pending.decision_id.unwrap();
    engine
        .handle(
            &scope(),
            "cancel-1",
            AdaptiveMethodV1::Cancel {
                decision_id: cancel_did.clone(),
                action_id: "a".into(),
            },
            150,
            |_| Ok(()),
        )
        .unwrap();
    let cancelled = try_feedback(
        &engine,
        "late-cancel",
        &cancel_did,
        "a",
        0.8,
        160,
        160,
        outcome(0.9, true),
    )
    .unwrap_err();
    assert_eq!(cancelled.code, "decision_cancelled");
    assert_eq!(diagnostics(&engine)["riskObservationUpdates"], 1);

    let second = decide(&engine, &decide_rid(1, 3), 200, one("a"), false);
    let third = decide(&engine, &decide_rid(1, 4), 300, one("a"), false);
    let did2 = second.decision_id.unwrap();
    let did3 = third.decision_id.unwrap();
    feedback(
        &engine,
        "feedback-3",
        &did3,
        "a",
        0.8,
        390,
        400,
        outcome(0.9, true),
    );
    feedback(
        &engine,
        "feedback-2-late-delivery",
        &did2,
        "a",
        0.8,
        350,
        450,
        outcome(0.1, false),
    );
    let diag = diagnostics(&engine);
    assert_eq!(diag["riskObservationUpdates"], 3);
    assert_eq!(risk_stat(&diag, "a")["observations"], 3);
    assert_eq!(risk_stat(&diag, "a")["support"], 3);
    assert_eq!(
        risk_stat(&diag, "a")["lastObservedAtMs"],
        390,
        "older event cannot move recency backwards"
    );
    assert!(query(&engine, &did3).observation.unwrap().risk_update);

    let fourth = decide(&engine, &decide_rid(1, 5), 500, one("a"), false);
    let did4 = fourth.decision_id.unwrap();
    let expired = try_feedback(
        &engine,
        "feedback-expired",
        &did4,
        "a",
        0.8,
        6_000,
        6_000,
        outcome(0.9, true),
    )
    .unwrap_err();
    assert_eq!(expired.code, "expired_decision");
    assert_eq!(diagnostics(&engine)["riskObservationUpdates"], 3);

    let restored = restore(&engine, &config);
    assert_eq!(diagnostics(&restored)["riskObservationUpdates"], 3);
    assert_eq!(diagnostics(&restored)["policyDigest"], diag["policyDigest"]);
    assert_eq!(
        risk_stat(&diagnostics(&restored), "a")["timeoutRateEwma"],
        risk_stat(&diag, "a")["timeoutRateEwma"]
    );
    assert_eq!(query(&restored, &did2).status, "committed");
}

#[test]
fn h05_same_reward_has_distinct_risk_scores_and_unknown_is_not_zero_filled() {
    let mut config = config();
    config.learning_enabled = false;
    let low = engine_with(config.clone());
    let high = engine_with(config.clone());
    for (engine, latency, timeout, prefix) in
        [(&low, 0.1, false, "low"), (&high, 0.9, true, "high")]
    {
        // Reserve before the first observed timeout can block new decisions.
        let pending = (0..4u64)
            .map(|i| {
                let now = i * 100;
                let request_id = decide_rid(1, i + 1);
                let decision = decide(engine, &request_id, now, one("a"), false);
                (i, now, decision.decision_id.unwrap())
            })
            .collect::<Vec<_>>();
        for (i, now, did) in pending {
            feedback(
                engine,
                &format!("{prefix}-f{i}"),
                &did,
                "a",
                0.8,
                now + 10,
                now + 10,
                outcome(latency, timeout),
            );
        }
    }
    let high_diag = diagnostics(&high);
    let low_predict = decide(&low, &decide_rid(1, 5), 400, one("a"), false);
    let high_predict = decide(&high, &decide_rid(1, 5), 400, one("a"), false);
    let low_score = selected_policy_score(&low_predict, "a");
    let high_score = selected_policy_score(&high_predict, "a");
    assert!(high_score.risk_penalty > low_score.risk_penalty);
    assert!(
        risk_stat(&high_diag, "a")["timeoutRateEwma"]
            .as_f64()
            .unwrap()
            > 0.99
    );
    assert!(
        risk_stat(&high_diag, "a")["latencyErrorEwma"]
            .as_f64()
            .unwrap()
            > 0.6
    );
    assert!(!low_score.blocked);

    let both = view(
        "dynamic",
        vec![
            candidate("a", features(), true),
            candidate("b", features(), true),
        ],
    );
    let decision = decide(&high, &decide_rid(1, 6), 500, both, false);
    assert_eq!(decision.action_id.as_deref(), Some("b"));
    let a = selected_policy_score(&decision, "a");
    let b = selected_policy_score(&decision, "b");
    assert!(a.blocked, "enough observed timeouts must hard-block a");
    assert!(!b.blocked);
    assert_eq!(b.observations, 0);
    assert!(b.reason.starts_with("unknown:"));
    assert!(
        b.risk_penalty == 0.0,
        "unknown is not an observed zero-risk result"
    );
    assert!(a.risk_adjusted_score < a.raw_score);
    assert_eq!(decision.decision_mode, "exploit");
}

#[test]
fn h06_recovery_does_not_bypass_risk_or_budget_and_labels_safe_exploit() {
    let mut config = config();
    config.learning_enabled = false;
    let engine = engine_with(config);
    let pending = (0..5u64)
        .map(|i| {
            let now = i * 100;
            let decision = decide(&engine, &decide_rid(1, i + 1), now, one("a"), false);
            (i, now, decision.decision_id.unwrap())
        })
        .collect::<Vec<_>>();
    for (i, now, did) in pending {
        let reward = if i < 4 { -0.5 } else { 0.5 };
        feedback(
            &engine,
            &format!("risk-recovery-f{i}"),
            &did,
            "a",
            reward,
            now + 10,
            now + 10,
            outcome(0.9, true),
        );
    }
    assert!(
        diagnostics(&engine)["recoveryUntilDecision"]
            .as_u64()
            .unwrap()
            > 0
    );
    let rejected = decide(&engine, &decide_rid(1, 6), 550, one("a"), false);
    // decisions_seen=6 is inside recovery; no probe permit means no execution.
    assert_eq!(rejected.action_id, None);
    assert_eq!(
        rejected.policy.as_ref().unwrap().defer_reason.as_deref(),
        Some("all_candidates_risk_blocked")
    );

    for step in 7..=29u64 {
        let now = 60 + step * 10;
        let receipt = decide(&engine, &decide_rid(1, step), now, one("a"), step % 16 == 1);
        assert_eq!(
            receipt.action_id, None,
            "recovery/probe must not bypass risk at step {step}"
        );
        assert_eq!(receipt.decision_mode, "defer");
    }
    assert_eq!(diagnostics(&engine)["probesInWindow"], 0);

    let both = view(
        "fallback",
        vec![
            candidate("a", features(), true),
            candidate("b", features(), true),
        ],
    );
    let fallback = decide(&engine, &decide_rid(1, 30), 360, both, false);
    assert_eq!(fallback.action_id.as_deref(), Some("b"));
    assert_eq!(fallback.decision_mode, "exploit");
    assert!(fallback.policy.as_ref().unwrap().safe_fallback);
    assert!(fallback.policy.as_ref().unwrap().recovery_active);

    let mut over_budget = features();
    over_budget[9] = 0.9;
    over_budget[2] = 0.2;
    refresh(&mut over_budget);
    let before = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let error = try_decide(
        &engine,
        &decide_rid(1, 31),
        370,
        view("budget", vec![candidate("a", over_budget, true)]),
        false,
    )
    .unwrap_err();
    assert_eq!(error.code, "admission_violation");
    assert_eq!(
        serde_json::to_value(engine.export_snapshot().unwrap()).unwrap(),
        before
    );
}

#[test]
fn h06_probe_cadence_cap_restart_and_least_supported_fairness() {
    let mut config = config();
    config.learning_enabled = false;
    let engine = engine_with(config.clone());
    let view = || {
        view(
            "probe",
            vec![
                candidate("a", features(), true),
                candidate("b", features(), true),
            ],
        )
    };
    let mut probes = Vec::new();
    let mut first_window_probes = 0usize;
    let mut restored_once = false;
    let mut active = &engine;
    let mut storage;
    for step in 1..=300u64 {
        let now = step * 1_700;
        let request = decide_rid(1, step);
        let receipt = decide(active, &request, now, view(), true);
        if receipt.decision_mode == "probe" {
            assert!((step - 1) % 16 == 0);
            probes.push(step);
            let policy = receipt.policy.as_ref().unwrap();
            let selected = policy.scores.iter().find(|score| score.selected).unwrap();
            let minimum_support = policy
                .scores
                .iter()
                .filter(|score| !score.blocked)
                .map(|score| score.support)
                .min();
            assert_eq!(Some(selected.support), minimum_support);
            if step <= 256 {
                first_window_probes += 1;
            }
        } else {
            assert_ne!(receipt.decision_mode, "defer");
        }
        if let Some(did) = receipt.decision_id {
            let action = receipt.action_id.clone().unwrap();
            feedback(
                active,
                &format!("probe-f{step}"),
                &did,
                &action,
                0.5,
                now + 1,
                now + 1,
                outcome(0.1, false),
            );
        }
        if step == 100 && !restored_once {
            storage = restore(active, &config);
            active = &storage;
            restored_once = true;
        }
    }
    assert!(restored_once);
    let first = probes
        .iter()
        .filter(|step| **step <= 256)
        .copied()
        .collect::<Vec<_>>();
    let second = probes
        .iter()
        .filter(|step| **step > 256)
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(first, (1..=241).step_by(16).collect::<Vec<_>>());
    assert_eq!(first.len(), 16);
    assert_eq!(second, vec![257, 273, 289]);
    assert_eq!(first_window_probes, 16);

    // A second short adaptive-policy run checks least-support rather than
    // merely fixed ordinal rotation: b is supported after step 1, so a must be
    // chosen at step 17 even if scores/order are unchanged.
    let fairness = engine_with(config);
    let first = decide(&fairness, &decide_rid(1, 1), 0, view(), true);
    assert_eq!(first.decision_mode, "probe");
    let first_id = first.action_id.unwrap();
    let did = first.decision_id.unwrap();
    feedback(
        &fairness,
        "fair-f1",
        &did,
        &first_id,
        0.5,
        1,
        1,
        outcome(0.1, false),
    );
    for step in 2..=17u64 {
        let now = step * 1_700;
        let receipt = decide(&fairness, &decide_rid(1, step), now, view(), true);
        if step == 17 {
            assert_eq!(receipt.decision_mode, "probe");
            assert_ne!(receipt.action_id.as_deref(), Some(first_id.as_str()));
        }
        if let Some(did) = receipt.decision_id {
            let action = receipt.action_id.clone().unwrap();
            feedback(
                &fairness,
                &format!("fair-f{step}"),
                &did,
                &action,
                0.5,
                now + 1,
                now + 1,
                outcome(0.1, false),
            );
        }
    }
}

#[test]
fn h07_frozen_weights_adapt_risk_but_frozen_policy_digest_and_output_are_stable() {
    let mut frozen_weights = config();
    frozen_weights.learning_enabled = false;
    let weights_engine = engine_with(frozen_weights.clone());
    let mut frozen_policy = config();
    frozen_policy.learning_enabled = false;
    frozen_policy.frozen_policy = true;
    let policy_engine = engine_with(frozen_policy.clone());
    let initial_policy_digest = diagnostics(&policy_engine)["policyDigest"].clone();

    for i in 0..10u64 {
        let now = i * 100;
        let reward = if i < 5 { -0.5 } else { 0.5 };
        for (engine, prefix) in [(&weights_engine, "weights"), (&policy_engine, "policy")] {
            let decision = decide(engine, &decide_rid(1, i + 1), now, one("a"), false);
            let did = decision.decision_id.unwrap();
            feedback(
                engine,
                &format!("{prefix}-f{i}"),
                &did,
                "a",
                reward,
                now + 10,
                now + 10,
                outcome(0.2, false),
            );
        }
    }
    let weights_diag = diagnostics(&weights_engine);
    let policy_diag = diagnostics(&policy_engine);
    assert_eq!(weights_diag["learningUpdates"], 0);
    assert!(weights_diag["riskObservationUpdates"].as_u64().unwrap() > 0);
    assert!(weights_diag["recoveryUntilDecision"].as_u64().unwrap() > 0);
    assert_ne!(weights_diag["policyDigest"], initial_policy_digest);
    assert_eq!(policy_diag["learningUpdates"], 0);
    assert_eq!(policy_diag["riskObservationUpdates"], 0);
    assert_eq!(policy_diag["riskBuckets"], 0);
    assert_eq!(policy_diag["recoveryUntilDecision"], 0);
    assert_eq!(policy_diag["policyDigest"], initial_policy_digest);
    assert_eq!(
        policy_diag["revision"], 20,
        "ten decide/feedback pairs still commit ledger revisions"
    );

    // Same verified initial state, logical time, view and permit produce the
    // same frozen-policy decision and score explanation after restore.
    let restored_a = restore(&policy_engine, &frozen_policy);
    let restored_b = restore(&policy_engine, &frozen_policy);
    let view = one("a");
    let deterministic_request = decide_rid(1, 11);
    let a = decide(
        &restored_a,
        &deterministic_request,
        1_100,
        view.clone(),
        true,
    );
    let b = decide(&restored_b, &deterministic_request, 1_100, view, true);
    assert_eq!(a.action_id, b.action_id);
    assert_eq!(a.decision_mode, b.decision_mode);
    assert_eq!(a.policy, b.policy);

    let mut online = config();
    online.learning_enabled = true;
    let online_engine = engine_with(online);
    let decision = decide(&online_engine, &decide_rid(1, 1), 0, one("a"), false);
    let did = decision.decision_id.unwrap();
    feedback(
        &online_engine,
        "online-f1",
        &did,
        "a",
        0.8,
        10,
        10,
        outcome(0.2, false),
    );
    assert_eq!(diagnostics(&online_engine)["learningUpdates"], 1);
}

#[test]
fn h16_native_math_positive_and_negative_controls() {
    use rill_ml::adaptive::SharedLearnerConfigV1;

    let config = SharedLearnerConfigV1 {
        learning_rate: 0.1,
        l2: 0.0,
        huber_delta: None,
        adagrad: false,
    };
    let mut learner = SharedLearnerV1::new(1, config).unwrap();
    let before = learner.predict(&[1.0]).unwrap();
    learner.learn_weighted(&[1.0], 1.0, 1.0).unwrap();
    let after = learner.predict(&[1.0]).unwrap();
    assert!(after > before, "positive control must move toward target");
    assert!((after - 1.0).abs() < (before - 1.0).abs());

    let committed = learner.to_json().unwrap();
    let updates = learner.learning_updates();
    assert!(learner.learn_weighted(&[1.0], 1.0, -1.0).is_err());
    assert!(learner.learn_weighted(&[f64::NAN], 1.0, 1.0).is_err());
    learner.learn_weighted(&[1.0], 1.0, 0.0).unwrap();
    assert_eq!(learner.to_json().unwrap(), committed);
    assert_eq!(learner.learning_updates(), updates);
}

#[test]
fn h05_legacy_partition_without_risk_fields_restores_without_fabricated_observations() {
    use sha2::{Digest, Sha256};

    let config = config();
    let engine = engine_with(config.clone());
    let decision = decide(&engine, &decide_rid(1, 1), 0, one("a"), false);
    let did = decision.decision_id.unwrap();
    feedback(
        &engine,
        "legacy-f1",
        &did,
        "a",
        0.5,
        10,
        10,
        outcome(0.1, false),
    );
    let mut value = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    {
        let partition = &mut value["partitions"][0][1];
        let object = partition.as_object_mut().unwrap();
        object.remove("riskStats");
        object.remove("actionSupport");
        object.remove("riskObservationUpdates");
        for record in object
            .get_mut("records")
            .unwrap()
            .as_object_mut()
            .unwrap()
            .values_mut()
        {
            record.as_object_mut().unwrap().remove("riskUpdate");
        }
        object.insert("durableSha256".into(), Value::String(String::new()));
    }
    // Match restore's typed normalization before calculating either digest.
    let typed: rill_runtime::AdaptiveRuntimeSnapshotV1 =
        serde_json::from_value(value.clone()).unwrap();
    value = serde_json::to_value(typed).unwrap();
    let partition = &mut value["partitions"][0][1];
    let partition_bytes = serde_json::to_vec(partition).unwrap();
    let canonical_partition: Value = serde_json::from_slice(&partition_bytes).unwrap();
    let partition_bytes = serde_json::to_vec(&canonical_partition).unwrap();
    let partition_digest = format!("{:x}", Sha256::digest(&partition_bytes));
    partition
        .as_object_mut()
        .unwrap()
        .insert("durableSha256".into(), Value::String(partition_digest));

    let body = serde_json::json!({
        "formatVersion": value["formatVersion"],
        "modelIdentity": value["modelIdentity"],
        "featureSchemaHash": value["featureSchemaHash"],
        "rewardSpec": value["rewardSpec"],
        "encoderId": value["encoderId"],
        "encoderVersion": value["encoderVersion"],
        "projectionHash": value["projectionHash"],
        "configurationSha256": value["configurationSha256"],
        "partitions": value["partitions"],
    });
    let body_bytes = serde_json::to_vec(&body).unwrap();
    let canonical: Value = serde_json::from_slice(&body_bytes).unwrap();
    let snapshot_bytes = serde_json::to_vec(&canonical).unwrap();
    let checksum = format!("{:x}", Sha256::digest(&snapshot_bytes));
    value["checksumSha256"] = Value::String(checksum);
    let bytes = serde_json::to_vec(&value).unwrap();

    let restored = AdaptiveRuntimeEngineV1::new(
        config,
        SharedLearnerV1::new(24, SharedLearnerConfigV1::default()).unwrap(),
    )
    .unwrap();
    restored.restore_json(&bytes).unwrap();
    let diagnostics = diagnostics(&restored);
    assert_eq!(diagnostics["learningUpdates"], 1);
    assert_eq!(diagnostics["riskObservationUpdates"], 0);
    assert_eq!(diagnostics["riskBuckets"], 0);
    assert_eq!(query(&restored, &did).status, "committed");
}

#[test]
fn h05_dynamic_action_policy_buckets_are_bounded() {
    let mut config = config();
    config.learning_enabled = false;
    let engine = engine_with(config);
    for index in 0..300u64 {
        let id = format!("dynamic-{index}");
        let now = index * 10;
        let decision = decide(&engine, &decide_rid(1, index + 1), now, one(&id), false);
        let did = decision.decision_id.unwrap();
        feedback(
            &engine,
            &format!("dynamic-f-{index}"),
            &did,
            &id,
            0.5,
            now + 1,
            now + 1,
            outcome(0.1, false),
        );
    }
    let diagnostics = diagnostics(&engine);
    assert_eq!(diagnostics["riskObservationUpdates"], 300);
    assert!(diagnostics["riskBuckets"].as_u64().unwrap() <= 256);
    let snapshot = serde_json::to_value(engine.export_snapshot().unwrap()).unwrap();
    let partition = &snapshot["partitions"][0][1];
    assert!(partition["actionSupport"].as_object().unwrap().len() <= 256);
}

#[test]
fn h16_dynamic_unknown_rename_permutation_exact_tie_and_duplicate_ids() {
    let engine = engine_with(config());
    let mut distinct = features();
    distinct[0] = 0.7;
    refresh(&mut distinct);
    let original = view(
        "rename",
        vec![
            candidate("a", features(), true),
            candidate("b", distinct.clone(), true),
        ],
    );
    let first = decide(&engine, &decide_rid(1, 1), 0, original, false);
    let selected_original = first.action_id.unwrap();

    let renamed = view(
        "renamed",
        vec![
            candidate("x-b", distinct, true),
            candidate("x-a", features(), true),
        ],
    );
    let second = decide(&engine, &decide_rid(1, 2), 0, renamed, false);
    let selected_renamed = second.action_id.unwrap();
    let expected = if selected_original == "a" {
        "x-a"
    } else {
        "x-b"
    };
    assert_eq!(
        selected_renamed, expected,
        "feature-based ranking survives rename/reorder"
    );

    let tied = view(
        "tie",
        vec![
            candidate("a", features(), true),
            candidate("b", features(), true),
            candidate("new", features(), true),
        ],
    );
    let tie = decide(&engine, &decide_rid(1, 3), 0, tied, false);
    assert!(tie.policy.as_ref().unwrap().exact_score_tie);
    assert_eq!(tie.policy.as_ref().unwrap().scores.len(), 3);
    assert!(
        tie.policy
            .as_ref()
            .unwrap()
            .scores
            .iter()
            .all(|score| score.observations == 0)
    );

    let duplicate = view(
        "duplicate",
        vec![
            candidate("same", features(), true),
            candidate("same", features(), true),
        ],
    );
    let error = try_decide(&engine, &decide_rid(1, 4), 0, duplicate, false).unwrap_err();
    assert_eq!(error.code, "invalid_action_id");

    let forbidden = view("forbidden", vec![candidate("new", features(), false)]);
    let defer = decide(&engine, &decide_rid(1, 5), 0, forbidden, true);
    assert_eq!(defer.action_id, None);
    assert_eq!(defer.decision_mode, "defer");
    assert_eq!(
        defer.policy.unwrap().defer_reason.as_deref(),
        Some("no_allowed_action")
    );
}
