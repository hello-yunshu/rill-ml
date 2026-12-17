//! Policy registry: maps frozen protocol candidate ids to implementations.

use rill_intelligence::neural::TemporalTinyTransformer;

use crate::env::Family;
use crate::neural_policy::{
    HistoryVariant, MlpMode, MultiHeadPolicy, PoolingPolicy, SslTransferPolicy, TinyMlpPolicy,
    TransformerPolicy, build_neural_policies,
};
use crate::policy::{
    ActionEwmaExpert, ContextEwmaExpert, DiscountedLinUcb, Exp4Fusion, Expert, ExpertPolicy,
    GatingFusion, LinearResidual, Policy, ResidualFusion, SharedExpert, StrongSimple,
};
use crate::protocol::Protocol;
use crate::rng::{STREAM_MODEL, derive};

pub struct PolicyConfig {
    pub seed: u64,
    pub learning_rate: f64,
    pub epsilon: f64,
    pub temperature: f64,
    pub weights: [f64; 4],
    pub transformer_parameters: Option<Vec<f64>>,
    pub pretrained_projection: Option<(Vec<f64>, Vec<f64>, Vec<f64>)>,
    pub mlp_hidden: usize,
}

impl PolicyConfig {
    pub fn from_protocol(protocol: &Protocol, seed: u64) -> Self {
        Self {
            seed,
            learning_rate: 0.01,
            epsilon: protocol.exploration.epsilon,
            temperature: protocol.exploration.temperature,
            weights: protocol.objective_weights,
            transformer_parameters: None,
            pretrained_projection: None,
            mlp_hidden: 16,
        }
    }
}

pub fn make_policy(id: &str, config: &PolicyConfig) -> Result<Box<dyn Policy>, String> {
    let temperature = config.temperature;
    let epsilon = config.epsilon;
    let experts = || -> [Box<dyn Expert>; 4] {
        [
            Box::new(SharedExpert::new()),
            Box::new(ActionEwmaExpert::new()),
            Box::new(ContextEwmaExpert::new()),
            Box::new(StrongSimple::new(0.0, temperature)),
        ]
    };
    Ok(match id {
        "shared" => Box::new(ExpertPolicy::new(
            "shared",
            SharedExpert::new(),
            epsilon,
            temperature,
        )),
        "action_ewma" => Box::new(ExpertPolicy::new(
            "action_ewma",
            ActionEwmaExpert::new(),
            epsilon,
            temperature,
        )),
        "context_ewma" => Box::new(ExpertPolicy::new(
            "context_ewma",
            ContextEwmaExpert::new(),
            epsilon,
            temperature,
        )),
        "strong_simple" => Box::new(ExpertPolicy::new(
            "strong_simple",
            StrongSimple::new(epsilon, temperature),
            epsilon,
            temperature,
        )),
        "exp4" => Box::new(Exp4Fusion::new(experts(), epsilon, temperature, 0.05, 0.02)),
        "gating" => Box::new(GatingFusion::new(
            experts(),
            epsilon,
            temperature,
            0.05,
            0.02,
        )),
        "residual_fusion" => Box::new(ResidualFusion::new(epsilon, temperature)),
        "linear_residual" => Box::new(LinearResidual::new(epsilon, temperature)),
        "discounted_linucb" => Box::new(DiscountedLinUcb::new(0.5, epsilon, temperature)),
        "tiny_mlp_direct" => Box::new(TinyMlpPolicy::new(
            "tiny_mlp_direct",
            MlpMode::Direct,
            config.mlp_hidden,
            config.seed,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "tiny_mlp_residual" => Box::new(TinyMlpPolicy::new(
            "tiny_mlp_residual",
            MlpMode::Residual,
            config.mlp_hidden,
            config.seed ^ 0x55,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "tiny_mlp_replay" => Box::new(
            TinyMlpPolicy::new(
                "tiny_mlp_replay",
                MlpMode::Direct,
                16,
                config.seed,
                config.learning_rate,
                epsilon,
                temperature,
            )?
            .with_replay(256),
        ),
        "tiny_mlp_anchor" => Box::new(
            TinyMlpPolicy::new(
                "tiny_mlp_anchor",
                MlpMode::Direct,
                16,
                config.seed,
                config.learning_rate,
                epsilon,
                temperature,
            )?
            .with_anchor(0.002),
        ),
        "mlp_capacity_small" => Box::new(TinyMlpPolicy::new(
            "mlp_capacity_small",
            MlpMode::Residual,
            24,
            config.seed ^ 0x55,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "mlp_capacity_large" => Box::new(TinyMlpPolicy::new(
            "mlp_capacity_large",
            MlpMode::Residual,
            64,
            config.seed ^ 0x55,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "mlp_capacity_xl" => Box::new(TinyMlpPolicy::new(
            "mlp_capacity_xl",
            MlpMode::Residual,
            128,
            config.seed ^ 0x55,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "mlp_capacity_max" => Box::new(TinyMlpPolicy::new(
            "mlp_capacity_max",
            MlpMode::Residual,
            192,
            config.seed ^ 0x55,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "tiny_mlp_residual_ms" => Box::new(residual_variant(
            config,
            "tiny_mlp_residual_ms",
            40,
            HistoryVariant::MultiScale,
        )?),
        "tiny_mlp_residual_gate" => Box::new(residual_variant(
            config,
            "tiny_mlp_residual_gate",
            40,
            HistoryVariant::ErrorGate,
        )?),
        "tiny_mlp_residual_drift" => Box::new(residual_variant(
            config,
            "tiny_mlp_residual_drift",
            40,
            HistoryVariant::Drift,
        )?),
        "tiny_mlp_residual_combo" => Box::new(residual_variant(
            config,
            "tiny_mlp_residual_combo",
            40,
            HistoryVariant::Combo,
        )?),
        "pooling" => Box::new(PoolingPolicy::new(
            config.seed ^ 0x99,
            config.learning_rate,
            epsilon,
            temperature,
        )?),
        "transformer_t0" => Box::new(transformer(config, 0)?),
        "transformer_t1" => Box::new(transformer(config, 1)?),
        "transformer_t2" => Box::new(transformer(config, 2)?),
        "transformer_t3" => Box::new(transformer(config, 3)?),
        "multihead_mlp" => Box::new(MultiHeadPolicy::new(
            config.seed ^ 0x1234,
            config.learning_rate,
            epsilon,
            temperature,
            config.weights,
        )?),
        "ssl_transfer" => {
            let mut policy = SslTransferPolicy::new(config.seed, true, true, epsilon, temperature);
            if let Some((projection, bias, readout)) = &config.pretrained_projection {
                policy.projection = projection.clone();
                policy.bias = bias.clone();
                policy.readout = readout.clone();
            }
            Box::new(policy)
        }
        "ssl_frozen" => {
            let mut policy =
                SslTransferPolicy::new(config.seed, false, false, epsilon, temperature);
            if let Some((projection, bias, readout)) = &config.pretrained_projection {
                policy.projection = projection.clone();
                policy.bias = bias.clone();
                policy.readout = readout.clone();
            }
            Box::new(policy)
        }
        other => return Err(format!("unknown candidate {other}")),
    })
}

fn residual_variant(
    config: &PolicyConfig,
    id: &'static str,
    hidden: usize,
    variant: HistoryVariant,
) -> Result<TinyMlpPolicy, String> {
    Ok(TinyMlpPolicy::new(
        id,
        MlpMode::Residual,
        hidden,
        config.seed ^ 0x55,
        config.learning_rate,
        config.epsilon,
        config.temperature,
    )?
    .with_variant(variant))
}

fn transformer(config: &PolicyConfig, variant: u8) -> Result<TransformerPolicy, String> {
    let mut policy = TransformerPolicy::new(
        match variant {
            0 => "transformer_t0",
            1 => "transformer_t1",
            2 => "transformer_t2",
            _ => "transformer_t3",
        },
        variant,
        config.seed,
        config.learning_rate,
        config.epsilon,
        config.temperature,
    )?;
    if let Some(parameters) = &config.transformer_parameters {
        policy.model.load_parameters(parameters)?;
        if variant == 2 {
            policy.head = Some(policy.model.online_head()?);
        }
    }
    Ok(policy)
}

/// Self-supervised pretraining over exogenous context streams: a linear
/// encoder/decoder predicts the next observation. No reward is used.
pub fn pretrain_ssl(
    families: &[Family],
    split: &str,
    seed: u64,
    steps: u64,
    weights: &[f64; 4],
    base: Option<&SslTransferPolicy>,
) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
    let mut policy = match base {
        Some(existing) => {
            let mut clone = SslTransferPolicy::new(seed, true, false, 0.05, 0.2);
            clone.projection = existing.projection.clone();
            clone.bias = existing.bias.clone();
            clone.readout = existing.readout.clone();
            clone
        }
        None => SslTransferPolicy::new(seed, true, false, 0.05, 0.2),
    };
    let mut produced = 0u64;
    let mut stream = 0u64;
    while produced < steps {
        for family in families {
            let trajectory_seed = derive(seed, STREAM_MODEL, 9000 + stream);
            let mut sim = crate::env::Sim::new(*family, split, trajectory_seed, weights)?;
            let steps_here = 384.min(steps - produced);
            for _ in 0..steps_here {
                let observation = sim.observe();
                let action = 0;
                let result = sim.step(action)?;
                let context: [f64; 18] = observation.features[..18].try_into().unwrap();
                let next: [f64; 18] = result.observation.features[..18].try_into().unwrap();
                policy.observe_next(&context, &next, 0.002);
                produced += 1;
            }
            stream += 1;
            if produced >= steps {
                break;
            }
        }
    }
    Ok((policy.projection, policy.bias, policy.readout))
}

/// Shared transformer pretraining: one pass of supervised utility learning with
/// a uniform behaviour policy, then frozen initial weights for T0-T3.
pub fn pretrain_transformer(
    families: &[Family],
    split: &str,
    seed: u64,
    steps: u64,
    weights: &[f64; 4],
) -> Result<Vec<f64>, String> {
    let mut model = TemporalTinyTransformer::new(seed)?;
    let mut produced = 0u64;
    let mut stream = 0u64;
    while produced < steps {
        for family in families {
            let trajectory_seed = derive(seed, STREAM_MODEL, 7000 + stream);
            let mut sim = crate::env::Sim::new(*family, split, trajectory_seed, weights)?;
            let steps_here = 384.min(steps - produced);
            let mut history: Vec<(u64, [f64; 24], f64)> = Vec::new();
            for step in 0..steps_here {
                let observation = sim.observe();
                let legal = observation.legal_indices();
                let action = legal[(step as usize * 7 + stream as usize) % legal.len()];
                let result = sim.step(action)?;
                let mut historical = observation.features;
                for slot in 18..24 {
                    historical[slot] = 0.0;
                }
                historical[18 + action] = 1.0;
                let mut tokens: Vec<Vec<f64>> = Vec::new();
                for (_, context, utility) in history.iter().rev().take(7).rev() {
                    let mut token = vec![0.0; 36];
                    token[..24].copy_from_slice(context);
                    token[32] = 1.0;
                    token[28] = (utility / 2.0).clamp(0.0, 1.0);
                    tokens.push(token);
                }
                let mut query = vec![0.0; 36];
                query[..24].copy_from_slice(&historical);
                query[33] = 1.0;
                tokens.push(query);
                model.train_one(&tokens, result.utility, 1.0)?;
                history.push((step, historical, result.utility));
                if history.len() > 32 {
                    history.remove(0);
                }
                produced += 1;
            }
            let _ = weights;
            stream += 1;
            if produced >= steps {
                break;
            }
        }
    }
    Ok(model.parameters().to_vec())
}

pub fn all_candidate_ids() -> Vec<&'static str> {
    vec![
        "shared",
        "action_ewma",
        "context_ewma",
        "strong_simple",
        "exp4",
        "gating",
        "residual_fusion",
        "linear_residual",
        "discounted_linucb",
        "tiny_mlp_direct",
        "tiny_mlp_residual",
        "pooling",
        "transformer_t0",
        "transformer_t1",
        "transformer_t2",
        "transformer_t3",
        "multihead_mlp",
        "ssl_transfer",
    ]
}

pub fn build_all_neural(
    seed: u64,
    learning_rate: f64,
    epsilon: f64,
    temperature: f64,
    weights: [f64; 4],
) -> Result<Vec<Box<dyn Policy>>, String> {
    build_neural_policies(seed, learning_rate, epsilon, temperature, weights)
}
