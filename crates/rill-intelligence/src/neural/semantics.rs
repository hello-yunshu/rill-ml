use serde::{Deserialize, Serialize};

use super::canonical::sha256_hex;

pub const HISTORY_VERSION_DUAL16: &str = "dual16";
pub const PRIOR_HEURISTIC_V4: &str = "heuristic-v4";
/// Canonical definition of `routing_heuristic_v4`, including its exact input
/// contract. This binds the prior implementation rather than a policy name.
pub const PRIOR_HEURISTIC_V4_SHA256: &str =
    "d04341ce92b4dfe4b551be90e18921ff9948d36111d97725bd1db77b4d326699";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OutputMode {
    Direct,
    Residual,
}

impl OutputMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "direct" => Ok(Self::Direct),
            "residual" => Ok(Self::Residual),
            other => Err(format!(
                "unsupported outputMode {other}; expected direct|residual"
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Residual => "residual",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Architecture {
    #[serde(rename = "temporal")]
    Temporal,
    #[serde(rename = "pooling")]
    Pooling,
}

impl Architecture {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Temporal => "temporal",
            Self::Pooling => "pooling",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ResearchSemantics {
    pub architecture: String,
    pub architecture_version: String,
    pub token_version: String,
    pub history_version: String,
    pub output_mode: String,
    pub prior_id: Option<String>,
    pub prior_sha256: Option<String>,
    pub representation: String,
}

impl ResearchSemantics {
    pub fn temporal(output_mode: OutputMode, representation: &str) -> Result<Self, String> {
        if !matches!(representation, "query" | "mean" | "lastHistory") {
            return Err(format!(
                "representation {representation} has no matching temporal trainer/runtime support"
            ));
        }
        Self::new(
            Architecture::Temporal,
            output_mode,
            representation,
            "temporal-v1",
        )
    }

    pub fn pooling(output_mode: OutputMode) -> Result<Self, String> {
        Self::new(
            Architecture::Pooling,
            output_mode,
            "noAttentionPool",
            "history-pooling-v1",
        )
    }

    fn new(
        architecture: Architecture,
        output_mode: OutputMode,
        representation: &str,
        architecture_version: &str,
    ) -> Result<Self, String> {
        let (prior_id, prior_sha256) = match output_mode {
            OutputMode::Direct => (None, None),
            OutputMode::Residual => (
                Some(PRIOR_HEURISTIC_V4.to_owned()),
                Some(prior_definition_sha256()),
            ),
        };
        Ok(Self {
            architecture: architecture.as_str().to_owned(),
            architecture_version: architecture_version.to_owned(),
            token_version: HISTORY_VERSION_DUAL16.to_owned(),
            history_version: HISTORY_VERSION_DUAL16.to_owned(),
            output_mode: output_mode.as_str().to_owned(),
            prior_id,
            prior_sha256,
            representation: representation.to_owned(),
        })
    }

    pub fn validate(&self) -> Result<(), String> {
        if self.architecture_version.is_empty()
            || self.token_version != HISTORY_VERSION_DUAL16
            || self.history_version != HISTORY_VERSION_DUAL16
        {
            return Err("unsupported architecture/token/history version".into());
        }
        let output = OutputMode::parse(&self.output_mode)?;
        match output {
            OutputMode::Direct => {
                if self.prior_id.is_some() || self.prior_sha256.is_some() {
                    return Err("direct output mode forbids priorId/priorSha256".into());
                }
            }
            OutputMode::Residual => {
                if self.prior_id.as_deref() != Some(PRIOR_HEURISTIC_V4) {
                    return Err("residual priorId does not match heuristic-v4".into());
                }
                if self.prior_sha256.as_deref() != Some(PRIOR_HEURISTIC_V4_SHA256) {
                    return Err("residual priorSha256 does not match the executable prior".into());
                }
            }
        }
        match self.architecture.as_str() {
            "temporal" => {
                if self.architecture_version != "temporal-v1"
                    || !matches!(
                        self.representation.as_str(),
                        "query" | "mean" | "lastHistory"
                    )
                {
                    return Err("unsupported temporal architecture or representation".into());
                }
            }
            "pooling" => {
                if self.architecture_version != "history-pooling-v1"
                    || self.representation != "noAttentionPool"
                {
                    return Err("pooling requires architectureVersion=history-pooling-v1 and representation=noAttentionPool".into());
                }
            }
            other => return Err(format!("unsupported architecture {other}")),
        }
        Ok(())
    }

    pub fn output_mode(&self) -> Result<OutputMode, String> {
        self.validate()?;
        OutputMode::parse(&self.output_mode)
    }

    pub fn prior(
        &self,
        features: &[f64],
        heuristic: impl FnOnce(&[f64]) -> f64,
    ) -> Result<f64, String> {
        match self.output_mode()? {
            OutputMode::Direct if features.is_empty() => Ok(0.0),
            OutputMode::Direct => {
                if features.len() != 24 {
                    Err(
                        "direct prior requires the canonical zero without feature evaluation"
                            .into(),
                    )
                } else {
                    Ok(0.0)
                }
            }
            OutputMode::Residual => {
                if features.len() != 24 || features.iter().any(|v| !v.is_finite()) {
                    return Err("residual prior requires 24 finite features".into());
                }
                let prior = heuristic(features);
                if !prior.is_finite() {
                    return Err("residual prior is non-finite".into());
                }
                Ok(prior)
            }
        }
    }

    pub fn prediction(&self, learned: f64, prior: f64) -> Result<f64, String> {
        if !learned.is_finite() || !prior.is_finite() {
            return Err("prediction requires finite learned output and prior".into());
        }
        let prediction = match self.output_mode()? {
            OutputMode::Direct if prior != 0.0 => {
                return Err("direct prediction cannot add a nonzero prior".into());
            }
            OutputMode::Direct => learned,
            OutputMode::Residual => learned + prior,
        };
        if !prediction.is_finite() {
            return Err("canonical prediction overflowed".into());
        }
        Ok(prediction)
    }

    pub fn residual_target(&self, reward: f64, prior: f64) -> Result<f64, String> {
        if !reward.is_finite() || !prior.is_finite() {
            return Err("target requires finite reward and prior".into());
        }
        let target = match self.output_mode()? {
            OutputMode::Direct if prior != 0.0 => {
                return Err("direct target cannot subtract a prior".into());
            }
            OutputMode::Direct => reward,
            OutputMode::Residual => reward - prior,
        };
        if !target.is_finite() {
            return Err("canonical target overflowed".into());
        }
        Ok(target)
    }

    pub fn digest(&self) -> Result<String, String> {
        self.validate()?;
        Ok(sha256_hex(&super::canonical::canonical_json(self)?))
    }
}

fn prior_definition_sha256() -> String {
    // A stable description of the executable formula. It intentionally does
    // not depend on source path, compiler, or the runtime crate.
    sha256_hex(
        b"routing_heuristic_v4|f64|ability=clamp(0.67+0.75*f7-0.67*f0+0.44*f4*(f8-0.5),0,1);ability*f11-f5*f9-f6*f10-0.7*max(0,f1-(0.67+0.75*f7-0.67*f0+0.44*f4*(f8-0.5)))",
    )
}

pub fn validated_prior_definition_sha256() -> &'static str {
    // Keep the public constant honest if the formula text is ever edited.
    let actual = prior_definition_sha256();
    assert_eq!(actual, PRIOR_HEURISTIC_V4_SHA256);
    PRIOR_HEURISTIC_V4_SHA256
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn direct_and_residual_follow_exactly_one_prior_operation() {
        let direct = ResearchSemantics::temporal(OutputMode::Direct, "query").unwrap();
        let residual = ResearchSemantics::temporal(OutputMode::Residual, "query").unwrap();
        assert_eq!(direct.prior_id, None);
        assert_eq!(direct.prior_sha256, None);
        assert!(direct.validate().is_ok());
        assert_eq!(direct.prediction(0.4, 0.0).unwrap(), 0.4);
        assert_eq!(direct.residual_target(0.6, 0.0).unwrap(), 0.6);
        assert!(direct.prediction(0.4, 0.1).is_err());

        let p = 0.4;
        let r = 0.6;
        let g = 0.1;
        let target = residual.residual_target(r, p).unwrap();
        let prediction = residual.prediction(g, p).unwrap();
        assert_eq!(target, 0.19999999999999996);
        assert_eq!(prediction, 0.5);
        assert!((g - target - (-0.1)).abs() < 1e-15);
    }

    #[test]
    fn mismatched_or_unsupported_semantics_fail_closed() {
        let mut residual = ResearchSemantics::pooling(OutputMode::Residual).unwrap();
        residual.prior_sha256 = Some("b".repeat(64));
        assert!(residual.validate().is_err());
        let mut direct = ResearchSemantics::pooling(OutputMode::Direct).unwrap();
        direct.prior_id = Some(PRIOR_HEURISTIC_V4.into());
        assert!(direct.validate().is_err());
        assert!(ResearchSemantics::temporal(OutputMode::Direct, "last").is_err());
        let mut pooling = ResearchSemantics::pooling(OutputMode::Direct).unwrap();
        pooling.representation = "mean".into();
        assert!(pooling.validate().is_err());
    }
}
