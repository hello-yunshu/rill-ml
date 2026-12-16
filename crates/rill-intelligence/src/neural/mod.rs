//! Bounded, deterministic neural primitives for the v8.3 research track.
//!
//! No file I/O, evaluator types, random sources, or platform APIs are used.
//! All vectors have compile-time or configuration-bounded lengths.

pub mod canonical;
pub mod common;
pub mod history;
pub mod mlp;
pub mod pending;
pub mod pooling;
pub mod temporal;

pub use canonical::{canonical_json, canonical_json_string, sha256_hex};
pub use common::{AdaGrad, INPUT_DIM, OptimizerConfig, TrainEpochReport, UpdateOutcome};
pub use history::{
    HistoryEvent, HistoryOutcome, HistorySelection, HistoryTokenBuilder, TOKEN_DIM, Token,
};
pub use mlp::{MultiHeadMlp, MultiHeadPrediction, MultiHeadTargets, ScalarSample, TinyMlp};
pub use pending::{DEFAULT_MAX_PENDING, PendingDecision, PendingLatentCache};
pub use pooling::{
    HistoryPooler, PARAMETER_COUNT as POOLING_PARAMETER_COUNT, PoolingConfig, PoolingForward,
};
pub use temporal::{
    DecisionLatent, MAX_SEQ_LEN as TEMPORAL_MAX_SEQ_LEN, OnlineHead,
    PARAMETER_COUNT as TEMPORAL_PARAMETER_COUNT, PoolMode, TemporalConfig, TemporalEncoding,
    TemporalSample, TemporalTinyTransformer, attention_forward_calls,
};

pub(crate) use crate::tensor::xavier as tensor_xavier;
