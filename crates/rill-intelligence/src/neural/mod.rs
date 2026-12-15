//! Bounded, deterministic neural primitives for the v8.3 research track.
//!
//! No file I/O, evaluator types, random sources, or platform APIs are used.
//! All vectors have compile-time or configuration-bounded lengths.

pub mod canonical;
pub mod common;
pub mod history;
pub mod history_pooling;
pub mod mlp;
pub mod pending;
pub mod semantics;
pub mod temporal;

pub use canonical::{canonical_json, canonical_json_string, sha256_hex};
pub use common::{AdaGrad, INPUT_DIM, OptimizerConfig, TrainEpochReport, UpdateOutcome};
pub use history::{
    HistoryEvent, HistoryOutcome, HistorySelection, HistoryTokenBuilder, TOKEN_DIM, Token,
};
pub use history_pooling::{
    HistoryPooling, PARAMETER_COUNT as HISTORY_POOLING_PARAMETER_COUNT,
    PROJECTION_DIM as HISTORY_POOLING_PROJECTION_DIM, PoolingEncoding, PoolingSample,
};
pub use mlp::{MultiHeadMlp, MultiHeadPrediction, MultiHeadTargets, ScalarSample, TinyMlp};
pub use pending::{DEFAULT_MAX_PENDING, PendingDecision, PendingLatentCache};
pub use semantics::{
    Architecture, HISTORY_VERSION_DUAL16, OutputMode, PRIOR_HEURISTIC_V4,
    PRIOR_HEURISTIC_V4_SHA256, ResearchSemantics,
};
pub use temporal::{
    DecisionBinding, DecisionLatent, MAX_SEQ_LEN as TEMPORAL_MAX_SEQ_LEN, OnlineHead,
    PARAMETER_COUNT as TEMPORAL_PARAMETER_COUNT, PoolMode, TemporalConfig, TemporalEncoding,
    TemporalSample, TemporalTinyTransformer,
};

pub(crate) use crate::tensor::xavier as tensor_xavier;
