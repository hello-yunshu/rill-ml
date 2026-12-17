//! Bounded pure-Rust intelligence primitives for the 1.10 intelligence track.
//!
//! The types here are deliberately independent of evaluator data, file I/O,
//! networking and random number generation. Runtime integration owns policy
//! authorization, transactions, persistence and evidence counters.

// Numeric kernels walk several matrices with the same index; iterator rewrites
// hide that lockstep structure and make the math harder to audit.
#![allow(clippy::needless_range_loop)]

pub mod bandit;
pub mod memory;
pub mod neural;
pub mod residual;
pub mod tensor;

pub use neural::{MultiHeadMlp, TinyMlp};
pub use residual::{BaselineRls, ResidualMode, ResidualPolicy};
