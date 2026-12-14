//! Experimental pure-Rust intelligence primitives for the v8.3 research track.
//!
//! The types here are deliberately independent of evaluator data, file I/O,
//! networking and random number generation. Runtime integration owns policy
//! authorization, transactions, persistence and evidence counters.

pub mod bandit;
pub mod memory;
pub mod neural;
pub mod tensor;

pub use neural::{MultiHeadMlp, TinyMlp};
