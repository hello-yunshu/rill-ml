//! Bounded pure-Rust intelligence primitives for the 1.10 intelligence track.
//!
//! The types here are deliberately independent of evaluator data, file I/O,
//! networking and random number generation. Runtime integration owns policy
//! authorization, transactions, persistence and evidence counters.

pub mod bandit;
pub mod memory;
pub mod neural;
pub mod tensor;

pub use neural::{MultiHeadMlp, TinyMlp};
