//! Deterministic, platform-stable RNG for the 1.10 intelligence protocol.
//!
//! SplitMix64 is used for every random draw. Seeds are derived from a stable
//! integer mix of (protocol seed, stream id, index), so parallel execution and
//! chunking never change data identity. No floating point state is kept.

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        mix64(self.state)
    }

    pub fn next_f64(&mut self) -> f64 {
        // 53-bit uniform in [0, 1).
        (self.next_u64() >> 11) as f64 * (1.0 / 9_007_199_254_740_992.0)
    }

    pub fn uniform(&mut self, low: f64, high: f64) -> f64 {
        low + (high - low) * self.next_f64()
    }

    /// Standard normal via Box-Muller using two uniforms.
    pub fn normal(&mut self) -> f64 {
        let u1 = self.next_f64().max(1e-12);
        let u2 = self.next_f64();
        (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
    }

    pub fn below(&mut self, bound: usize) -> usize {
        if bound == 0 {
            return 0;
        }
        (self.next_u64() % bound as u64) as usize
    }

    pub fn chance(&mut self, probability: f64) -> bool {
        self.next_f64() < probability
    }
}

/// Stable 64-bit mixing function (SplitMix64 finalizer).
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Derive an independent stream seed from a base seed, a named stream and an
/// index. The mapping is pure integer arithmetic and therefore identical on
/// every platform and with any level of parallelism.
pub fn derive(seed: u64, stream: u64, index: u64) -> u64 {
    mix64(seed ^ mix64(stream.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ index))
}

pub const STREAM_ENV: u64 = 1;
pub const STREAM_BEHAVIOR: u64 = 2;
pub const STREAM_FEEDBACK: u64 = 3;
pub const STREAM_MODEL: u64 = 4;
pub const STREAM_EXPLORE: u64 = 5;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deterministic_and_bounded() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..1000 {
            let x = a.next_f64();
            assert_eq!(x.to_bits(), b.next_f64().to_bits());
            assert!((0.0..1.0).contains(&x));
        }
    }

    #[test]
    fn stream_derivation_is_order_independent() {
        let left = derive(11, STREAM_ENV, 3);
        let right = derive(11, STREAM_ENV, 3);
        assert_eq!(left, right);
        assert_ne!(derive(11, STREAM_ENV, 3), derive(11, STREAM_ENV, 4));
        assert_ne!(derive(11, STREAM_ENV, 3), derive(11, STREAM_BEHAVIOR, 3));
    }
}
