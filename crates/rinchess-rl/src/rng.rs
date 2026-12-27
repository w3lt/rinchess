//! A small, fixed pseudorandom generator.
//!
//! Samples and rollouts must be the same on every platform and in every future
//! version, so the algorithm is part of the format. It is the one of
//! `rinchess-arena`, on which this crate must not depend. A test in
//! `rinchess-datagen` compares both.

/// SplitMix64 (Steele, Lea, and Flood, 2014).
#[derive(Clone, Debug)]
pub struct Rng(u64);

impl Rng {
    /// Creates a generator. Equal seeds give equal sequences.
    pub const fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// Creates a generator for one purpose, independent of those for others.
    pub fn for_stream(seed: u64, stream: &str) -> Self {
        // FNV-1a over the name, mixed with the seed by one step.
        let name = stream
            .bytes()
            .fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
                (hash ^ u64::from(byte)).wrapping_mul(0x0100_0000_01b3)
            });
        Self::new(Self::new(seed ^ name).next_u64())
    }

    /// Creates a generator for one item of a stream. Items can be visited in any
    /// order and by any thread.
    pub fn for_item(seed: u64, stream: &str, item: u64) -> Self {
        let mut stream = Self::for_stream(seed, stream);
        Self::new(Self::new(stream.next_u64() ^ item).next_u64())
    }

    /// Returns the state. [`new`](Self::new) with this number continues the sequence.
    pub const fn state(&self) -> u64 {
        self.0
    }

    /// Returns the next 64 random bits.
    pub const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Returns a uniformly distributed number in `[0, 1)`.
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1_u64 << 53) as f64
    }

    /// Returns a uniformly distributed index below `bound`.
    ///
    /// # Panics
    ///
    /// Panics if `bound` is zero.
    pub fn below(&mut self, bound: usize) -> usize {
        assert!(bound > 0, "an empty range has no elements");
        let bound = bound as u64;
        // Lemire's method: reject the few values that would cause a bias.
        let threshold = bound.wrapping_neg() % bound;
        loop {
            let product = u128::from(self.next_u64()) * u128::from(bound);
            if product as u64 >= threshold {
                return (product >> 64) as usize;
            }
        }
    }

    /// Shuffles a slice uniformly (Fisher and Yates).
    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for last in (1..items.len()).rev() {
            items.swap(last, self.below(last + 1));
        }
    }
}
