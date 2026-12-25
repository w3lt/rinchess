//! Reproducible sampling.

use super::{Dataset, Source, Split};
use crate::rng::Rng;
use std::fmt;

/// How likely each source is, in the order of [`Source::ALL`]. The sum does not
/// matter.
pub type Weights = [f64; 4];

/// Why starts cannot be sampled.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SampleError(String);

impl fmt::Display for SampleError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for SampleError {}

impl Dataset {
    /// Draws starts with replacement: first a source by weight, then one of its
    /// starts in the split uniformly. The standard start is taken from
    /// [`Split::Control`] whatever the split.
    ///
    /// Draw `i` depends only on the seed and `i`. A stream can therefore be
    /// divided between workers or continued by passing the number of earlier
    /// draws as `first`.
    ///
    /// # Errors
    ///
    /// Fails if the weights are not usable or select a source without starts.
    pub fn sample(
        &self,
        seed: u64,
        first: u64,
        count: usize,
        split: Split,
        weights: Weights,
    ) -> Result<Vec<u32>, SampleError> {
        if weights
            .iter()
            .any(|weight| !weight.is_finite() || *weight < 0.0)
            || weights.iter().sum::<f64>() <= 0.0
        {
            return Err(SampleError(
                "weights must not be negative, and one must be positive".to_owned(),
            ));
        }
        let strata: Vec<(f64, &[u32])> = Source::ALL
            .into_iter()
            .zip(weights)
            .filter(|(_, weight)| *weight > 0.0)
            .map(|(source, weight)| {
                let split = match source {
                    Source::Standard => Split::Control,
                    _ => split,
                };
                match self.stratum(source, split) {
                    [] => Err(SampleError(format!(
                        "there are no {} starts in the split {}",
                        source.as_str(),
                        split.as_str()
                    ))),
                    starts => Ok((weight, starts)),
                }
            })
            .collect::<Result<_, _>>()?;
        let total: f64 = strata.iter().map(|(weight, _)| weight).sum();
        let draw = |index: u64| {
            let mut rng = Rng::for_item(seed, "sample", index);
            let mut place = rng.unit() * total;
            let mut starts = strata[strata.len() - 1].1;
            for &(weight, candidates) in &strata {
                if place < weight {
                    starts = candidates;
                    break;
                }
                place -= weight;
            }
            starts[rng.below(starts.len())]
        };
        Ok((0..count as u64)
            .map(|index| draw(first.wrapping_add(index)))
            .collect())
    }
}
