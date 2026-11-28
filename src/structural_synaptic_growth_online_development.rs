//! Add a new compositional channel without replaying earlier observations.
//! Historical information over the old coordinates remains intact; new
//! cross-statistics start from a zero-information ridge prior.
use super::super::{Error, GrowthPolicy, Link, Op, Sample, Structure, operation, random, vector};
use super::{OnlineGraph, at};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct OnlineDevelopment {
    pub added: Option<Link>,
    pub proposals: usize,
    pub evaluated: usize,
    pub validation_gain: f64,
    pub relative_gain: f64,
    pub work_bound: usize,
    pub payload_bound: usize,
}

impl OnlineGraph {
    /// Propose a single new connection using a bounded window of prior
    /// verified experience. Fit a scalar direction to residuals on the
    /// first half, score on the second half. No resulting readout is
    /// copied: only the topology changes. All future coefficients are
    /// learned from later feedback. Random is a matched ablation.
    pub fn develop_connection(
        &mut self,
        data: &[Sample<'_>],
        policy: GrowthPolicy,
        min_gain: f64,
        max_work: usize,
        max_live: usize,
    ) -> Result<OnlineDevelopment, Error> {
        let (n, d) = self.shape();
        let count = self.substrate.genes().proposals;
        if !(16..=128).contains(&data.len())
            || !min_gain.is_finite()
            || !(0.0..=1.0).contains(&min_gain)
            || policy == GrowthPolicy::Frozen
        {
            return Err(Error::Invalid("online development"));
        }
        let work = data.len() * (self.prediction_work() + count * (32 * d + 64))
            + 32 * n * n
            + 16 * n * d
            + 8192
            + count * count * 4;
        let live = self.payload_bound() * 2 + 8 * data.len() * (n + 2 * d + 4) + 8192;
        if work > max_work || live > max_live {
            return Err(Error::Budget);
        }
        let empty = OnlineDevelopment {
            added: None,
            proposals: 0,
            evaluated: 0,
            validation_gain: 0.0,
            relative_gain: 0.0,
            work_bound: work,
            payload_bound: live,
        };
        if self.structure().links().len() >= self.substrate.genes().max_links {
            return Ok(OnlineDevelopment {
                work_bound: 64,
                payload_bound: self.payload_bound(),
                ..empty
            });
        }
        let mut raw = Vec::with_capacity(data.len());
        let mut errors = Vec::with_capacity(data.len());
        let split = data.len() / 2;
        for &(x, y) in data {
            vector(y, d)?;
            let values = self.substrate.raw_with_ranges(x, &self.ranges)?;
            let prediction = self.predict(x)?;
            raw.push(values);
            errors.push(
                prediction
                    .iter()
                    .zip(y)
                    .map(|(p, &t)| f64::from(t) - p)
                    .collect::<Vec<_>>(),
            );
        }
        let baseline = errors[split..].iter().flatten().map(|v| v * v).sum::<f64>();
        let mut rng =
            self.substrate.genes().seed ^ self.observations.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        if rng == 0 {
            rng = 1;
        }
        let mut best: Option<(Link, f64, f64, f64)> = None;
        let mut seen = Vec::with_capacity(count);
        for _ in 0..count {
            let a = (random(&mut rng) as usize) % n;
            let b = (random(&mut rng) as usize) % n;
            let op = match random(&mut rng) % 3 {
                0 => Op::Add,
                1 => Op::Multiply,
                _ => Op::Softsign,
            };
            let (left, right) = if op == Op::Softsign {
                (a, a)
            } else {
                (a.min(b), a.max(b))
            };
            let link = Link { op, left, right };
            if self.substrate.links().contains(&link) || seen.contains(&link) {
                continue;
            }
            seen.push(link);
            let mut values = raw.iter().map(|r| operation(link, r)).collect::<Vec<_>>();
            if values.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
                continue;
            }
            let (lo, hi) = super::super::range(values[..split].iter().copied());
            if hi - lo < 1e-7 {
                continue;
            }
            if !self.ranges.is_empty() {
                let scale = lo.abs().max(hi.abs()).max(0.1);
                for v in &mut values {
                    *v = v.clamp(lo, hi) / scale;
                }
            }
            let denominator =
                values[..split].iter().map(|v| v * v).sum::<f64>() + self.config.ridge;
            let coefficients: Vec<_> = (0..d)
                .map(|j| {
                    values[..split]
                        .iter()
                        .zip(&errors[..split])
                        .map(|(v, r)| v * r[j])
                        .sum::<f64>()
                        / denominator
                })
                .collect();
            let loss = values[split..]
                .iter()
                .zip(&errors[split..])
                .map(|(v, r)| {
                    r.iter()
                        .zip(&coefficients)
                        .map(|(e, c)| (e - v * c).powi(2))
                        .sum::<f64>()
                })
                .sum::<f64>();
            let gain = baseline - loss;
            let relative = gain / baseline.max(1e-12);
            if policy == GrowthPolicy::Random {
                if best.is_none() {
                    best = Some((link, gain, lo, hi));
                }
            } else if relative >= min_gain
                && gain > 1e-8
                && best.as_ref().is_none_or(|(_, g, _, _)| gain > *g)
            {
                best = Some((link, gain, lo, hi));
            }
        }
        let evaluated = seen.len();
        let charged = data.len() * (self.prediction_work() + evaluated * (32 * d + 64))
            + 32 * n * n
            + 16 * n * d
            + 8192
            + count * count * 4;
        let Some((link, gain, lo, hi)) = best else {
            return Ok(OnlineDevelopment {
                proposals: count,
                evaluated,
                work_bound: charged,
                ..empty
            });
        };
        let mut links = self.structure().links().to_vec();
        links.push(link);
        let structure = Structure::new(d, links)?;
        // New block R' = diag(R, sqrt(ridge)); Z' = [Z;0].
        // All historical statistics in existing coordinates are exact.
        // Historical cross terms for the new feature are unknown, not
        // fabricated. Its coefficient starts at zero.
        let mut next = Self::birth(self.substrate.genes(), &structure, self.config)?;
        let width = n + 1;
        for i in 0..n {
            for j in i..n {
                next.r[at(width, i, j)] = self.r[at(n, i, j)];
            }
        }
        next.z[..self.z.len()].copy_from_slice(&self.z);
        next.weights[..self.weights.len()].copy_from_slice(&self.weights);
        next.observations = self.observations;
        next.ranges.clone_from(&self.ranges);
        if !next.ranges.is_empty() {
            next.ranges.push((lo, hi));
        }
        *self = next;
        Ok(OnlineDevelopment {
            added: Some(link),
            proposals: count,
            evaluated,
            validation_gain: gain / (data.len() - split) as f64 / d as f64,
            relative_gain: gain / baseline.max(1e-12),
            work_bound: charged,
            payload_bound: live,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{Graph, GrowthGenes};
    use super::super::OnlineGenes;
    use super::*;
    #[test]
    fn expansion_preserves_history_and_acquires_new_channel() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 64,
        };
        let structure = Graph::birth(genes).unwrap().structure();
        let mut g = OnlineGraph::birth(
            genes,
            &structure,
            OnlineGenes {
                ridge: 0.01,
                retention: 1.0,
                innovation_limit: None,
            },
        )
        .unwrap();
        let data: Vec<_> = (0..8)
            .flat_map(|_| {
                [-1.0_f32, 1.0].into_iter().flat_map(|a| {
                    [-1.0_f32, 1.0]
                        .into_iter()
                        .map(move |b| ([a, b], [a * b, 0.0]))
                })
            })
            .collect();
        for (x, y) in &data {
            g.observe(x, y, 100_000, 100_000).unwrap();
        }
        let pairs: Vec<_> = data
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let x = [0.4, -0.3];
        let prediction = g.predict(&x).unwrap();
        let before = g.checkpoint();
        assert!(
            g.develop_connection(&pairs, GrowthPolicy::Experience, 0.1, 1, 1_000_000)
                .is_err()
        );
        assert_eq!(g.checkpoint(), before);
        let r = g
            .develop_connection(&pairs, GrowthPolicy::Experience, 0.1, 10_000_000, 1_000_000)
            .unwrap();
        assert_eq!(
            r.added,
            Some(Link {
                op: Op::Multiply,
                left: 1,
                right: 2
            })
        );
        assert!(r.relative_gain > 0.99);
        assert_eq!(g.predict(&x).unwrap(), prediction);
        assert_eq!(g.observations(), 32);
        for _ in 0..20 {
            for (x, y) in &data {
                g.observe(x, y, 100_000, 100_000).unwrap();
            }
        }
        assert!((g.predict(&x).unwrap()[0] + 0.12).abs() < 1e-5);
        assert_eq!(
            g.checkpoint(),
            OnlineGraph::restore(&g.checkpoint()).unwrap().checkpoint()
        );
    }
}
