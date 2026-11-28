//! Restrict accumulated square-root information to surviving coordinates.
//! No replay or fabrication of historical observations.
use super::super::{Error, GrowthPolicy, Link, Sample, vector};
use super::{OnlineGraph, at, solve};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct PruneReceipt {
    pub removed: usize,
    pub tested: usize,
    pub mse_before: f64,
    pub mse_after: f64,
    pub work_bound: usize,
    pub payload_bound: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReorganizationReceipt {
    pub removed: usize,
    pub added: Option<Link>,
    pub tested: usize,
    pub evaluated: usize,
    pub attempted_removal: usize,
    pub work_bound: usize,
    pub payload_bound: usize,
}

impl OnlineGraph {
    /// Grow while space remains. At saturation, try replacing a weak
    /// dependency-closed fragment. If growth fails, keep the original
    /// individual unchanged, rather than discarding useful information.
    pub fn reorganize_connection(
        &mut self,
        data: &[Sample<'_>],
        min_gain: f64,
        candidate_limit: usize,
        max_work: usize,
        max_live: usize,
    ) -> Result<ReorganizationReceipt, Error> {
        if !(1..=32).contains(&candidate_limit) {
            return Err(Error::Invalid("reorganization candidate limit"));
        }
        let outer = self.payload_bound() + 4096;
        let live = max_live.checked_sub(outer).ok_or(Error::Budget)?;
        let mut trial = self.clone();
        let mut removed = 0;
        let mut tested = 0;
        let mut work = 0;
        let mut peak = 0;
        if trial.substrate.links().len() == trial.substrate.genes().max_links
            && !trial.substrate.links().is_empty()
        {
            let r = trial.prune_ranked(data, 0.01, 0.000025, candidate_limit, max_work, live)?;
            removed = r.removed;
            tested = r.tested;
            work = r.work_bound;
            peak = r.payload_bound;
            if removed == 0 {
                return Ok(ReorganizationReceipt {
                    removed: 0,
                    added: None,
                    tested,
                    evaluated: 0,
                    attempted_removal: 0,
                    work_bound: work,
                    payload_bound: outer + peak,
                });
            }
        }
        let r = trial.develop_connection(
            data,
            GrowthPolicy::Experience,
            min_gain,
            max_work.checked_sub(work).ok_or(Error::Budget)?,
            live,
        )?;
        work += r.work_bound;
        peak = peak.max(r.payload_bound);
        // A replacement must offer a distinct structure; otherwise keep
        // historical cross-statistics of the existing channel.
        let accepted = r.added.is_some() && trial.structure() != self.structure();
        if accepted {
            *self = trial;
        }
        Ok(ReorganizationReceipt {
            removed: if accepted { removed } else { 0 },
            added: if accepted { r.added } else { None },
            tested,
            evaluated: r.evaluated,
            attempted_removal: removed,
            work_bound: work,
            payload_bound: outer + peak,
        })
    }

    fn restricted(&self, index: usize) -> Result<Self, Error> {
        let (n, d) = self.shape();
        let (structure, keep) = self.structure().prune_mapping(index)?;
        let k = keep.len();
        let width = k + d;
        let mut a = vec![0.0; n * width];
        for (i, row) in a.chunks_mut(width).enumerate() {
            for (j, &old) in keep.iter().enumerate() {
                if old >= i {
                    row[j] = self.r[at(n, i, old)];
                }
            }
            row[k..].copy_from_slice(&self.z[i * d..(i + 1) * d]);
        }
        triangularize(&mut a, n, k, width)?;
        let mut next = Self::birth(self.substrate.genes(), &structure, self.config)?;
        for i in 0..k {
            for j in i..k {
                next.r[at(k, i, j)] = a[i * width + j];
            }
            next.z[i * d..(i + 1) * d].copy_from_slice(&a[i * width + k..(i + 1) * width]);
        }
        next.weights = solve(k, d, &next.r, &next.z)?;
        next.observations = self.observations;
        if !self.ranges.is_empty() {
            next.ranges = keep.iter().map(|&i| self.ranges[i]).collect();
        }
        Ok(next)
    }

    /// Select dependency-closed removal on recent verified experiences.
    /// This window is a local criterion, not an independent holdout.
    pub fn prune_connection(
        &mut self,
        data: &[Sample<'_>],
        relative_tolerance: f64,
        absolute_tolerance: f64,
        max_work: usize,
        max_live: usize,
    ) -> Result<PruneReceipt, Error> {
        self.prune_ranked(
            data,
            relative_tolerance,
            absolute_tolerance,
            32,
            max_work,
            max_live,
        )
    }

    fn prune_ranked(
        &mut self,
        data: &[Sample<'_>],
        relative_tolerance: f64,
        absolute_tolerance: f64,
        candidate_limit: usize,
        max_work: usize,
        max_live: usize,
    ) -> Result<PruneReceipt, Error> {
        if !(16..=128).contains(&data.len())
            || !(0.0..=1.0).contains(&relative_tolerance)
            || !(0.0..=1.0).contains(&absolute_tolerance)
        {
            return Err(Error::Invalid("pruning window"));
        }
        let (n, d) = self.shape();
        let count = self.substrate.links().len();
        let query = data.len() * (self.prediction_work() + 8 * d + 32);
        let candidate = 16 * n * n * (n + d) + query + 4096;
        let tested = count.min(candidate_limit);
        let screening = if tested < count {
            query + data.len() * n * 4 + count * n * (d * 8 + 32) + count * count * 8
        } else {
            0
        };
        let work = query + tested * candidate + screening;
        let live = 3 * self.payload_bound()
            + 8 * n * (n + d)
            + 4096
            + if tested < count {
                64 * n + 32 * count
            } else {
                0
            };
        if work > max_work || live > max_live {
            return Err(Error::Budget);
        }
        for &(x, y) in data {
            vector(x, d)?;
            vector(y, d)?;
        }
        let mse = |model: &Self| -> Result<f64, Error> {
            let mut sum = 0.0;
            for &(x, y) in data {
                let p = model.predict(x)?;
                sum += p
                    .iter()
                    .zip(y)
                    .map(|(&a, &b)| (a - f64::from(b)).powi(2))
                    .sum::<f64>();
            }
            Ok(sum / data.len() as f64 / d as f64)
        };
        let before = mse(self)?;
        let threshold = before + (before * relative_tolerance).max(absolute_tolerance);
        let mut candidates: Vec<_> = (0..count).collect();
        if tested < count {
            // Cheap upper bound on removed readout RMS contribution;
            // does not claim to predict the reoptimized residual.
            let mut energy = vec![0.0; n];
            for &(x, _) in data {
                for (sum, v) in energy.iter_mut().zip(self.features(x)?) {
                    *sum += v * v;
                }
            }
            for (i, sum) in energy.iter_mut().enumerate() {
                let w = self.weights[i * d..(i + 1) * d]
                    .iter()
                    .map(|v| v * v)
                    .sum::<f64>();
                *sum = (*sum * w).sqrt();
            }
            let structure = self.structure();
            let mut scores = Vec::with_capacity(count);
            for i in 0..count {
                let (_, keep) = structure.prune_mapping(i)?;
                let mut sum = 0.0;
                for (j, value) in energy.iter().enumerate() {
                    if !keep.contains(&j) {
                        sum += value;
                    }
                }
                scores.push(sum / (n - keep.len()) as f64);
            }
            candidates.sort_by(|&a, &b| scores[a].total_cmp(&scores[b]).then(a.cmp(&b)));
            candidates.truncate(tested);
        }
        let mut best: Option<(Self, f64, usize)> = None;
        for i in candidates {
            let next = self.restricted(i)?;
            let error = mse(&next)?;
            let removed = count - next.substrate.links().len();
            if error <= threshold
                && best
                    .as_ref()
                    .is_none_or(|(_, e, r)| removed > *r || (removed == *r && error < *e))
            {
                best = Some((next, error, removed));
            }
        }
        let (removed, after) = if let Some((next, error, removed)) = best {
            *self = next;
            (removed, error)
        } else {
            (0, before)
        };
        Ok(PruneReceipt {
            removed,
            tested,
            mse_before: before,
            mse_after: after,
            work_bound: work,
            payload_bound: live,
        })
    }
}

pub(super) fn triangularize(a: &mut [f64], n: usize, k: usize, width: usize) -> Result<(), Error> {
    // QR of the restricted rectangular factor, rotating RHS too.
    for col in 0..k {
        for i in (col + 1..n).rev() {
            let b = a[i * width + col];
            if b == 0.0 {
                continue;
            }
            let top = col * width;
            let bottom = i * width;
            let v = a[top + col];
            let h = v.hypot(b);
            if !h.is_finite() || h == 0.0 {
                return Err(Error::Invalid("factor rank"));
            }
            let c = v / h;
            let s = b / h;
            for j in col..width {
                let x = a[top + j];
                let y = a[bottom + j];
                a[top + j] = c * x + s * y;
                a[bottom + j] = c * y - s * x;
            }
            a[bottom + col] = 0.0;
        }
        if a[col * width + col] < 0.0 {
            for v in &mut a[col * width + col..(col + 1) * width] {
                *v = -*v;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::super::{GrowthGenes, Link, Op, Structure};
    use super::super::OnlineGenes;
    use super::*;
    #[test]
    fn restricted_factor_matches_independent_history() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 48,
        };
        let cfg = OnlineGenes {
            ridge: 0.05,
            retention: 0.99,
            innovation_limit: None,
        };
        let topology = Structure::new(
            2,
            vec![
                Link {
                    op: Op::Multiply,
                    left: 1,
                    right: 2,
                },
                Link {
                    op: Op::Multiply,
                    left: 1,
                    right: 3,
                },
                Link {
                    op: Op::Multiply,
                    left: 2,
                    right: 2,
                },
            ],
        )
        .unwrap();
        let reduced = topology.prune(0).unwrap();
        assert_eq!(reduced.links().len(), 1);
        let mut full = OnlineGraph::birth(genes, &topology, cfg).unwrap();
        let mut control = OnlineGraph::birth(genes, &reduced, cfg).unwrap();
        let mut data = Vec::new();
        for i in 0..96 {
            let a = (i % 13) as f32 / 7.0 - 0.8;
            let b = (i % 17) as f32 / 9.0 - 0.9;
            let x = [a, b];
            let y = [b * b + 0.3 * a, b];
            full.observe(&x, &y, 100_000, 100_000).unwrap();
            control.observe(&x, &y, 100_000, 100_000).unwrap();
            data.push((x, y));
        }
        let restricted = full.restricted(0).unwrap();
        assert_eq!(restricted.structure(), reduced);
        assert_eq!(restricted.observations(), 96);
        for (x, _) in &data {
            let a = restricted.predict(x).unwrap();
            let b = control.predict(x).unwrap();
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-10));
        }
        let refs: Vec<_> = data
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let before = full.checkpoint();
        assert!(
            full.prune_connection(&refs, 0.05, 0.0001, 1, 100_000)
                .is_err()
        );
        assert_eq!(before, full.checkpoint());
        let r = full
            .prune_connection(&refs, 0.05, 0.0001, 10_000_000, 100_000)
            .unwrap();
        assert_eq!(r.removed, 2);
        assert_eq!(full.structure(), reduced);
        assert_eq!(
            full.checkpoint(),
            OnlineGraph::restore(&full.checkpoint())
                .unwrap()
                .checkpoint()
        );
    }
}
