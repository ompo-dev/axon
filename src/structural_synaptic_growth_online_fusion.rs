//! Conservative information fusion for potentially overlapping histories.
//! The objective is a convex combination of the two accumulated quadratic
//! objectives, not an assertion of independent evidence or exact deduplication.
use super::super::{Error, Link, Structure};
use super::{OnlineGraph, at, pruning::triangularize, solve};
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct FusionReceipt {
    pub links: usize,
    pub work_bound: usize,
    pub payload_bound: usize,
    pub other_weight: f64,
    /// Upper horizon of either constituent, not a unique observation count.
    pub observation_horizon: u64,
}

impl OnlineGraph {
    pub(in super::super) fn fusion_budget(&self, other: &Self) -> (usize, usize) {
        let (a, d) = self.shape();
        let (b, _) = other.shape();
        let rows = a + b;
        let k = (rows - d - 1).min(d + 1 + self.substrate.genes().max_links);
        let work = 32 * rows * k * (k + d) + 32 * rows * rows + 8192;
        let live = self.payload_bound()
            + other.payload_bound()
            + 8 * rows * (k + d)
            + 16 * k * (k + d)
            + 8192;
        (work, live)
    }

    /// Fuse compatible structures in a bounded dependency-closed union.
    /// Each shared coordinate must have identical calibration semantics.
    /// Missing cross-statistics contribute zero information, not fabricated
    /// historical measurements. Returns None when the union cannot fit.
    pub fn fuse(
        &self,
        other: &Self,
        other_weight: f64,
        max_work: usize,
        max_live: usize,
    ) -> Result<(Option<Self>, FusionReceipt), Error> {
        if !self.compatible_substrate(other)
            || !other_weight.is_finite()
            || !(0.01..=0.99).contains(&other_weight)
        {
            return Err(Error::Invalid("fusion substrate"));
        }
        let (work, live) = self.fusion_budget(other);
        if work > max_work || live > max_live {
            return Err(Error::Budget);
        }
        let (a, d) = self.shape();
        let (b, _) = other.shape();
        let base = d + 1;
        let mut links = self.structure().links().to_vec();
        let mut ranges = self.ranges.clone();
        let mut map: Vec<usize> = (0..base).collect();
        let observations = self.observations.max(other.observations);
        let receipt = |links| FusionReceipt {
            links,
            work_bound: work,
            payload_bound: live,
            other_weight,
            observation_horizon: observations,
        };
        for (i, l) in other.substrate.links().iter().enumerate() {
            let left = map[l.left];
            let right = map[l.right];
            let link = Link {
                op: l.op,
                left: left.min(right),
                right: left.max(right),
            };
            let id = if let Some(j) = links.iter().position(|v| *v == link) {
                let j = base + j;
                if !ranges.is_empty() && ranges[j] != other.ranges[base + i] {
                    return Ok((None, receipt(links.len())));
                }
                j
            } else {
                if links.len() == self.substrate.genes().max_links {
                    return Ok((None, receipt(links.len())));
                }
                let j = base + links.len();
                links.push(link);
                if !ranges.is_empty() {
                    ranges.push(other.ranges[base + i]);
                }
                j
            };
            map.push(id);
        }
        let k = base + links.len();
        let width = k + d;
        let mut matrix = vec![0.0; (a + b) * width];
        let sa = (1.0 - other_weight).sqrt();
        let sb = other_weight.sqrt();
        for i in 0..a {
            for j in i..a {
                matrix[i * width + j] = sa * self.r[at(a, i, j)];
            }
            for j in 0..d {
                matrix[i * width + k + j] = sa * self.z[i * d + j];
            }
        }
        for i in 0..b {
            for j in i..b {
                matrix[(a + i) * width + map[j]] = sb * other.r[at(b, i, j)];
            }
            for j in 0..d {
                matrix[(a + i) * width + k + j] = sb * other.z[i * d + j];
            }
        }
        triangularize(&mut matrix, a + b, k, width)?;
        let structure = Structure::new(d, links)?;
        let mut next = Self::birth(self.substrate.genes(), &structure, self.config)?;
        next.ranges = ranges;
        for i in 0..k {
            for j in i..k {
                next.r[at(k, i, j)] = matrix[i * width + j];
            }
            next.z[i * d..(i + 1) * d].copy_from_slice(&matrix[i * width + k..(i + 1) * width]);
        }
        next.weights = solve(k, d, &next.r, &next.z)?;
        next.observations = observations;
        Ok((Some(next), receipt(k - base)))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::{GrowthGenes, Op};
    use super::super::OnlineGenes;
    use super::*;
    #[test]
    fn overlapping_information_is_not_added_twice_and_union_retains_coordinates() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 32,
        };
        let config = OnlineGenes {
            ridge: 0.01,
            retention: 1.0,
            innovation_limit: None,
        };
        let a = Structure::new(
            2,
            vec![Link {
                op: Op::Multiply,
                left: 1,
                right: 1,
            }],
        )
        .unwrap();
        let b = Structure::new(
            2,
            vec![Link {
                op: Op::Multiply,
                left: 2,
                right: 2,
            }],
        )
        .unwrap();
        let mut left = OnlineGraph::birth(genes, &a, config).unwrap();
        let mut right = OnlineGraph::birth(genes, &b, config).unwrap();
        for i in 0..80 {
            let x = [(i % 13) as f32 / 6.0 - 1.0, (i % 17) as f32 / 8.0 - 1.0];
            let y = [x[0] * x[0], x[1] * x[1]];
            left.observe(&x, &y, 100_000, 100_000).unwrap();
            right.observe(&x, &y, 100_000, 100_000).unwrap();
        }
        let (same, _) = left.fuse(&left, 0.35, 1_000_000, 100_000).unwrap();
        let same = same.unwrap();
        assert_eq!(same.observations(), 80);
        for (a, b) in same.r.iter().zip(&left.r) {
            assert!((a - b).abs() < 1e-10);
        }
        for (a, b) in same.z.iter().zip(&left.z) {
            assert!((a - b).abs() < 1e-10);
        }
        let (merged, r) = left.fuse(&right, 0.5, 1_000_000, 100_000).unwrap();
        let merged = merged.unwrap();
        assert_eq!(r.links, 2);
        assert_eq!(r.observation_horizon, 80);
        assert_eq!(merged.observations(), 80);
        assert_eq!(merged.structure().links().len(), 2);
        let (n, d) = merged.shape();
        let maps = [vec![0, 1, 2, 3], vec![0, 1, 2, 4]];
        // Independently verify R^T R and R^T Z in union coordinates.
        let gram = |g: &OnlineGraph, i: usize, j: usize| {
            let (w, _) = g.shape();
            (0..=i.min(j))
                .map(|r| g.r[at(w, r, i)] * g.r[at(w, r, j)])
                .sum::<f64>()
        };
        for i in 0..n {
            for j in 0..n {
                let expected = [&left, &right]
                    .into_iter()
                    .zip(&maps)
                    .map(|(g, map)| {
                        if let (Some(a), Some(b)) = (
                            map.iter().position(|&v| v == i),
                            map.iter().position(|&v| v == j),
                        ) {
                            0.5 * gram(g, a, b)
                        } else {
                            0.0
                        }
                    })
                    .sum::<f64>();
                assert!((gram(&merged, i, j) - expected).abs() < 1e-9);
            }
        }
        for i in 0..n {
            for j in 0..d {
                let expected = [&left, &right]
                    .into_iter()
                    .zip(&maps)
                    .map(|(g, map)| {
                        let (w, _) = g.shape();
                        map.iter().position(|&v| v == i).map_or(0.0, |p| {
                            0.5 * (0..=p)
                                .map(|r| g.r[at(w, r, p)] * g.z[r * d + j])
                                .sum::<f64>()
                        })
                    })
                    .sum::<f64>();
                let actual = (0..=i)
                    .map(|r| merged.r[at(n, r, i)] * merged.z[r * d + j])
                    .sum::<f64>();
                assert!((actual - expected).abs() < 1e-9);
            }
        }
        assert_eq!(
            merged.checkpoint(),
            OnlineGraph::restore(&merged.checkpoint())
                .unwrap()
                .checkpoint()
        );
        assert!(left.fuse(&right, 0.5, 1, 100_000).is_err());
    }
}
