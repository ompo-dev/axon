//! Variation and selection over acquired structures, without task identifiers,
//! personal readouts, or a catalogue of complete representations.
use super::{
    Error, Graph, GrowthGenes, GrowthPolicy, Link, MAX_NODES, Op, Sample, Structure, random, vector,
};
use serde::Serialize;

impl Structure {
    /// Delete one channel and all channels depending on it. Surviving
    /// independent channels are remapped rather than discarded.
    pub fn prune(&self, index: usize) -> Result<Self, Error> {
        Ok(self.prune_mapping(index)?.0)
    }

    pub(super) fn prune_mapping(&self, index: usize) -> Result<(Self, Vec<usize>), Error> {
        if index >= self.links.len() {
            return Err(Error::Invalid("prune index"));
        }
        let base = self.dimensions + 1;
        let mut remap: Vec<Option<usize>> = (0..base).map(Some).collect();
        let mut links = Vec::new();
        for (i, l) in self.links.iter().enumerate() {
            let new = if i == index {
                None
            } else if let (Some(left), Some(right)) = (remap[l.left], remap[l.right]) {
                let id = base + links.len();
                links.push(Link { left, right, ..*l });
                Some(id)
            } else {
                None
            };
            remap.push(new);
        }
        let keep = remap
            .iter()
            .enumerate()
            .filter_map(|(i, v)| v.map(|_| i))
            .collect();
        Ok((Self::new(self.dimensions, links)?, keep))
    }

    /// Merge dependency-closed fragments from two parents, with canonical
    /// deduplication of shared channels. The seed only controls ordering.
    pub fn recombine(&self, other: &Self, seed: u64, limit: usize) -> Result<Self, Error> {
        if self.dimensions != other.dimensions
            || seed == 0
            || limit > MAX_NODES - self.dimensions - 1
        {
            return Err(Error::Invalid("recombination bounds"));
        }
        let base = self.dimensions + 1;
        let mut rng = seed;
        let mut links = Vec::new();
        let mut maps: [Vec<Option<usize>>; 2] =
            std::array::from_fn(|_| (0..base).map(Some).collect());
        let parents = [self, other];
        let mut cursor = [0; 2];
        while cursor[0] < self.links.len() || cursor[1] < other.links.len() {
            let mut p = (random(&mut rng) & 1) as usize;
            if cursor[p] >= parents[p].links.len() {
                p = 1 - p;
            }
            let l = parents[p].links[cursor[p]];
            cursor[p] += 1;
            let mapped = if let (Some(a), Some(b)) = (maps[p][l.left], maps[p][l.right]) {
                let link = Link {
                    op: l.op,
                    left: a.min(b),
                    right: a.max(b),
                };
                if let Some(i) = links.iter().position(|l| *l == link) {
                    Some(base + i)
                } else if links.len() < limit {
                    let id = base + links.len();
                    links.push(link);
                    Some(id)
                } else {
                    None
                }
            } else {
                None
            };
            maps[p].push(mapped);
        }
        Self::new(self.dimensions, links)
    }

    /// A bounded genotype mutation. Does not consult targets or copy state.
    pub fn mutate(&self, seed: u64, limit: usize) -> Result<Self, Error> {
        if seed == 0 || limit > MAX_NODES - self.dimensions - 1 || self.links.len() > limit {
            return Err(Error::Invalid("mutation bounds"));
        }
        let mut rng = seed;
        let mut child = self.clone();
        if !child.links.is_empty()
            && (child.links.len() == limit || random(&mut rng).is_multiple_of(3))
        {
            let index = (random(&mut rng) as usize) % child.links.len();
            child = child.prune(index)?;
        }
        if child.links.len() < limit {
            let width = self.dimensions + 1 + child.links.len();
            for _ in 0..64 {
                let a = (random(&mut rng) as usize) % width;
                let b = (random(&mut rng) as usize) % width;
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
                if !child.links.contains(&link) {
                    child.links.push(link);
                    break;
                }
            }
        }
        Self::new(child.dimensions, child.links)
    }
}

pub struct ExperienceWindow<'a> {
    pub learning: &'a [Sample<'a>],
    pub verification: &'a [Sample<'a>],
}

#[derive(Clone, Copy, Debug)]
pub struct EvolutionBudget {
    pub max_work: usize,
    pub max_live: usize,
    /// Weight of topology size in the selection objective.
    pub complexity_price: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct EvolutionReceipt {
    pub candidate: usize,
    pub structure: Structure,
    pub loss: f64,
    pub fitness: f64,
    pub work_bound: usize,
    pub local_payload_bound: usize,
}

/// Select structures by the ability of newborn individuals to adapt to
/// independent observed environments. No final reserve accepted.
/// A fresh readout is fitted for each window; no learned readout returned.
/// Includes every candidate, every fit, and every verification query in
/// the budget, including losers. Construction/IO and allocator excluded.
pub fn evolve_generation(
    genes: GrowthGenes,
    candidates: &[Structure],
    windows: &[ExperienceWindow<'_>],
    budget: EvolutionBudget,
) -> Result<Vec<EvolutionReceipt>, Error> {
    if !(1..=16).contains(&candidates.len())
        || !(1..=8).contains(&windows.len())
        || !budget.complexity_price.is_finite()
        || budget.complexity_price < 0.0
        || budget.complexity_price > 1.0
        || budget.max_work == 0
    {
        return Err(Error::Invalid("evolution bounds"));
    }
    Graph::birth(genes)?;
    let d = genes.dimensions;
    let outer = 8192 + candidates.len() * MAX_NODES * 64 + 512 * (d * 4 + 128);
    let inner_live = budget.max_live.checked_sub(outer).ok_or(Error::Budget)?;
    for window in windows {
        if !(d + 2..=super::MAX_SAMPLES).contains(&window.learning.len())
            || !(1..=512).contains(&window.verification.len())
        {
            return Err(Error::Invalid("evolution windows"));
        }
        for &(x, y) in window.learning.iter().chain(window.verification) {
            vector(x, d)?;
            vector(y, d)?;
        }
        // Caller supplies data; reject exact key leakage (incl signed zero).
        let key = |x: &[f32]| {
            x.iter()
                .map(|v| if *v == 0.0 { 0 } else { v.to_bits() })
                .collect::<Vec<_>>()
        };
        let seen: std::collections::BTreeSet<_> =
            window.learning.iter().map(|(x, _)| key(x)).collect();
        if window
            .verification
            .iter()
            .any(|(x, _)| seen.contains(&key(x)))
        {
            return Err(Error::Invalid("evolution split overlap"));
        }
    }
    let mut work = 0;
    let mut results = Vec::with_capacity(candidates.len());
    for (i, structure) in candidates.iter().enumerate() {
        let mut cost = 0;
        let mut live = 0;
        let mut loss = 0.0;
        let width = d + 1 + structure.links.len();
        let query_bound = 8 * width * width + 8 * width * d + 64;
        for window in windows {
            let verification_work = window.verification.len() * (query_bound + 4 * d + 1);
            let remaining = budget
                .max_work
                .checked_sub(work + verification_work)
                .ok_or(Error::Budget)?;
            let mut graph = Graph::birth_from_structure(genes, structure)?;
            let r = graph.develop(
                window.learning,
                0,
                GrowthPolicy::Frozen,
                remaining,
                inner_live,
            )?;
            let w = r.work_bound + verification_work;
            work += w;
            cost += w;
            live = live.max(r.local_payload_bound + outer);
            let mut mse = 0.0;
            for &(x, y) in window.verification {
                let p = graph.predict_regulated(x)?;
                mse += p
                    .iter()
                    .zip(y)
                    .map(|(&a, &b)| (a - f64::from(b)).powi(2))
                    .sum::<f64>()
                    / d as f64;
            }
            loss += mse / window.verification.len() as f64;
        }
        loss /= windows.len() as f64;
        let fitness = loss + budget.complexity_price * structure.links.len() as f64;
        results.push(EvolutionReceipt {
            candidate: i,
            structure: structure.clone(),
            loss,
            fitness,
            work_bound: cost,
            local_payload_bound: live,
        });
    }
    results.sort_by(|a, b| {
        a.fitness
            .total_cmp(&b.fitness)
            .then(a.structure.links.len().cmp(&b.structure.links.len()))
            .then(a.candidate.cmp(&b.candidate))
    });
    Ok(results)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn variation_preserves_dependency_closure_and_selection_charges_all_candidates() {
        let a = Structure::new(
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
                    op: Op::Softsign,
                    left: 2,
                    right: 2,
                },
            ],
        )
        .unwrap();
        let b = Structure::new(
            2,
            vec![
                Link {
                    op: Op::Multiply,
                    left: 1,
                    right: 2,
                },
                Link {
                    op: Op::Multiply,
                    left: 2,
                    right: 3,
                },
            ],
        )
        .unwrap();
        assert_eq!(
            a.prune(0).unwrap().links(),
            &[Link {
                op: Op::Softsign,
                left: 2,
                right: 2
            }]
        );
        let child = a.recombine(&b, 907, 5).unwrap();
        assert_eq!(child.links.len(), 4);
        assert_eq!(child, a.recombine(&b, 907, 5).unwrap());
        for seed in 1..100 {
            let c = child.mutate(seed, 5).unwrap();
            assert!(Structure::from_bytes(&c.to_bytes()).is_ok());
        }
        let g = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 5,
            proposals: 32,
        };
        let rows: Vec<_> = [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
            .into_iter()
            .flat_map(|x| {
                [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(move |y| ([x, y], [x * y, x * x * y]))
            })
            .collect();
        let train: Vec<_> = rows
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let reserve = [
            ([0.33, 0.71], [0.33 * 0.71, 0.33 * 0.33 * 0.71]),
            ([-0.41, 0.22], [-0.41 * 0.22, 0.41 * 0.41 * 0.22]),
        ];
        let verify = reserve
            .each_ref()
            .map(|(x, y)| (x.as_slice(), y.as_slice()));
        let windows = [ExperienceWindow {
            learning: &train,
            verification: &verify,
        }];
        let candidates = [Structure::new(2, vec![]).unwrap(), a, b, child];
        let mut budget = EvolutionBudget {
            max_work: 2_000_000,
            max_live: 1_000_000,
            complexity_price: 1e-6,
        };
        let r = evolve_generation(g, &candidates, &windows, budget).unwrap();
        assert!(r[0].loss < 1e-8);
        assert_eq!(r.len(), 4);
        budget.max_work = r.iter().map(|x| x.work_bound).sum::<usize>() - 1;
        assert!(evolve_generation(g, &candidates, &windows, budget).is_err());
        budget.max_work = 2_000_000;
        assert!(
            evolve_generation(
                g,
                &candidates,
                &[ExperienceWindow {
                    learning: &train,
                    verification: &train[..2]
                }],
                budget
            )
            .is_err()
        );
    }
}
