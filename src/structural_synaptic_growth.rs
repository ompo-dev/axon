//! Experimental developmental graph. No task, polynomial degree, language
//! or target formula appears in the genotype. The motor admits elementary
//! compositions and verified experience selects connections.
use super::{Error, random, vector};
use serde::Serialize;

#[path = "structural_synaptic_growth_action.rs"]
mod action;
#[path = "structural_synaptic_growth_codec.rs"]
mod codec;
#[path = "structural_synaptic_growth_evolution.rs"]
mod evolution;
#[path = "structural_synaptic_growth_online.rs"]
mod online;
#[path = "structural_synaptic_growth_regimes.rs"]
mod regimes;
pub use action::{ActionBudget, ActionPlan, ExperimentChoice};
pub use evolution::{EvolutionBudget, EvolutionReceipt, ExperienceWindow, evolve_generation};
pub use online::{
    EvidenceGraph, EvidenceMergeReceipt, FusionReceipt, OnlineDevelopment, OnlineGenes,
    OnlineGraph, OnlineReceipt, PredictionCompetition, PruneReceipt, ReorganizationReceipt,
};
pub use regimes::{ArchiveMemory, RecallPolicy, RegimeGenes, RegimeMemory, RegimeReceipt};

const MAX_NODES: usize = 32;
const MAX_SAMPLES: usize = 512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum Op {
    Add,
    Multiply,
    Softsign,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Link {
    pub op: Op,
    pub left: usize,
    pub right: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GrowthGenes {
    pub seed: u64,
    pub dimensions: usize,
    pub max_links: usize,
    pub proposals: usize,
}

/// Explicitly consolidated topology, not private observations or readout.
/// The caller decides whether the acquired structure may be inherited.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Structure {
    dimensions: usize,
    links: Vec<Link>,
}

impl Structure {
    pub fn new(dimensions: usize, links: Vec<Link>) -> Result<Self, Error> {
        if !(2..=8).contains(&dimensions) || links.len() > MAX_NODES - dimensions - 1 {
            return Err(Error::Invalid("growth structure shape"));
        }
        for (i, link) in links.iter().enumerate() {
            let width = dimensions + 1 + i;
            if link.left >= width
                || link.right >= width
                || (link.op == Op::Softsign && link.left != link.right)
                || (link.op != Op::Softsign && link.left > link.right)
                || links[..i].contains(link)
            {
                return Err(Error::Invalid("growth structure link"));
            }
        }
        Ok(Self { dimensions, links })
    }
    pub fn links(&self) -> &[Link] {
        &self.links
    }
    pub fn dimensions(&self) -> usize {
        self.dimensions
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GrowthPolicy {
    Frozen,
    Random,
    Experience,
}

#[derive(Debug, Clone, Serialize)]
pub struct Graph {
    genes: GrowthGenes,
    rng: u64,
    links: Vec<Link>,
    // Orthogonalization transform and readout acquired from examples.
    basis: Vec<Vec<f64>>,
    weights: Vec<Vec<f64>>,
    norm: Vec<f64>,
    raw_ranges: Vec<(f64, f64)>,
    basis_ranges: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GrowthReceipt {
    pub links_before: usize,
    pub links_after: usize,
    pub proposals: usize,
    pub work_bound: usize,
    /// Conservative estimate using the number of proposals actually tried.
    /// The preflight work_bound still charges the requested maximum.
    pub charged_work_bound: usize,
    pub local_payload_bound: usize,
    pub training_mse: f64,
}

type Sample<'a> = (&'a [f32], &'a [f32]);
type Column = Vec<f64>;

fn operation(link: Link, values: &[f64]) -> f64 {
    let a = values[link.left];
    let b = values[link.right];
    match link.op {
        Op::Add => a + b,
        Op::Multiply => a * b,
        Op::Softsign => a / (1.0 + a.abs()),
    }
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn orthogonalize(mut col: Column, q: &[Column]) -> (Column, Vec<f64>, f64) {
    let mut projection = vec![0.0; q.len()];
    for _ in 0..2 {
        for (i, b) in q.iter().enumerate() {
            let c = dot(&col, b);
            projection[i] += c;
            for (x, y) in col.iter_mut().zip(b) {
                *x -= c * y;
            }
        }
    }
    let norm = dot(&col, &col).sqrt();
    if norm > 1e-7 {
        for x in &mut col {
            *x /= norm;
        }
    } else {
        col.fill(0.0);
    }
    (col, projection, norm)
}

impl Graph {
    pub fn birth(genes: GrowthGenes) -> Result<Self, Error> {
        if genes.seed == 0
            || !(2..=8).contains(&genes.dimensions)
            || genes.max_links > MAX_NODES - genes.dimensions - 1
            || !(1..=64).contains(&genes.proposals)
        {
            return Err(Error::Invalid("growth genes"));
        }
        Ok(Self {
            genes,
            rng: genes.seed,
            links: vec![],
            basis: vec![],
            weights: vec![],
            norm: vec![],
            raw_ranges: vec![],
            basis_ranges: vec![],
        })
    }
    pub fn genes(&self) -> GrowthGenes {
        self.genes
    }
    pub fn links(&self) -> &[Link] {
        &self.links
    }

    /// Export a topology only after the caller has selected and approved
    /// the consolidation. No sample, learned coefficient or range crosses.
    pub fn structure(&self) -> Structure {
        Structure {
            dimensions: self.genes.dimensions,
            links: self.links.clone(),
        }
    }

    pub fn birth_from_structure(genes: GrowthGenes, structure: &Structure) -> Result<Self, Error> {
        let mut child = Self::birth(genes)?;
        if genes.dimensions != structure.dimensions || structure.links.len() > genes.max_links {
            return Err(Error::Invalid("growth inheritance shape"));
        }
        child.links = structure.links.clone();
        Ok(child)
    }

    fn raw(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.raw_with(x, false)
    }

    fn raw_with(&self, x: &[f32], regulated: bool) -> Result<Vec<f64>, Error> {
        self.raw_with_ranges(x, if regulated { &self.raw_ranges } else { &[] })
    }

    fn raw_with_ranges(&self, x: &[f32], ranges: &[(f64, f64)]) -> Result<Vec<f64>, Error> {
        vector(x, self.genes.dimensions)?;
        let mut r = vec![1.0];
        r.extend(x.iter().map(|&v| f64::from(v)));
        for &link in &self.links {
            let mut v = operation(link, &r);
            if !ranges.is_empty() && v.is_finite() {
                let (lo, hi) = ranges[r.len()];
                v = v.clamp(lo, hi);
            }
            if !v.is_finite() || v.abs() > 1e9 {
                return Err(Error::Invalid("growth activation"));
            }
            r.push(v);
        }
        Ok(r)
    }

    pub fn predict(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.predict_with(x, false)
    }

    /// Optional homeostatic readout. Each developed channel is limited
    /// by its own observed activation range, not a supplied input domain.
    /// Raw sensory/affine channels remain unbounded within the motor limits.
    pub fn predict_regulated(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.predict_with(x, true)
    }

    fn coordinates(&self, x: &[f32], regulated: bool) -> Result<Vec<f64>, Error> {
        let raw = self.raw_with(x, regulated)?;
        let mut q = Vec::with_capacity(raw.len());
        for (i, &v) in raw.iter().enumerate() {
            let mut h = if self.norm[i] > 1e-7 {
                (v - dot(&self.basis[i], &q)) / self.norm[i]
            } else {
                0.0
            };
            if regulated && i > self.genes.dimensions {
                let (lo, hi) = self.basis_ranges[i];
                h = h.clamp(lo, hi);
            }
            if !h.is_finite() {
                return Err(Error::Invalid("growth coordinate"));
            }
            q.push(h);
        }
        Ok(q)
    }

    fn predict_with(&self, x: &[f32], regulated: bool) -> Result<Vec<f64>, Error> {
        vector(x, self.genes.dimensions)?;
        if self.basis.is_empty() {
            return Ok(vec![0.0; self.genes.dimensions]);
        }
        let q = self.coordinates(x, regulated)?;
        let mut out = vec![0.0; self.genes.dimensions];
        for (i, &h) in q.iter().enumerate() {
            for (y, w) in out.iter_mut().zip(&self.weights[i]) {
                *y += h * w;
            }
        }
        if out.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
            return Err(Error::Invalid("growth prediction"));
        }
        Ok(out)
    }

    /// Refit only from supplied verified observations; then create up to
    /// births structural channels. All candidate evaluations are charged
    /// by a conservative preflight scalar-work estimate (not measured FLOPs).
    /// The whole transaction is discarded if invalid or over budget.
    pub fn develop(
        &mut self,
        data: &[Sample<'_>],
        births: usize,
        policy: GrowthPolicy,
        max_work: usize,
        max_live: usize,
    ) -> Result<GrowthReceipt, Error> {
        self.develop_inner(data, births, policy, max_work, max_live, None)
    }

    /// Recruit dependency-closed channels from a hereditary repertoire.
    /// The individual starts with its existing structure, not the whole bank.
    /// The same experience-based growth rule selects eligible fragments;
    /// optional random proposals allow new structural innovation.
    pub fn develop_repertoire(
        &mut self,
        data: &[Sample<'_>],
        births: usize,
        structures: &[Structure],
        innovations: usize,
        max_work: usize,
        max_live: usize,
    ) -> Result<GrowthReceipt, Error> {
        if !(1..=8).contains(&structures.len())
            || innovations > 64
            || structures
                .iter()
                .any(|s| s.dimensions != self.genes.dimensions)
            || structures.iter().map(|s| s.links.len()).sum::<usize>() > 128
        {
            return Err(Error::Invalid("growth repertoire"));
        }
        self.develop_inner(
            data,
            births,
            GrowthPolicy::Experience,
            max_work,
            max_live,
            Some((structures, innovations)),
        )
    }

    fn develop_inner(
        &mut self,
        data: &[Sample<'_>],
        births: usize,
        policy: GrowthPolicy,
        max_work: usize,
        max_live: usize,
        repertoire: Option<(&[Structure], usize)>,
    ) -> Result<GrowthReceipt, Error> {
        let d = self.genes.dimensions;
        if !(d + 2..=MAX_SAMPLES).contains(&data.len()) || births > MAX_NODES {
            return Err(Error::Invalid("growth observations"));
        }
        let births = if policy == GrowthPolicy::Frozen {
            0
        } else {
            births.min(self.genes.max_links - self.links.len())
        };
        let n = data.len();
        let width = d + 1 + self.links.len() + births;
        let library_size =
            repertoire.map_or(0, |(s, _)| s.iter().map(|s| s.links.len()).sum::<usize>());
        let proposals = repertoire.map_or(self.genes.proposals, |(_, i)| library_size + i);
        let trials = births * proposals;
        let discovery_work = births * library_size * (8 * width + 8 * library_size + 64);
        let work_bound = n * (width + trials) * (20 * width + 8 * d + 32) + discovery_work;
        // Raw and orthogonalized matrices, candidate vectors, transforms
        // and readout; conservative payload estimate, not process RSS.
        let live = 8 * (n * (4 * width + 4 * d + 18) + 6 * width * width + 6 * width * d)
            + 8192
            + if repertoire.is_some() {
                64 * (library_size + proposals + MAX_NODES)
            } else {
                0
            };
        if work_bound > max_work || live > max_live {
            return Err(Error::Budget);
        }
        for &(x, y) in data {
            vector(x, d)?;
            vector(y, d)?;
        }
        let before = self.links.len();
        let mut pending = self.clone();
        pending.basis.clear();
        pending.norm.clear();
        pending.weights.clear();
        let mut raw = data
            .iter()
            .map(|(x, _)| pending.raw(x))
            .collect::<Result<Vec<_>, _>>()?;
        let mut residual = data
            .iter()
            .map(|(_, y)| y.iter().map(|&v| f64::from(v)).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut q: Vec<Column> = Vec::with_capacity(width);
        for i in 0..(d + 1 + before) {
            let (col, proj, norm) = orthogonalize(raw.iter().map(|r| r[i]).collect(), &q);
            pending.accept(col, proj, norm, &mut q, &mut residual);
        }
        let mut attempted = 0;
        for _ in 0..births {
            let size = q.len();
            let mut best = None;
            let mut best_score = 0.0;
            let mut candidates = if let Some((structures, _)) = repertoire {
                eligible_links(d, &pending.links, structures)
            } else {
                Vec::new()
            };
            let random_count = repertoire.map_or(pending.genes.proposals, |(_, i)| i);
            for _ in 0..random_count {
                let left = (random(&mut pending.rng) as usize) % size;
                let right = (random(&mut pending.rng) as usize) % size;
                let op = match random(&mut pending.rng) % 3 {
                    0 => Op::Add,
                    1 => Op::Multiply,
                    _ => Op::Softsign,
                };
                let (left, right) = if op == Op::Softsign {
                    (left, left)
                } else {
                    (left.min(right), left.max(right))
                };
                candidates.push(Link { op, left, right });
            }
            for link in candidates {
                attempted += 1;
                if pending.links.contains(&link) {
                    continue;
                }
                let values = raw.iter().map(|r| operation(link, r)).collect::<Vec<_>>();
                if values.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
                    continue;
                }
                let (col, projection, norm) = orthogonalize(values.clone(), &q);
                if norm <= 1e-7 {
                    continue;
                }
                let mut gain = 0.0;
                for j in 0..d {
                    let c = col
                        .iter()
                        .zip(&residual)
                        .map(|(a, b)| a * b[j])
                        .sum::<f64>();
                    gain += c * c;
                }
                let score = if policy == GrowthPolicy::Random {
                    1.0
                } else {
                    gain
                };
                if score > best_score {
                    best_score = score;
                    best = Some((link, values, col, projection, norm));
                }
            }
            if best_score <= 1e-10 {
                break;
            }
            let Some((link, values, col, projection, norm)) = best else {
                break;
            };
            pending.links.push(link);
            for (row, value) in raw.iter_mut().zip(values) {
                row.push(value);
            }
            pending.accept(col, projection, norm, &mut q, &mut residual);
        }
        let mse = residual.iter().flatten().map(|v| v * v).sum::<f64>() / (n * d) as f64;
        if !mse.is_finite() {
            return Err(Error::Invalid("growth residual"));
        }
        pending.raw_ranges = (0..q.len())
            .map(|i| range(raw.iter().map(|r| r[i])))
            .collect();
        pending.basis_ranges = q.iter().map(|col| range(col.iter().copied())).collect();
        let receipt = GrowthReceipt {
            links_before: before,
            links_after: pending.links.len(),
            proposals: attempted,
            work_bound,
            charged_work_bound: n * (width + attempted) * (20 * width + 8 * d + 32)
                + discovery_work,
            local_payload_bound: live,
            training_mse: mse,
        };
        *self = pending;
        Ok(receipt)
    }

    fn accept(
        &mut self,
        col: Column,
        proj: Vec<f64>,
        norm: f64,
        q: &mut Vec<Column>,
        residual: &mut [Vec<f64>],
    ) {
        let weights = (0..self.genes.dimensions)
            .map(|j| {
                col.iter()
                    .zip(residual.iter())
                    .map(|(a, b)| a * b[j])
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        for (row, &v) in residual.iter_mut().zip(&col) {
            for (r, &w) in row.iter_mut().zip(&weights) {
                *r -= v * w;
            }
        }
        self.basis.push(proj);
        self.norm.push(norm);
        self.weights.push(weights);
        q.push(col);
    }
}

fn range(values: impl Iterator<Item = f64>) -> (f64, f64) {
    values.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
        (lo.min(v), hi.max(v))
    })
}

/// A link is recruitable when each of its dependencies already exists in
/// the individual's graph. Parent-local indices are never copied blindly.
fn eligible_links(d: usize, current: &[Link], structures: &[Structure]) -> Vec<Link> {
    let base = d + 1;
    let mut candidates = Vec::new();
    for s in structures {
        let mut map: Vec<Option<usize>> = (0..base).map(Some).collect();
        for l in &s.links {
            let mapped = if let (Some(a), Some(b)) = (map[l.left], map[l.right]) {
                let link = Link {
                    op: l.op,
                    left: a.min(b),
                    right: a.max(b),
                };
                if let Some(i) = current.iter().position(|v| *v == link) {
                    Some(base + i)
                } else {
                    if !candidates.contains(&link) {
                        candidates.push(link);
                    }
                    None
                }
            } else {
                None
            };
            map.push(mapped);
        }
    }
    candidates
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn growth_from_experience_is_deterministic_and_transactional() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 8,
            proposals: 64,
        };
        let samples: Vec<_> = [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
            .into_iter()
            .flat_map(|a| {
                [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(move |b| ([a, b], [a * b, a * a * b]))
            })
            .collect();
        let pairs: Vec<_> = samples
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let mut a = Graph::birth(genes).unwrap();
        assert_eq!(a.predict(&[0.7, -0.4]).unwrap(), vec![0.0; 2]);
        let before = serde_json::to_vec(&a).unwrap();
        assert!(
            a.develop(&pairs, 8, GrowthPolicy::Experience, 1, 1_000_000)
                .is_err()
        );
        assert_eq!(before, serde_json::to_vec(&a).unwrap());
        assert!(
            a.develop(&pairs, 8, GrowthPolicy::Experience, 100_000_000, 1)
                .is_err()
        );
        assert_eq!(before, serde_json::to_vec(&a).unwrap());
        let mut b = a.clone();
        let r = a
            .develop(&pairs, 8, GrowthPolicy::Experience, 100_000_000, 1_000_000)
            .unwrap();
        b.develop(&pairs, 8, GrowthPolicy::Experience, 100_000_000, 1_000_000)
            .unwrap();
        assert_eq!(
            serde_json::to_vec(&a).unwrap(),
            serde_json::to_vec(&b).unwrap()
        );
        assert_eq!(a.genes(), genes);
        assert!(r.links_after > 0 && r.links_after <= 8);
        assert!(
            a.links
                .iter()
                .enumerate()
                .all(|(i, l)| l.left < 3 + i && l.right < 3 + i)
        );
        assert!(r.training_mse < 0.01);
        let out = a.predict(&[0.7, -0.4]).unwrap();
        assert!((out[0] + 0.28).abs() < 0.1 && (out[1] + 0.196).abs() < 0.1);
        for (x, _) in &samples {
            let raw = a.predict(x).unwrap();
            let bounded = a.predict_regulated(x).unwrap();
            assert!(raw.iter().zip(bounded).all(|(a, b)| (a - b).abs() < 1e-6));
        }
    }

    #[test]
    fn inherited_repertoire_recruits_dependencies_without_copying_readout() {
        let g = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 8,
            proposals: 32,
        };
        let bank = [Structure::new(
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
        .unwrap()];
        let data: Vec<_> = [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
            .into_iter()
            .flat_map(|a| {
                [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(move |b| ([a, b], [a * b, a * a * b]))
            })
            .collect();
        let refs: Vec<_> = data
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let mut child = Graph::birth(g).unwrap();
        let before = child.checkpoint();
        assert!(
            child
                .develop_repertoire(&refs, 8, &bank, 0, 1, 1_000_000)
                .is_err()
        );
        assert_eq!(before, child.checkpoint());
        let receipt = child
            .develop_repertoire(&refs, 8, &bank, 0, 10_000_000, 1_000_000)
            .unwrap();
        assert_eq!(receipt.links_after, 2);
        assert_eq!(child.links(), &bank[0].links()[..2]);
        assert!(receipt.training_mse < 1e-12);
        let y = child.predict(&[0.35, -0.75]).unwrap();
        assert!((y[0] + 0.2625).abs() < 1e-6 && (y[1] + 0.091875).abs() < 1e-6);
        assert_eq!(child.genes(), g);
    }
}
