//! Exact fusion of adjacent, caller-identified observation segments when
//! the missing feature columns are provably reconstructible from the
//! observed support. Retain data-only sufficient statistics, not raw rows.
//! This opt-in learner has fixed topology, no forgetting and no clipping.
use super::super::codec::{pack, read_real, take, unpack_limited};
use super::super::{Error, GrowthGenes, Op, Structure, vector};
use super::{OnlineGenes, OnlineGraph, OnlineReceipt, append_row, at, solve};
use serde::Serialize;

#[derive(Clone, Debug, Serialize)]
pub struct EvidenceGraph {
    model: OnlineGraph,
    stream: u64,
    start: u64,
    support: u16,
    factor: Vec<f64>,
    rhs: Vec<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub struct EvidenceMergeReceipt {
    pub accepted: bool,
    pub observations: u64,
    pub work_bound: usize,
    pub payload_bound: usize,
}

// Intern a bounded expression DAG; equality is syntactic, never guessed
// from matching values on a small sample. An unseen nonzero axis is exactly
// zero for all rows in that segment. No distributional extrapolation.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Term {
    Constant(u64),
    Input(usize),
    Add(usize, usize),
    Multiply(usize, usize),
    Softsign(usize),
}
fn intern(terms: &mut Vec<Term>, term: Term) -> usize {
    if let Some(i) = terms.iter().position(|v| *v == term) {
        i
    } else {
        terms.push(term);
        terms.len() - 1
    }
}
fn constant(terms: &mut Vec<Term>, v: f64) -> usize {
    intern(
        terms,
        Term::Constant(if v == 0.0 { 0 } else { v.to_bits() }),
    )
}
fn value(terms: &[Term], i: usize) -> Option<f64> {
    if let Term::Constant(bits) = terms[i] {
        Some(f64::from_bits(bits))
    } else {
        None
    }
}
fn expressions(terms: &mut Vec<Term>, s: &Structure, support: u16) -> Vec<usize> {
    let mut out = vec![constant(terms, 1.0)];
    for i in 0..s.dimensions() {
        out.push(if support & (1 << i) == 0 {
            constant(terms, 0.0)
        } else {
            intern(terms, Term::Input(i))
        });
    }
    for link in s.links() {
        let a = out[link.left];
        let b = out[link.right];
        let av = value(terms, a);
        let bv = value(terms, b);
        let id = match link.op {
            Op::Add => match (av, bv) {
                (Some(x), Some(y)) => constant(terms, x + y),
                (Some(0.0), _) => b,
                (_, Some(0.0)) => a,
                _ => intern(terms, Term::Add(a.min(b), a.max(b))),
            },
            Op::Multiply => match (av, bv) {
                (Some(x), Some(y)) => constant(terms, x * y),
                (Some(0.0), _) | (_, Some(0.0)) => constant(terms, 0.0),
                (Some(1.0), _) => b,
                (_, Some(1.0)) => a,
                _ => intern(terms, Term::Multiply(a.min(b), a.max(b))),
            },
            Op::Softsign => {
                if let Some(x) = av {
                    constant(terms, x / (1.0 + x.abs()))
                } else {
                    intern(terms, Term::Softsign(a))
                }
            }
        };
        out.push(id);
    }
    out
}
fn lift(source: &Structure, target: &Structure, support: u16) -> Option<Vec<(usize, f64)>> {
    let mut terms = Vec::new();
    let old = expressions(&mut terms, source, support);
    let new = expressions(&mut terms, target, support);
    new.into_iter()
        .map(|id| {
            if let Some(v) = value(&terms, id) {
                if v.is_finite() && v.abs() <= 1e9 {
                    Some((0, v))
                } else {
                    None
                }
            } else {
                old.iter().position(|&i| i == id).map(|i| (i, 1.0))
            }
        })
        .collect()
}

impl EvidenceGraph {
    pub fn birth(
        genes: GrowthGenes,
        structure: &Structure,
        ridge: f64,
        stream: u64,
        start: u64,
    ) -> Result<Self, Error> {
        if stream == 0 || start == u64::MAX {
            return Err(Error::Invalid("evidence identity"));
        }
        let model = OnlineGraph::birth(
            genes,
            structure,
            OnlineGenes {
                ridge,
                retention: 1.0,
                innovation_limit: None,
            },
        )?;
        let (n, d) = model.shape();
        Ok(Self {
            model,
            stream,
            start,
            support: 0,
            factor: vec![0.0; n * (n + 1) / 2],
            rhs: vec![0.0; n * d],
        })
    }
    pub fn predict(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.model.predict(x)
    }
    pub fn structure(&self) -> Structure {
        self.model.structure()
    }
    pub fn observations(&self) -> u64 {
        self.model.observations()
    }
    pub fn payload_bytes(&self) -> usize {
        self.model.payload_bytes() + 8 * (self.factor.len() + self.rhs.len()) + 24
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut body = Vec::new();
        let model = self.model.checkpoint();
        body.extend((model.len() as u32).to_le_bytes());
        body.extend(model);
        body.extend(self.stream.to_le_bytes());
        body.extend(self.start.to_le_bytes());
        body.extend(self.support.to_le_bytes());
        for v in self.factor.iter().chain(&self.rhs) {
            body.extend(v.to_le_bytes());
        }
        pack(b"AXGE0001", &body)
    }
    pub fn restore(bytes: &[u8]) -> Result<Self, Error> {
        let mut input = unpack_limited(bytes, b"AXGE0001", 65_536)?;
        let size = u32::from_le_bytes(take(&mut input)?) as usize;
        let (model, tail) = input
            .split_at_checked(size)
            .ok_or(Error::Invalid("evidence model length"))?;
        input = tail;
        let model = OnlineGraph::restore(model)?;
        let stream = u64::from_le_bytes(take(&mut input)?);
        let start = u64::from_le_bytes(take(&mut input)?);
        let support = u16::from_le_bytes(take(&mut input)?);
        let (n, d) = model.shape();
        if stream == 0
            || start == u64::MAX
            || start.checked_add(model.observations()).is_none()
            || model.config.retention != 1.0
            || model.config.innovation_limit.is_some()
            || !model.ranges.is_empty()
            || support >> d != 0
        {
            return Err(Error::Invalid("evidence metadata"));
        }
        let mut factor = vec![0.0; n * (n + 1) / 2];
        let mut rhs = vec![0.0; n * d];
        for v in factor.iter_mut().chain(&mut rhs) {
            *v = read_real(&mut input)?;
        }
        if !input.is_empty() || factor.iter().chain(&rhs).any(|v| v.abs() > 1e120) {
            return Err(Error::Invalid("evidence payload"));
        }
        let close = |a: f64, b: f64| (a - b).abs() <= 1e-8 * (1.0 + a.abs() + b.abs());
        for i in 0..n {
            if factor[at(n, i, i)] < 0.0 {
                return Err(Error::Invalid("evidence rank"));
            }
            if i > 0 && i <= d {
                let norm = (0..=i).any(|r| factor[at(n, r, i)] != 0.0);
                if norm != (support & (1 << (i - 1)) != 0) {
                    return Err(Error::Invalid("evidence support"));
                }
            }
            for j in i..n {
                let observed = (0..=i)
                    .map(|r| factor[at(n, r, i)] * factor[at(n, r, j)])
                    .sum::<f64>();
                let regularized = (0..=i)
                    .map(|r| model.r[at(n, r, i)] * model.r[at(n, r, j)])
                    .sum::<f64>();
                if !close(
                    observed + if i == j { model.config.ridge } else { 0.0 },
                    regularized,
                ) {
                    return Err(Error::Invalid("evidence information"));
                }
            }
            for j in 0..d {
                let observed = (0..=i)
                    .map(|r| factor[at(n, r, i)] * rhs[r * d + j])
                    .sum::<f64>();
                let regularized = (0..=i)
                    .map(|r| model.r[at(n, r, i)] * model.z[r * d + j])
                    .sum::<f64>();
                if !close(observed, regularized) {
                    return Err(Error::Invalid("evidence targets"));
                }
            }
        }
        if !close(factor[0] * factor[0], model.observations() as f64) {
            return Err(Error::Invalid("evidence count"));
        }
        Ok(Self {
            model,
            stream,
            start,
            support,
            factor,
            rhs,
        })
    }
    fn end(&self) -> Result<u64, Error> {
        self.start
            .checked_add(self.observations())
            .ok_or(Error::Invalid("evidence end"))
    }

    /// Position must be the next ordinal on this segment. The source is
    /// responsible for assigning truthful stream/ordinal identities.
    pub fn observe(
        &mut self,
        position: u64,
        x: &[f32],
        y: &[f32],
        max_work: usize,
        max_live: usize,
    ) -> Result<OnlineReceipt, Error> {
        if position != self.end()? || position == u64::MAX {
            return Err(Error::Invalid("evidence sequence"));
        }
        let (n, d) = self.model.shape();
        let extra = 8 * n * n + 8 * n * d + 32 * n + 64;
        let live = self.model.payload_bound() + 16 * (self.factor.len() + self.rhs.len()) + 4096;
        if live > max_live || extra + self.model.maximum_update_work() > max_work {
            return Err(Error::Budget);
        }
        vector(y, d)?;
        let mut row = self.model.features(x)?;
        let mut target: Vec<_> = y.iter().map(|&v| f64::from(v)).collect();
        let mut r = self.factor.clone();
        let mut z = self.rhs.clone();
        append_row(n, d, &mut r, &mut z, &mut row, &mut target)?;
        if r.iter()
            .chain(&z)
            .any(|v| !v.is_finite() || v.abs() > 1e120)
        {
            return Err(Error::Invalid("evidence factor"));
        }
        let mut receipt = self.model.observe(x, y, max_work - extra, max_live)?;
        receipt.work_bound += extra;
        receipt.payload_bound = live;
        for (i, &v) in x.iter().enumerate() {
            if v != 0.0 {
                self.support |= 1 << i;
            }
        }
        self.factor = r;
        self.rhs = z;
        Ok(receipt)
    }

    /// Merge only adjacent nonoverlapping segments of one stream.
    /// Reject unknown historical feature columns. One ridge prior is
    /// applied after combining data-only factors; no example is replayed.
    pub fn merge(
        &self,
        other: &Self,
        max_work: usize,
        max_live: usize,
    ) -> Result<(Option<Self>, EvidenceMergeReceipt), Error> {
        let total = self.observations() + other.observations();
        if self.stream != other.stream
            || self.observations() == 0
            || other.observations() == 0
            || total > 1_000_000
            || (self.end()? != other.start && other.end()? != self.start)
            || !self.model.compatible_substrate(&other.model)
        {
            return Err(Error::Invalid("evidence overlap or identity"));
        }
        let (a, d) = self.model.shape();
        let (b, _) = other.model.shape();
        let k = (a + b - d - 1).min(d + 1 + self.model.substrate.genes().max_links);
        let (base_work, base_live) = self.model.fusion_budget(&other.model);
        let work = base_work
            + (a + b + k) * (16 * k * k + 16 * k * d + 64 * k)
            + 8192
            + 64 * (a + b + k).pow(2);
        let live =
            base_live + self.payload_bytes() + other.payload_bytes() + 32 * k * (k + d) + 8192;
        if work > max_work || live > max_live {
            return Err(Error::Budget);
        }
        let receipt = |accepted| EvidenceMergeReceipt {
            accepted,
            observations: if accepted { total } else { 0 },
            work_bound: work,
            payload_bound: live,
        };
        let (Some(mut model), _) = self.model.fuse(&other.model, 0.5, base_work, base_live)? else {
            return Ok((None, receipt(false)));
        };
        let structure = model.structure();
        let (k, _) = model.shape();
        let mut r = vec![0.0; k * (k + 1) / 2];
        let mut z = vec![0.0; k * d];
        for source in [self, other] {
            let (n, _) = source.model.shape();
            let Some(mapping) = lift(&source.structure(), &structure, source.support) else {
                return Ok((None, receipt(false)));
            };
            for i in 0..n {
                let mut row = mapping
                    .iter()
                    .map(|&(j, c)| {
                        if j >= i {
                            c * source.factor[at(n, i, j)]
                        } else {
                            0.0
                        }
                    })
                    .collect::<Vec<_>>();
                let mut target = source.rhs[i * d..(i + 1) * d].to_vec();
                append_row(k, d, &mut r, &mut z, &mut row, &mut target)?;
            }
        }
        model = model.fresh()?;
        for i in 0..k {
            let mut row = vec![0.0; k];
            for j in i..k {
                row[j] = r[at(k, i, j)];
            }
            let mut target = z[i * d..(i + 1) * d].to_vec();
            append_row(k, d, &mut model.r, &mut model.z, &mut row, &mut target)?;
        }
        model.weights = solve(k, d, &model.r, &model.z)?;
        model.observations = total;
        Ok((
            Some(Self {
                model,
                stream: self.stream,
                start: self.start.min(other.start),
                support: self.support | other.support,
                factor: r,
                rhs: z,
            }),
            receipt(true),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::Link;
    use super::*;
    #[test]
    fn adjacent_support_lift_matches_replay_and_rejects_overlap() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 32,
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
            vec![
                Link {
                    op: Op::Multiply,
                    left: 2,
                    right: 2,
                },
                Link {
                    op: Op::Add,
                    left: 0,
                    right: 3,
                },
            ],
        )
        .unwrap();
        let mut left = EvidenceGraph::birth(genes, &a, 0.01, 17, 0).unwrap();
        let mut right = EvidenceGraph::birth(genes, &b, 0.01, 17, 64).unwrap();
        let mut rows = Vec::new();
        for i in 0..128 {
            let v = (i % 13) as f32 / 6.0 - 1.0;
            let x = if i < 64 { [v, 0.0] } else { [0.0, v] };
            let y = [x[0] * x[0], x[1] * x[1]];
            if i < 64 {
                left.observe(i, &x, &y, 1_000_000, 262_144).unwrap();
            } else {
                right.observe(i, &x, &y, 1_000_000, 262_144).unwrap();
            }
            rows.push((x, y));
        }
        assert!(left.merge(&left, 10_000_000, 262_144).is_err());
        let (merged, receipt) = left.merge(&right, 10_000_000, 262_144).unwrap();
        let mut merged = merged.unwrap();
        assert!(receipt.accepted);
        assert_eq!(merged.observations(), 128);
        let mut replay = EvidenceGraph::birth(genes, &merged.structure(), 0.01, 17, 0).unwrap();
        for (i, (x, y)) in rows.iter().enumerate() {
            replay.observe(i as u64, x, y, 1_000_000, 262_144).unwrap();
        }
        for x in [[0.4, 0.5], [-0.6, 0.2], [0.0, 0.0]] {
            let a = merged.predict(&x).unwrap();
            let b = replay.predict(&x).unwrap();
            assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-9));
        }
        assert!(
            merged
                .observe(127, &[0.5, 0.5], &[0.25, 0.25], 1_000_000, 262_144)
                .is_err()
        );
        merged
            .observe(128, &[0.5, 0.5], &[0.25, 0.25], 1_000_000, 262_144)
            .unwrap();
        assert_eq!(merged.observations(), 129);
        let checkpoint = merged.checkpoint();
        let mut restored = EvidenceGraph::restore(&checkpoint).unwrap();
        assert_eq!(checkpoint, restored.checkpoint());
        restored
            .observe(129, &[0.25, 0.5], &[0.0625, 0.25], 1_000_000, 262_144)
            .unwrap();
        merged
            .observe(129, &[0.25, 0.5], &[0.0625, 0.25], 1_000_000, 262_144)
            .unwrap();
        assert_eq!(merged.checkpoint(), restored.checkpoint());
        let mut broken = checkpoint;
        broken[20] ^= 1;
        assert!(EvidenceGraph::restore(&broken).is_err());
    }

    #[test]
    fn unknown_cross_statistics_are_not_invented() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 32,
        };
        let a = Structure::new(2, vec![]).unwrap();
        let b = Structure::new(
            2,
            vec![Link {
                op: Op::Multiply,
                left: 1,
                right: 2,
            }],
        )
        .unwrap();
        let mut left = EvidenceGraph::birth(genes, &a, 0.01, 17, 0).unwrap();
        let mut right = EvidenceGraph::birth(genes, &b, 0.01, 17, 16).unwrap();
        for i in 0..16 {
            let x = [(i as f32 + 1.0) / 16.0, 0.5];
            left.observe(i, &x, &[x[0] * x[1], 0.0], 1_000_000, 262_144)
                .unwrap();
            right
                .observe(i + 16, &x, &[x[0] * x[1], 0.0], 1_000_000, 262_144)
                .unwrap();
        }
        let before = left.checkpoint();
        let (model, receipt) = left.merge(&right, 10_000_000, 262_144).unwrap();
        assert!(model.is_none() && !receipt.accepted);
        assert_eq!(before, left.checkpoint());
        assert!(left.merge(&right, 1, 262_144).is_err());
    }
}
