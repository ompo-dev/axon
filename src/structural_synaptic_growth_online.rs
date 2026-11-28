//! Incremental square-root least squares over a developed topology.
//! The triangular factor is a sufficient statistic; no replay of raw
//! observations is needed. No task-specific representation is supplied.
use super::codec::{pack, read_real, take, unpack};
use super::{Error, Graph, GrowthGenes, Structure, vector};
use serde::Serialize;
const MAGIC: &[u8; 8] = b"AXGO0002";

#[path = "structural_synaptic_growth_online_development.rs"]
mod development;
pub use development::OnlineDevelopment;
#[path = "structural_synaptic_growth_online_prune.rs"]
mod pruning;
pub use pruning::{PruneReceipt, ReorganizationReceipt};
#[path = "structural_synaptic_growth_online_fusion.rs"]
mod fusion;
pub use fusion::FusionReceipt;
#[path = "structural_synaptic_growth_online_evidence.rs"]
mod evidence;
pub use evidence::{EvidenceGraph, EvidenceMergeReceipt};

#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub struct OnlineGenes {
    pub ridge: f64,
    /// Weight retained per verified observation (1 = no forgetting).
    pub retention: f64,
    /// Clip the norm of the innovation, or None for ordinary least squares.
    pub innovation_limit: Option<f64>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OnlineGraph {
    substrate: Graph,
    config: OnlineGenes,
    /// Packed upper triangular R, with R^T R the information matrix.
    r: Vec<f64>,
    z: Vec<f64>,
    weights: Vec<f64>,
    observations: u64,
    ranges: Vec<(f64, f64)>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OnlineReceipt {
    pub prediction: Vec<f64>,
    pub mse_before: f64,
    pub innovation_scale: f64,
    pub work_bound: usize,
    pub payload_bound: usize,
    pub observations: u64,
    pub reconditioned: bool,
}

fn at(n: usize, i: usize, j: usize) -> usize {
    i * n - i * i.saturating_sub(1) / 2 + j - i
}

// When observations fail to excite a direction for a very long time,
// exponentially decaying the information factor can destroy its rank.
// Restore a weak prior centered on the last learned readout, only when
// needed. The extra rows are charged, not presented as real experiences.
fn append_row(
    n: usize,
    d: usize,
    r: &mut [f64],
    z: &mut [f64],
    row: &mut [f64],
    y: &mut [f64],
) -> Result<(), Error> {
    for i in 0..n {
        let diag = at(n, i, i);
        let h = r[diag].hypot(row[i]);
        // Data-only factors can have completely unobserved coordinates.
        // The regularized learner still checks positive rank in solve().
        if h == 0.0 {
            continue;
        }
        if !h.is_finite() || h < 1e-120 {
            return Err(Error::Invalid("online rank"));
        }
        let c = r[diag] / h;
        let s = row[i] / h;
        r[diag] = h;
        for (j, v) in row.iter_mut().enumerate().skip(i + 1) {
            let k = at(n, i, j);
            let old = r[k];
            r[k] = c * old + s * *v;
            *v = c * *v - s * old;
        }
        for (j, v) in y.iter_mut().enumerate() {
            let k = i * d + j;
            let old = z[k];
            z[k] = c * old + s * *v;
            *v = c * *v - s * old;
        }
    }
    Ok(())
}

impl OnlineGraph {
    pub fn birth(
        genes: GrowthGenes,
        structure: &Structure,
        config: OnlineGenes,
    ) -> Result<Self, Error> {
        if !config.ridge.is_finite()
            || !(1e-8..=1e4).contains(&config.ridge)
            || !config.retention.is_finite()
            || !(0.9..=1.0).contains(&config.retention)
            || config
                .innovation_limit
                .is_some_and(|v| !v.is_finite() || !(1e-6..=1e6).contains(&v))
        {
            return Err(Error::Invalid("online genes"));
        }
        let substrate = Graph::birth_from_structure(genes, structure)?;
        let n = genes.dimensions + 1 + structure.links().len();
        let d = genes.dimensions;
        let mut r = vec![0.0; n * (n + 1) / 2];
        for i in 0..n {
            r[at(n, i, i)] = config.ridge.sqrt();
        }
        Ok(Self {
            substrate,
            config,
            r,
            z: vec![0.0; n * d],
            weights: vec![0.0; n * d],
            observations: 0,
            ranges: vec![],
        })
    }
    /// Calibrate from prior inputs only. Preserve raw affine channels.
    pub fn birth_stabilized(
        genes: GrowthGenes,
        structure: &Structure,
        config: OnlineGenes,
        calibration: &[&[f32]],
    ) -> Result<Self, Error> {
        if !(8..=512).contains(&calibration.len()) {
            return Err(Error::Invalid("online calibration"));
        }
        let mut g = Self::birth(genes, structure, config)?;
        let (n, _) = g.shape();
        g.ranges = vec![(f64::INFINITY, f64::NEG_INFINITY); n];
        for x in calibration {
            for (range, v) in g.ranges.iter_mut().zip(g.substrate.raw(x)?) {
                range.0 = range.0.min(v);
                range.1 = range.1.max(v);
            }
        }
        Ok(g)
    }
    fn features(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        let mut row = self.substrate.raw_with_ranges(x, &self.ranges)?;
        for (v, &(lo, hi)) in row.iter_mut().zip(&self.ranges) {
            *v /= lo.abs().max(hi.abs()).max(0.1);
        }
        Ok(row)
    }
    pub fn structure(&self) -> Structure {
        self.substrate.structure()
    }
    pub fn observations(&self) -> u64 {
        self.observations
    }
    /// New readout with the same structural and calibration substrate,
    /// but no accumulated information, observations or learned weights.
    pub(super) fn fresh(&self) -> Result<Self, Error> {
        let mut next = Self::birth(self.substrate.genes(), &self.structure(), self.config)?;
        next.ranges.clone_from(&self.ranges);
        Ok(next)
    }
    pub(super) fn dimensions(&self) -> usize {
        self.shape().1
    }
    /// Compatibility within one individual, not equality of learned graphs.
    pub(super) fn compatible_substrate(&self, other: &Self) -> bool {
        let base = self.dimensions() + 1;
        self.substrate.genes() == other.substrate.genes()
            && self.config == other.config
            && self.ranges.is_empty() == other.ranges.is_empty()
            && (self.ranges.is_empty() || self.ranges[..base] == other.ranges[..base])
    }
    pub fn prediction_work(&self) -> usize {
        let (n, d) = self.shape();
        8 * n * d + 16 * n + 64
    }
    pub(super) fn maximum_update_work(&self) -> usize {
        let (n, d) = self.shape();
        self.work_bound() + n * (8 * n * n + 8 * n * d + 32 * n + 64)
    }
    pub fn payload_bytes(&self) -> usize {
        (self.r.len() + self.z.len() + self.weights.len() + 2 * self.ranges.len()) * 8
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        let substrate = self.substrate.checkpoint();
        let mut out = Vec::new();
        out.extend((substrate.len() as u32).to_le_bytes());
        out.extend(substrate);
        out.extend(self.observations.to_le_bytes());
        out.extend(self.config.ridge.to_le_bytes());
        out.extend(self.config.retention.to_le_bytes());
        out.extend(self.config.innovation_limit.unwrap_or(0.0).to_le_bytes());
        out.push(u8::from(!self.ranges.is_empty()));
        for &(lo, hi) in &self.ranges {
            out.extend(lo.to_le_bytes());
            out.extend(hi.to_le_bytes());
        }
        for v in self.r.iter().chain(&self.z) {
            out.extend(v.to_le_bytes());
        }
        pack(MAGIC, &out)
    }
    pub fn restore(bytes: &[u8]) -> Result<Self, Error> {
        let mut input = unpack(bytes, MAGIC)?;
        let size = u32::from_le_bytes(take(&mut input)?) as usize;
        let (substrate, tail) = input
            .split_at_checked(size)
            .ok_or(Error::Invalid("online substrate"))?;
        input = tail;
        let substrate = Graph::restore(substrate)?;
        if !substrate.basis.is_empty() {
            return Err(Error::Invalid("online substrate state"));
        }
        let observations = u64::from_le_bytes(take(&mut input)?);
        if observations > 1_000_000 {
            return Err(Error::Invalid("online position"));
        }
        let ridge = read_real(&mut input)?;
        let retention = read_real(&mut input)?;
        let limit = read_real(&mut input)?;
        let mut result = Self::birth(
            substrate.genes(),
            &substrate.structure(),
            OnlineGenes {
                ridge,
                retention,
                innovation_limit: if limit == 0.0 { None } else { Some(limit) },
            },
        )?;
        if result.substrate.checkpoint() != substrate.checkpoint() {
            return Err(Error::Invalid("online substrate identity"));
        }
        let [regulated] = take::<1>(&mut input)?;
        if regulated > 1 {
            return Err(Error::Invalid("online regulation flag"));
        }
        if regulated == 1 {
            for _ in 0..result.shape().0 {
                let lo = read_real(&mut input)?;
                let hi = read_real(&mut input)?;
                if lo > hi || lo.abs() > 1e9 || hi.abs() > 1e9 {
                    return Err(Error::Invalid("online ranges"));
                }
                result.ranges.push((lo, hi));
            }
        }
        for v in result.r.iter_mut().chain(result.z.iter_mut()) {
            *v = read_real(&mut input)?;
        }
        if !input.is_empty() {
            return Err(Error::Invalid("online wire tail"));
        }
        let (n, d) = result.shape();
        result.weights = solve(n, d, &result.r, &result.z)?;
        result.observations = observations;
        Ok(result)
    }
    fn shape(&self) -> (usize, usize) {
        let d = self.substrate.genes().dimensions;
        (d + 1 + self.substrate.links().len(), d)
    }
    fn predict_features(&self, x: &[f64]) -> Result<Vec<f64>, Error> {
        let (_, d) = self.shape();
        let mut out = vec![0.0; d];
        for (row, &v) in self.weights.chunks_exact(d).zip(x) {
            for (y, w) in out.iter_mut().zip(row) {
                *y += v * w;
            }
        }
        if out.iter().any(|v| !v.is_finite() || v.abs() > 1e9) {
            return Err(Error::Invalid("online prediction"));
        }
        Ok(out)
    }
    pub fn predict(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.predict_features(&self.features(x)?)
    }
    /// Fixed upper bound on modeled scalar work, excluding allocation and
    /// external provenance checks. Includes solve, transaction copy and
    /// QR row update. Independent of observation count.
    pub fn work_bound(&self) -> usize {
        let (n, d) = self.shape();
        16 * n * n + 16 * n * d + 32 * n + 64
    }
    pub fn payload_bound(&self) -> usize {
        let (n, d) = self.shape();
        2 * self.payload_bytes() + 8 * (2 * n + 4 * d) + 4096
    }
    /// Predict, verify, then assimilate one externally verified observation.
    /// A failed update leaves the entire state untouched.
    pub fn observe(
        &mut self,
        x: &[f32],
        actual: &[f32],
        max_work: usize,
        max_live: usize,
    ) -> Result<OnlineReceipt, Error> {
        let (n, d) = self.shape();
        let emergency = (0..n).any(|i| self.r[at(n, i, i)] * self.config.retention.sqrt() < 1e-6);
        let refresh = !self.ranges.is_empty()
            && self.config.retention < 1.0
            && (self.observations + 1).is_multiple_of(16);
        let regularize = emergency || refresh;
        let work = self.work_bound()
            + if regularize {
                n * (8 * n * n + 8 * n * d + 32 * n + 64)
            } else {
                0
            };
        let live = self.payload_bound();
        if work > max_work || live > max_live || self.observations >= 1_000_000 {
            return Err(Error::Budget);
        }
        vector(actual, d)?;
        let mut row = self.features(x)?;
        let prediction = self.predict_features(&row)?;
        let error: Vec<_> = actual
            .iter()
            .zip(&prediction)
            .map(|(&a, &b)| f64::from(a) - b)
            .collect();
        let mse = error.iter().map(|v| v * v).sum::<f64>() / d as f64;
        let scale = self
            .config
            .innovation_limit
            .map_or(1.0, |limit| (limit / (mse.sqrt().max(1e-12))).min(1.0));
        let mut y: Vec<_> = prediction
            .iter()
            .zip(error)
            .map(|(a, b)| a + scale * b)
            .collect();
        let mut r = self.r.clone();
        let mut z = self.z.clone();
        let decay = self.config.retention.sqrt();
        for v in r.iter_mut().chain(z.iter_mut()) {
            *v *= decay;
        }
        if regularize {
            let strength = if refresh {
                (self.config.ridge * (1.0 - self.config.retention.powi(16)))
                    .sqrt()
                    .max(1e-3)
            } else {
                1e-3
            };
            for i in 0..n {
                let mut prior = vec![0.0; n];
                prior[i] = strength;
                let mut target = self.weights[i * d..(i + 1) * d]
                    .iter()
                    .map(|w| if refresh { 0.0 } else { w * strength })
                    .collect::<Vec<_>>();
                append_row(n, d, &mut r, &mut z, &mut prior, &mut target)?;
            }
        }
        append_row(n, d, &mut r, &mut z, &mut row, &mut y)?;
        let weights = solve(n, d, &r, &z)?;
        self.r = r;
        self.z = z;
        self.weights = weights;
        self.observations += 1;
        Ok(OnlineReceipt {
            prediction,
            mse_before: mse,
            innovation_scale: scale,
            work_bound: work,
            payload_bound: live,
            observations: self.observations,
            reconditioned: regularize,
        })
    }
}

fn solve(n: usize, d: usize, r: &[f64], z: &[f64]) -> Result<Vec<f64>, Error> {
    let mut weights = z.to_vec();
    for i in (0..n).rev() {
        let diag = r[at(n, i, i)];
        if !(1e-120..=1e120).contains(&diag) {
            return Err(Error::Invalid("online rank"));
        }
        for j in 0..d {
            let mut v = weights[i * d + j];
            for k in i + 1..n {
                v -= r[at(n, i, k)] * weights[k * d + j];
            }
            weights[i * d + j] = v / diag;
        }
    }
    if r.iter()
        .chain(z)
        .chain(&weights)
        .any(|v| !v.is_finite() || v.abs() > 1e120)
    {
        return Err(Error::Invalid("online state"));
    }
    Ok(weights)
}

/// Feedback-driven competition between predictions supplied by the caller.
/// The mixture precedes feedback; no future observation enters its weights.
#[derive(Debug, Clone, Serialize)]
pub struct PredictionCompetition {
    scores: Vec<f64>,
    retention: f64,
    temperature: f64,
    dimensions: usize,
}
impl PredictionCompetition {
    pub fn new(
        count: usize,
        dimensions: usize,
        retention: f64,
        temperature: f64,
    ) -> Result<Self, Error> {
        if !(2..=8).contains(&count)
            || !(1..=8).contains(&dimensions)
            || !(0.9..=0.999).contains(&retention)
            || !(0.001..=1.0).contains(&temperature)
        {
            return Err(Error::Invalid("competition config"));
        }
        Ok(Self {
            scores: vec![0.0; count],
            retention,
            temperature,
            dimensions,
        })
    }
    pub fn weights(&self) -> Vec<f64> {
        let best = self.scores.iter().copied().fold(f64::INFINITY, f64::min);
        let mut weights = self
            .scores
            .iter()
            .map(|v| (-(v - best) / self.temperature).exp())
            .collect::<Vec<_>>();
        let total = weights.iter().sum::<f64>();
        for v in &mut weights {
            *v /= total;
        }
        weights
    }
    pub fn combine(&self, predictions: &[&[f64]]) -> Result<Vec<f64>, Error> {
        if predictions.len() != self.scores.len()
            || predictions.iter().any(|p| {
                p.len() != self.dimensions || p.iter().any(|v| !v.is_finite() || v.abs() > 1e9)
            })
        {
            return Err(Error::Invalid("competition prediction"));
        }
        let mut output = vec![0.0; self.dimensions];
        for (p, w) in predictions.iter().zip(self.weights()) {
            for (v, &x) in output.iter_mut().zip(*p) {
                *v += w * x;
            }
        }
        Ok(output)
    }
    pub fn verify(&mut self, predictions: &[&[f64]], actual: &[f32]) -> Result<Vec<f64>, Error> {
        vector(actual, self.dimensions)?;
        let output = self.combine(predictions)?;
        let losses = predictions
            .iter()
            .map(|p| {
                p.iter()
                    .zip(actual)
                    .map(|(&a, &b)| (a - f64::from(b)).powi(2))
                    .sum::<f64>()
            })
            .collect::<Vec<_>>();
        let maximum = losses.iter().copied().fold(0.0_f64, f64::max).max(1e-12);
        for (score, loss) in self.scores.iter_mut().zip(losses) {
            *score = self.retention * *score + (1.0 - self.retention) * loss / maximum;
        }
        Ok(output)
    }
    pub fn work_bound(&self) -> usize {
        self.scores.len() * (16 * self.dimensions + 32) + 64
    }
    /// A coordinatewise weighted median, with weights from past feedback.
    /// A single extreme forecast with < half the weight cannot drag all
    /// other forecasts toward it.
    pub fn verify_median(
        &mut self,
        predictions: &[&[f64]],
        actual: &[f32],
    ) -> Result<Vec<f64>, Error> {
        let weights = self.weights();
        self.verify(predictions, actual)?;
        let mut result = Vec::with_capacity(self.dimensions);
        for i in 0..self.dimensions {
            let mut values = predictions
                .iter()
                .zip(&weights)
                .map(|(p, &w)| (p[i], w))
                .collect::<Vec<_>>();
            values.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut total = 0.0;
            let mut value = values[values.len() - 1].0;
            for (x, w) in values {
                total += w;
                if total >= 0.5 {
                    value = x;
                    break;
                }
            }
            result.push(value);
        }
        Ok(result)
    }
    pub fn median_work_bound(&self) -> usize {
        self.work_bound() + self.dimensions * self.scores.len() * self.scores.len() * 8
    }
    pub fn payload_bound(&self) -> usize {
        8 * self.scores.len() * (self.dimensions + 4) + 512
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Link, Op};
    use super::*;
    #[test]
    fn incremental_matches_analytic_ridge_and_rolls_back() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 32,
        };
        let structure = Structure::new(2, vec![]).unwrap();
        let cfg = OnlineGenes {
            ridge: 0.01,
            retention: 1.0,
            innovation_limit: None,
        };
        let mut g = OnlineGraph::birth(genes, &structure, cfg).unwrap();
        // Orthogonal design with closed-form ridge weights.
        for _ in 0..10 {
            for a in [-1.0_f32, 1.0] {
                for b in [-1.0_f32, 1.0] {
                    g.observe(&[a, b], &[2.0 * a + 0.5 * b, 3.0 * b], 100_000, 100_000)
                        .unwrap();
                }
            }
        }
        let y = g.predict(&[0.25, -0.75]).unwrap();
        let f = 40.0 / 40.01;
        assert!((y[0] - 0.125 * f).abs() < 1e-10);
        assert!((y[1] + 2.25 * f).abs() < 1e-10);
        let before = serde_json::to_vec(&g).unwrap();
        assert!(
            g.observe(&[0.5, 0.5], &[1.0, 1.0], g.work_bound() - 1, 100_000)
                .is_err()
        );
        assert!(
            g.observe(&[0.5, 0.5], &[1.0, 1.0], 100_000, g.payload_bound() - 1)
                .is_err()
        );
        assert!(
            g.observe(&[f32::NAN, 0.0], &[1.0, 1.0], 100_000, 100_000)
                .is_err()
        );
        assert_eq!(before, serde_json::to_vec(&g).unwrap());
        let nonlinear = Structure::new(
            2,
            vec![Link {
                op: Op::Multiply,
                left: 1,
                right: 2,
            }],
        )
        .unwrap();
        let mut h = OnlineGraph::birth(genes, &nonlinear, cfg).unwrap();
        for _ in 0..10 {
            for a in [-1.0_f32, 1.0] {
                for b in [-1.0_f32, 1.0] {
                    h.observe(&[a, b], &[a * b, -a * b], 100_000, 100_000)
                        .unwrap();
                }
            }
        }
        assert!((h.predict(&[0.4, -0.3]).unwrap()[0] + 0.12 * f).abs() < 1e-7);
        assert_eq!(h.observations(), 40);
        assert_eq!(h.structure(), nonlinear);
    }

    #[test]
    fn dormant_directions_remain_relearnable() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 32,
        };
        let structure = Structure::new(2, vec![]).unwrap();
        let mut g = OnlineGraph::birth(
            genes,
            &structure,
            OnlineGenes {
                ridge: 0.01,
                retention: 0.9,
                innovation_limit: None,
            },
        )
        .unwrap();
        let mut reconditioned = 0;
        for _ in 0..10000 {
            let r = g
                .observe(&[1.0, 0.0], &[2.0, 0.0], 100_000, 100_000)
                .unwrap();
            reconditioned += usize::from(r.reconditioned);
        }
        assert!(reconditioned > 0);
        assert_eq!(g.observations(), 10000);
        let bytes = g.payload_bytes();
        for i in 0..200 {
            let b = if i % 2 == 0 { 1.0 } else { -1.0 };
            g.observe(&[1.0, b], &[2.0, 3.0 * b], 100_000, 100_000)
                .unwrap();
        }
        assert!((g.predict(&[1.0, 0.5]).unwrap()[1] - 1.5).abs() < 1e-5);
        assert_eq!(bytes, g.payload_bytes());
        let before = g.checkpoint();
        let mut restored = OnlineGraph::restore(&before).unwrap();
        assert_eq!(before, restored.checkpoint());
        assert_eq!(
            g.predict(&[0.0, 0.25]).unwrap(),
            restored.predict(&[0.0, 0.25]).unwrap()
        );
        let mut broken = before.clone();
        broken[30] ^= 1;
        assert!(OnlineGraph::restore(&broken).is_err());
        assert!(OnlineGraph::restore(&g.structure().to_bytes()).is_err());
        g.observe(&[1.0, 0.5], &[2.0, 1.5], 100_000, 100_000)
            .unwrap();
        restored
            .observe(&[1.0, 0.5], &[2.0, 1.5], 100_000, 100_000)
            .unwrap();
        assert_eq!(g.checkpoint(), restored.checkpoint());
    }
    #[test]
    fn competition_changes_with_verified_experience_only() {
        let mut c = PredictionCompetition::new(2, 2, 0.95, 0.05).unwrap();
        let a = [1.0, 1.0];
        let b = [-1.0, -1.0];
        let p = [a.as_slice(), b.as_slice()];
        assert_eq!(c.verify(&p, &[1.0, 1.0]).unwrap(), vec![0.0, 0.0]);
        for _ in 0..100 {
            c.verify(&p, &[1.0, 1.0]).unwrap();
        }
        assert!(c.weights()[0] > 0.99);
        for _ in 0..100 {
            c.verify(&p, &[-1.0, -1.0]).unwrap();
        }
        assert!(c.weights()[1] > 0.99);
    }
}
