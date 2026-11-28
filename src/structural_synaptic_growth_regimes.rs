//! Bounded dormant readouts for recurring, unlabelled regimes.
//! No environment ID enters the motor. Only verified prediction errors
//! can cause recall or allocation. No training updates to dormant models.
use super::codec::{pack, read_real, take, unpack_limited};
use super::{Error, OnlineGraph, ReorganizationReceipt, Sample, Structure, vector};
use serde::Serialize;
const ARCHIVE_MAGIC: &[u8; 8] = b"AXGA0001";

#[derive(Debug, Clone, Copy, Serialize)]
pub struct RegimeGenes {
    pub capacity: usize,
    pub window: usize,
    pub maturity: u64,
    pub surprise_ratio: f64,
    pub error_floor: f64,
    pub improvement_ratio: f64,
    pub loss_cap: f64,
}

#[derive(Clone, Debug, Serialize)]
struct Trace {
    model: OnlineGraph,
    typical: f64,
    last_used: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegimeMemory {
    genes: RegimeGenes,
    traces: Vec<Trace>,
    active: usize,
    clock: u64,
}

#[derive(Clone, Debug, Serialize)]
pub struct RegimeReceipt {
    pub predictions: Vec<Vec<f64>>,
    pub active_before: usize,
    pub active_after: usize,
    pub surprise: bool,
    pub recalled: bool,
    pub preserved: bool,
    pub fusion_attempted: bool,
    pub fused: bool,
    pub allocated: bool,
    pub evicted: bool,
    pub traces: usize,
    pub evaluated: usize,
    pub work_bound: usize,
    pub payload_bound: usize,
}

fn loss(p: &[f64], y: &[f32], cap: f64) -> f64 {
    (p.iter()
        .zip(y)
        .map(|(&a, &b)| (a - f64::from(b)).powi(2))
        .sum::<f64>()
        / y.len() as f64)
        .min(cap)
}

impl RegimeMemory {
    pub fn birth(template: OnlineGraph, genes: RegimeGenes) -> Result<Self, Error> {
        if template.observations() != 0
            || !(1..=8).contains(&genes.capacity)
            || !(2..=32).contains(&genes.window)
            || genes.maturity < genes.window as u64
            || genes.maturity > 1_000_000
            || !(1.1..=32.0).contains(&genes.surprise_ratio)
            || !(1e-8..=1.0).contains(&genes.error_floor)
            || !(0.1..=0.99).contains(&genes.improvement_ratio)
            || !(genes.error_floor..=100.0).contains(&genes.loss_cap)
        {
            return Err(Error::Invalid("regime genes"));
        }
        Ok(Self {
            genes,
            traces: vec![Trace {
                model: template,
                typical: genes.error_floor,
                last_used: 0,
            }],
            active: 0,
            clock: 0,
        })
    }
    pub fn predict(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.traces[self.active].model.predict(x)
    }
    pub fn trace_count(&self) -> usize {
        self.traces.len()
    }
    pub fn payload_bytes(&self) -> usize {
        self.traces.iter().map(|t| t.model.payload_bytes()).sum()
    }

    /// Entire window predicted from the pre-window active state; no outcome
    /// within this block enters any reported prediction. After verification,
    /// select a previously dormant readout or allocate a fresh one on
    /// surprise. Train just the chosen readout. Capacity=1 is a reset control.
    pub fn observe_window(
        &mut self,
        data: &[Sample<'_>],
        max_work: usize,
        max_live: usize,
    ) -> Result<RegimeReceipt, Error> {
        if data.len() != self.genes.window || self.clock >= 1_000_000 {
            return Err(Error::Invalid("regime window"));
        }
        let template = &self.traces[self.active].model;
        let d = template.dimensions();
        for &(x, y) in data {
            vector(x, d)?;
            vector(y, d)?;
        }
        let query = template.prediction_work() + 8 * d + 8;
        let overhead = 8192 + self.genes.capacity * 4096 + data.len() * d * 32;
        let live =
            self.payload_bytes() + template.payload_bound() + template.payload_bytes() + overhead;
        if live > max_live || data.len() * query > max_work {
            return Err(Error::Budget);
        }
        let before = self.active;
        let predictions = data
            .iter()
            .map(|(x, _)| template.predict(x))
            .collect::<Result<Vec<_>, _>>()?;
        let active_loss = predictions
            .iter()
            .zip(data)
            .map(|(p, (_, y))| loss(p, y, self.genes.loss_cap))
            .sum::<f64>()
            / data.len() as f64;
        let active = &self.traces[before];
        let surprise = active.model.observations() >= self.genes.maturity
            && active_loss > self.genes.surprise_ratio * active.typical.max(self.genes.error_floor);
        let mut work = data.len() * query;
        let mut chosen = before;
        let mut best_loss = active_loss;
        let mut evaluated = 1;
        if surprise {
            for (i, trace) in self.traces.iter().enumerate() {
                if i == before {
                    continue;
                }
                let cost = data.len() * query;
                if cost > max_work.saturating_sub(work) {
                    return Err(Error::Budget);
                }
                let mut e = 0.0;
                for &(x, y) in data {
                    e += loss(&trace.model.predict(x)?, y, self.genes.loss_cap);
                }
                e /= data.len() as f64;
                work += cost;
                evaluated += 1;
                if e < best_loss && e < active_loss * self.genes.improvement_ratio {
                    chosen = i;
                    best_loss = e;
                }
            }
        }
        let recalled = chosen != before;
        let allocated = surprise && !recalled;
        let evicted = allocated && self.traces.len() == self.genes.capacity;
        let destination = if allocated {
            if evicted {
                self.traces
                    .iter()
                    .enumerate()
                    .min_by_key(|(i, t)| (t.last_used, *i))
                    .unwrap()
                    .0
            } else {
                self.traces.len()
            }
        } else {
            chosen
        };
        let mut pending = if allocated {
            Trace {
                model: template.fresh()?,
                typical: self.genes.error_floor,
                last_used: 0,
            }
        } else {
            self.traces[chosen].clone()
        };
        // Conservative preflight includes possible reconditioning rows.
        if data.len() * pending.model.maximum_update_work() > max_work.saturating_sub(work) {
            return Err(Error::Budget);
        }
        let mut updated_loss = 0.0;
        for &(x, y) in data {
            let r = pending.model.observe(x, y, max_work - work, max_live)?;
            work += r.work_bound;
            updated_loss += r.mse_before.min(self.genes.loss_cap);
        }
        let e = updated_loss / data.len() as f64;
        pending.typical = if pending.model.observations() <= self.genes.maturity {
            e.max(self.genes.error_floor)
        } else {
            (0.9 * pending.typical + 0.1 * e).max(self.genes.error_floor)
        };
        pending.last_used = self.clock + 1;
        if destination == self.traces.len() {
            self.traces.push(pending);
        } else {
            self.traces[destination] = pending;
        }
        self.active = destination;
        self.clock += 1;
        Ok(RegimeReceipt {
            predictions,
            active_before: before,
            active_after: destination,
            surprise,
            recalled,
            preserved: false,
            fusion_attempted: false,
            fused: false,
            allocated,
            evicted,
            traces: self.traces.len(),
            evaluated,
            work_bound: work,
            payload_bound: live,
        })
    }
}

/// Non-destructive memory: the active readout never resets merely because
/// of surprise. Save competent snapshots, compare on later observations,
/// and require consecutive evidence before reactivating a snapshot.
#[derive(Clone, Debug, Serialize)]
pub struct ArchiveMemory {
    genes: RegimeGenes,
    model: OnlineGraph,
    archive: Vec<Trace>,
    typical: f64,
    clock: u64,
    pending: Option<(usize, usize)>,
    probe_every: usize,
    confirmations: usize,
    last_saved: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecallPolicy {
    Replace,
    Exchange,
    Fuse,
}

impl ArchiveMemory {
    /// Complete private individual checkpoint, not an inherited repertoire.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend([
            self.genes.capacity as u8,
            self.genes.window as u8,
            self.probe_every as u8,
            self.confirmations as u8,
            self.archive.len() as u8,
        ]);
        body.extend(self.genes.maturity.to_le_bytes());
        for v in [
            self.genes.surprise_ratio,
            self.genes.error_floor,
            self.genes.improvement_ratio,
            self.genes.loss_cap,
            self.typical,
        ] {
            body.extend(v.to_le_bytes());
        }
        body.extend(self.clock.to_le_bytes());
        body.extend(self.last_saved.to_le_bytes());
        let (index, n) = self.pending.map_or((255, 0), |(i, n)| (i as u8, n as u8));
        body.extend([index, n]);
        put_model(&mut body, &self.model);
        for t in &self.archive {
            body.extend(t.typical.to_le_bytes());
            body.extend(t.last_used.to_le_bytes());
            put_model(&mut body, &t.model);
        }
        pack(ARCHIVE_MAGIC, &body)
    }
    pub fn restore(bytes: &[u8]) -> Result<Self, Error> {
        let mut input = unpack_limited(bytes, ARCHIVE_MAGIC, 131_072)?;
        let [capacity, window, probe, confirmations, count] = take::<5>(&mut input)?;
        let maturity = u64::from_le_bytes(take(&mut input)?);
        let genes = RegimeGenes {
            capacity: capacity as usize,
            window: window as usize,
            maturity,
            surprise_ratio: read_real(&mut input)?,
            error_floor: read_real(&mut input)?,
            improvement_ratio: read_real(&mut input)?,
            loss_cap: read_real(&mut input)?,
        };
        let typical = read_real(&mut input)?;
        let clock = u64::from_le_bytes(take(&mut input)?);
        let last_saved = u64::from_le_bytes(take(&mut input)?);
        let [index, n] = take::<2>(&mut input)?;
        let model = get_model(&mut input)?;
        let template = model.fresh()?;
        let mut result = Self::birth(
            template.clone(),
            genes,
            probe as usize,
            confirmations as usize,
        )?;
        if count > capacity
            || clock > 1_000_000
            || last_saved > clock
            || (count == 0) != (last_saved == 0)
            || !(genes.error_floor..=genes.loss_cap).contains(&typical)
            || model.observations() > clock * genes.window as u64
            || model.observations() % (genes.window as u64) != 0
            || (clock == 0) != (model.observations() == 0)
        {
            return Err(Error::Invalid("archive state"));
        }
        result.pending = if index == 255 && n == 0 {
            None
        } else if index < count && n > 0 && n < confirmations {
            Some((index as usize, n as usize))
        } else {
            return Err(Error::Invalid("archive pending"));
        };
        for _ in 0..count {
            let typical = read_real(&mut input)?;
            let last_used = u64::from_le_bytes(take(&mut input)?);
            let model = get_model(&mut input)?;
            if !(genes.error_floor..=genes.loss_cap).contains(&typical)
                || last_used == 0
                || last_used > clock
                || model.observations() < genes.maturity
                || model.observations() > clock * genes.window as u64
                || model.observations() % (genes.window as u64) != 0
                || !model.compatible_substrate(&template)
            {
                return Err(Error::Invalid("archive trace"));
            }
            result.archive.push(Trace {
                model,
                typical,
                last_used,
            });
        }
        if !input.is_empty() {
            return Err(Error::Invalid("archive tail"));
        }
        result.model = model;
        result.typical = typical;
        result.clock = clock;
        result.last_saved = last_saved;
        Ok(result)
    }
    pub fn birth(
        template: OnlineGraph,
        genes: RegimeGenes,
        probe_every: usize,
        confirmations: usize,
    ) -> Result<Self, Error> {
        if !(2..=32).contains(&probe_every) || !(2..=8).contains(&confirmations) {
            return Err(Error::Invalid("archive timing"));
        }
        let memory = RegimeMemory::birth(template, genes)?;
        let model = memory.traces.into_iter().next().unwrap().model;
        Ok(Self {
            genes,
            model,
            archive: vec![],
            typical: genes.error_floor,
            clock: 0,
            pending: None,
            probe_every,
            confirmations,
            last_saved: 0,
        })
    }
    pub fn predict(&self, x: &[f32]) -> Result<Vec<f64>, Error> {
        self.model.predict(x)
    }
    pub fn active_structure(&self) -> Structure {
        self.model.structure()
    }
    pub fn active_observations(&self) -> u64 {
        self.model.observations()
    }
    pub fn archived_structures(&self) -> Vec<Structure> {
        self.archive.iter().map(|t| t.model.structure()).collect()
    }
    /// Reorganize only the active model. Archive snapshots remain immutable.
    /// Retained archive payload is included in the preflight bound.
    pub fn reorganize_active(
        &mut self,
        data: &[Sample<'_>],
        min_gain: f64,
        candidate_limit: usize,
        max_work: usize,
        max_live: usize,
    ) -> Result<ReorganizationReceipt, Error> {
        let overhead = self
            .archive
            .iter()
            .map(|t| t.model.payload_bytes())
            .sum::<usize>()
            + 8192
            + self.genes.capacity * 4096;
        let mut r = self.model.reorganize_connection(
            data,
            min_gain,
            candidate_limit,
            max_work,
            max_live.checked_sub(overhead).ok_or(Error::Budget)?,
        )?;
        r.payload_bound += overhead;
        if r.added.is_some() {
            self.pending = None;
        }
        Ok(r)
    }
    pub fn payload_bytes(&self) -> usize {
        self.model.payload_bytes()
            + self
                .archive
                .iter()
                .map(|t| t.model.payload_bytes())
                .sum::<usize>()
    }
    pub fn observe_window(
        &mut self,
        data: &[Sample<'_>],
        max_work: usize,
        max_live: usize,
    ) -> Result<RegimeReceipt, Error> {
        self.observe_window_with(data, RecallPolicy::Replace, max_work, max_live)
    }

    /// Exchange retains the departing active state in the recovered slot.
    /// Fuse additionally attempts a bounded convex union before exchange.
    /// This policy is chosen by the caller, not discovered by the engine.
    pub fn observe_window_with(
        &mut self,
        data: &[Sample<'_>],
        policy: RecallPolicy,
        max_work: usize,
        max_live: usize,
    ) -> Result<RegimeReceipt, Error> {
        if data.len() != self.genes.window || self.clock >= 1_000_000 {
            return Err(Error::Invalid("archive window"));
        }
        let d = self.model.dimensions();
        for &(x, y) in data {
            vector(x, d)?;
            vector(y, d)?;
        }
        let query = self.model.prediction_work() + 8 * d + 8;
        let largest = self
            .archive
            .iter()
            .map(|t| t.model.payload_bound() + 2 * t.model.payload_bytes())
            .chain(std::iter::once(
                self.model.payload_bound() + 2 * self.model.payload_bytes(),
            ))
            .max()
            .unwrap();
        let mut live = self.payload_bytes()
            + largest
            + 8192
            + self.genes.capacity * 4096
            + data.len() * d * 32;
        let base_work = data.len() * query;
        if live > max_live || base_work > max_work {
            return Err(Error::Budget);
        }
        let predictions = data
            .iter()
            .map(|(x, _)| self.model.predict(x))
            .collect::<Result<Vec<_>, _>>()?;
        let e = predictions
            .iter()
            .zip(data)
            .map(|(p, (_, y))| loss(p, y, self.genes.loss_cap))
            .sum::<f64>()
            / data.len() as f64;
        let mature = self.model.observations() >= self.genes.maturity;
        let surprise =
            mature && e > self.genes.surprise_ratio * self.typical.max(self.genes.error_floor);
        let periodic = mature && (self.clock + 1).is_multiple_of(self.probe_every as u64);
        let probe = mature && (surprise || periodic || self.pending.is_some());
        let mut work = base_work;
        let mut best = None;
        let mut best_loss = f64::INFINITY;
        let mut evaluated = 1;
        if probe {
            for (i, t) in self.archive.iter().enumerate() {
                let probe_work = data.len() * (t.model.prediction_work() + 8 * d + 8);
                if probe_work > max_work.saturating_sub(work) {
                    return Err(Error::Budget);
                }
                let mut v = 0.0;
                for &(x, y) in data {
                    v += loss(&t.model.predict(x)?, y, self.genes.loss_cap);
                }
                v /= data.len() as f64;
                work += probe_work;
                evaluated += 1;
                if v < best_loss {
                    best_loss = v;
                    best = Some(i);
                }
            }
        }
        let pending = if let Some(i) = best.filter(|_| {
            best_loss < e * self.genes.improvement_ratio
                && e - best_loss > self.genes.error_floor * 0.25
        }) {
            Some((
                i,
                self.pending
                    .filter(|(j, _)| *j == i)
                    .map_or(1, |(_, n)| n + 1),
            ))
        } else {
            None
        };
        let recall = pending
            .filter(|(_, n)| *n >= self.confirmations)
            .map(|(i, _)| i);
        // Snapshot only after competence on observations not used to fit it.
        // No reset and no synthetic cold readout in this path.
        let save = periodic
            && !surprise
            && pending.is_none()
            && self.clock + 1 - self.last_saved >= self.probe_every as u64
            && (self.archive.is_empty()
                || (e < best_loss * self.genes.improvement_ratio
                    && best_loss - e > self.genes.error_floor * 0.25));
        let mut model = if let Some(i) = recall {
            self.archive[i].model.clone()
        } else {
            self.model.clone()
        };
        let mut fusion_attempted = false;
        let mut fused = false;
        if let Some(i) = recall.filter(|_| policy == RecallPolicy::Fuse) {
            let old = &self.archive[i].model;
            let (cost, payload) = self.model.fusion_budget(old);
            let query_bound = data.len()
                * 2
                * (self.model.prediction_work() + old.prediction_work() + 8 * d + 64);
            // Additional temporary state is charged on top of the
            // complete archive/update bound. Fall back when unaffordable.
            if cost + query_bound <= max_work.saturating_sub(work)
                && payload <= max_live.saturating_sub(live)
            {
                fusion_attempted = true;
                let (candidate, r) =
                    self.model
                        .fuse(old, 0.75, max_work - work, max_live - live)?;
                work += r.work_bound;
                live += r.payload_bound;
                if let Some(candidate) = candidate {
                    let mut ok = true;
                    for half in [&data[..data.len() / 2], &data[data.len() / 2..]] {
                        let mut previous = 0.0;
                        let mut combined = 0.0;
                        for &(x, y) in half {
                            previous += loss(&old.predict(x)?, y, self.genes.loss_cap);
                            combined += loss(&candidate.predict(x)?, y, self.genes.loss_cap);
                        }
                        if combined
                            > previous * 1.05 + half.len() as f64 * self.genes.error_floor * 0.01
                        {
                            ok = false;
                        }
                    }
                    work += query_bound;
                    if ok {
                        model = candidate;
                        fused = true;
                    }
                }
            }
        }
        if data.len() * model.maximum_update_work() > max_work.saturating_sub(work) {
            return Err(Error::Budget);
        }
        for &(x, y) in data {
            let r = model.observe(x, y, max_work - work, max_live)?;
            work += r.work_bound;
        }
        let mut evicted = false;
        if save {
            let trace = Trace {
                model: self.model.clone(),
                typical: e.max(self.genes.error_floor),
                last_used: self.clock + 1,
            };
            if self.archive.len() < self.genes.capacity {
                self.archive.push(trace);
            } else {
                let i = self
                    .archive
                    .iter()
                    .enumerate()
                    .min_by_key(|(i, t)| (t.last_used, *i))
                    .unwrap()
                    .0;
                self.archive[i] = trace;
                evicted = true;
            }
            self.last_saved = self.clock + 1;
        }
        let recalled_typical = recall.map(|i| self.archive[i].typical);
        let preserved = recall.is_some() && policy != RecallPolicy::Replace;
        if let Some(i) = recall {
            if preserved {
                self.archive[i] = Trace {
                    model: self.model.clone(),
                    typical: self.typical,
                    last_used: self.clock + 1,
                };
            } else {
                self.archive[i].last_used = self.clock + 1;
            }
        }
        self.typical = if let Some(typical) = recalled_typical {
            typical
        } else if !mature {
            e.max(self.genes.error_floor)
        } else {
            (self.typical * 0.9 + e * 0.1).max(self.genes.error_floor)
        };
        self.model = model;
        self.pending = if recall.is_some() { None } else { pending };
        self.clock += 1;
        Ok(RegimeReceipt {
            predictions,
            active_before: 0,
            active_after: 0,
            surprise,
            recalled: recall.is_some(),
            preserved,
            fusion_attempted,
            fused,
            allocated: save,
            evicted,
            traces: 1 + self.archive.len(),
            evaluated,
            work_bound: work,
            payload_bound: live,
        })
    }
}

fn put_model(out: &mut Vec<u8>, model: &OnlineGraph) {
    let bytes = model.checkpoint();
    out.extend((bytes.len() as u32).to_le_bytes());
    out.extend(bytes);
}

fn get_model(input: &mut &[u8]) -> Result<OnlineGraph, Error> {
    let size = u32::from_le_bytes(take(input)?) as usize;
    let (model, tail) = input
        .split_at_checked(size)
        .ok_or(Error::Invalid("archive model length"))?;
    *input = tail;
    OnlineGraph::restore(model)
}

#[cfg(test)]
mod tests {
    use super::super::{Graph, GrowthGenes, OnlineGenes};
    use super::*;
    #[test]
    fn reciprocal_recall_preserves_departing_readout_and_checkpoint() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 0,
            proposals: 32,
        };
        let structure = Graph::birth(genes).unwrap().structure();
        let template = OnlineGraph::birth(
            genes,
            &structure,
            OnlineGenes {
                ridge: 0.01,
                retention: 1.0,
                innovation_limit: None,
            },
        )
        .unwrap();
        let cfg = RegimeGenes {
            capacity: 2,
            window: 8,
            maturity: 32,
            surprise_ratio: 4.0,
            error_floor: 0.001,
            improvement_ratio: 0.5,
            loss_cap: 4.0,
        };
        let mut memory = ArchiveMemory::birth(template.clone(), cfg, 8, 2).unwrap();
        let mut old = template.clone();
        let x = [1.0, 0.0];
        let y = [-1.0, 0.0];
        for _ in 0..64 {
            memory.model.observe(&x, &x, 100_000, 100_000).unwrap();
            old.observe(&x, &y, 100_000, 100_000).unwrap();
        }
        memory.clock = 16;
        memory.last_saved = 8;
        memory.archive.push(Trace {
            model: old,
            typical: 0.001,
            last_used: 8,
        });
        memory.pending = Some((0, 1));
        let outgoing = memory.model.checkpoint();
        let window = [(x.as_slice(), y.as_slice()); 8];
        let before = memory.checkpoint();
        assert!(
            memory
                .observe_window_with(&window, RecallPolicy::Exchange, 1, 100_000)
                .is_err()
        );
        assert_eq!(before, memory.checkpoint());
        let r = memory
            .observe_window_with(&window, RecallPolicy::Fuse, 1_000_000, 262_144)
            .unwrap();
        assert!(r.recalled && r.preserved && r.fusion_attempted && !r.fused);
        assert!(r.predictions.iter().all(|v| v[0] > 0.99));
        assert_eq!(memory.archive[0].model.checkpoint(), outgoing);
        assert!(memory.predict(&x).unwrap()[0] < -0.99);
        let saved = memory.checkpoint();
        assert_eq!(ArchiveMemory::restore(&saved).unwrap().checkpoint(), saved);
    }
    #[test]
    fn dormant_readout_reactivated_without_overwriting_or_leaking() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 0,
            proposals: 32,
        };
        let structure = Graph::birth(genes).unwrap().structure();
        let template = OnlineGraph::birth(
            genes,
            &structure,
            OnlineGenes {
                ridge: 0.01,
                retention: 1.0,
                innovation_limit: None,
            },
        )
        .unwrap();
        let mut m = RegimeMemory::birth(
            template,
            RegimeGenes {
                capacity: 3,
                window: 8,
                maturity: 32,
                surprise_ratio: 4.0,
                error_floor: 0.001,
                improvement_ratio: 0.5,
                loss_cap: 1.0,
            },
        )
        .unwrap();
        let a = [[1.0, 0.0]; 8];
        let b = [[-1.0, 0.0]; 8];
        let aa: Vec<_> = a
            .iter()
            .zip(&a)
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let ab: Vec<_> = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        for _ in 0..12 {
            m.observe_window(&aa, 1_000_000, 1_000_000).unwrap();
        }
        let saved = m.traces[0].model.checkpoint();
        let before = serde_json::to_vec(&m).unwrap();
        assert!(m.observe_window(&ab, 1, 1_000_000).is_err());
        assert_eq!(before, serde_json::to_vec(&m).unwrap());
        let r = m.observe_window(&ab, 1_000_000, 1_000_000).unwrap();
        assert!(r.allocated && !r.recalled);
        assert!(r.predictions.iter().all(|v| v[0] > 0.9));
        for _ in 0..12 {
            m.observe_window(&ab, 1_000_000, 1_000_000).unwrap();
        }
        assert_eq!(saved, m.traces[0].model.checkpoint());
        let r = m.observe_window(&aa, 1_000_000, 1_000_000).unwrap();
        assert!(r.recalled && !r.allocated);
        assert_eq!(m.trace_count(), 2);
        assert!(m.predict(&[1.0, 0.0]).unwrap()[0] > 0.9);
    }
}
