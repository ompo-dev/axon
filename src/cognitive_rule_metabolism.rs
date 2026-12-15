//! Local continual learning of bounded Boolean mechanisms. A stable rule
//! is executed directly; new evidence opens expensive search only after a
//! sustained prediction error. The hypothesis class and context IDs are
//! supplied, not discovered. No gradient, replay corpus, or teacher model.
use crate::cognitive_hierarchy::Failure;
use std::{
    collections::{BTreeMap, VecDeque},
    num::NonZeroU32,
};

const MAX_CONTEXTS: usize = 64;
const WINDOW: usize = 64;
const ARCHIVE: usize = 4;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Policy {
    Cumulative,
    Window,
    Local,
    Recall,
    Frontier,
    Guarded,
}
impl Policy {
    fn bitset(self) -> bool {
        matches!(self, Self::Frontier | Self::Guarded)
    }
}
#[derive(Clone, Copy)]
struct Law {
    a: u8,
    b: u8,
    table: u8,
}
impl Law {
    fn apply(self, x: u8) -> bool {
        self.table & (1 << (((x >> self.a) & 1) * 2 + ((x >> self.b) & 1))) != 0
    }
}
fn laws() -> Vec<Law> {
    let mut out = vec![
        Law {
            a: 0,
            b: 0,
            table: 0,
        },
        Law {
            a: 0,
            b: 0,
            table: 15,
        },
    ];
    for a in 0..8 {
        for table in [8, 1] {
            out.push(Law { a, b: a, table });
        }
    }
    for a in 0..8 {
        for b in a + 1..8 {
            for table in 0u8..16 {
                if (table & 3) != ((table >> 2) & 3) && (table & 5) != ((table >> 1) & 5) {
                    out.push(Law { a, b, table });
                }
            }
        }
    }
    out
}
#[derive(Clone, Copy, Default, Debug)]
pub struct Stats {
    pub observations: u64,
    pub candidate_checks: u64,
    pub discoveries: u64,
    pub reuses: u64,
    pub drift: u64,
    pub word_updates: u64,
    pub probe_word_checks: u64,
}
type Mask = [u64; 5];
const ALL: Mask = [u64::MAX, u64::MAX, u64::MAX, u64::MAX, (1u64 << 42) - 1];
struct BitSpace {
    layers: [Mask; 9],
    frontier: Mask,
}
impl BitSpace {
    fn new() -> Self {
        let mut layers = [[0; 5]; 9];
        layers[0] = ALL;
        Self {
            layers,
            frontier: ALL,
        }
    }
    fn observe(&mut self, truth: &Mask, y: bool) {
        for (j, &v) in truth.iter().enumerate() {
            let good = if y { v } else { !v };
            for e in (1..9).rev() {
                self.layers[e][j] = (self.layers[e][j] & good) | (self.layers[e - 1][j] & !good);
            }
            self.layers[0][j] &= good;
        }
    }
    fn best(&mut self) -> Option<(usize, u32, u32)> {
        let mut best = None;
        let mut second = u32::MAX;
        for (e, layer) in self.layers.iter().enumerate() {
            let count = layer.iter().map(|x| x.count_ones()).sum::<u32>();
            if count == 0 {
                continue;
            }
            if best.is_none() {
                let (j, v) = layer.iter().enumerate().find(|(_, v)| **v != 0).unwrap();
                best = Some((j * 64 + v.trailing_zeros() as usize, e as u32));
                self.frontier = *layer;
                if let Some(next) = self.layers.get(e + 1) {
                    for (j, &v) in next.iter().enumerate() {
                        self.frontier[j] |= v;
                    }
                }
                if count > 1 {
                    second = e as u32;
                    break;
                }
            } else {
                second = e as u32;
                break;
            }
        }
        best.map(|(i, e)| (i, e, second))
    }
    fn votes(&self, truth: &Mask) -> (u32, u32) {
        self.frontier
            .iter()
            .zip(truth)
            .fold((0, 0), |(a, b), (&p, &v)| {
                (a + (p & v).count_ones(), b + (p & !v).count_ones())
            })
    }
}
struct Cell {
    active: Option<usize>,
    archive: Vec<usize>,
    errors: Vec<u32>,
    pending: VecDeque<(u8, bool)>,
    n: u32,
    failures: u16,
    stable: bool,
    recalling: bool,
    bits: Option<Box<BitSpace>>,
    validation: Option<(usize, u8, u8)>,
}
impl Cell {
    fn new(n: usize) -> Self {
        Self {
            active: None,
            archive: Vec::new(),
            errors: vec![0; n],
            pending: VecDeque::new(),
            n: 0,
            failures: 0,
            stable: false,
            recalling: false,
            bits: None,
            validation: None,
        }
    }
    fn reset_search(&mut self, recalling: bool) {
        self.errors.fill(0);
        self.pending.clear();
        self.n = 0;
        self.stable = false;
        self.recalling = recalling;
        self.failures = 0;
        self.validation = None;
        if let Some(b) = &mut self.bits {
            **b = BitSpace::new();
        }
    }
    fn admit(&mut self, i: usize) {
        self.active = Some(i);
        self.stable = true;
        self.recalling = false;
        self.failures = 0;
        self.validation = None;
        self.archive.retain(|&x| x != i);
        self.archive.push(i);
        if self.archive.len() > ARCHIVE {
            self.archive.remove(0);
        }
        self.pending.clear();
        self.errors.fill(0);
        self.n = 0;
    }
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Experiment {
    pub context: u16,
    pub input: u8,
    pub cost: NonZeroU32,
}

pub struct Metabolism {
    policy: Policy,
    laws: Vec<Law>,
    cells: BTreeMap<u16, Cell>,
    stats: Stats,
    truth: Vec<Mask>,
}
impl Metabolism {
    pub fn new(policy: Policy) -> Self {
        let laws = laws();
        let truth = if policy.bitset() {
            (0..=255)
                .map(|x| {
                    let mut m = [0; 5];
                    for (i, l) in laws.iter().enumerate() {
                        if l.apply(x) {
                            m[i / 64] |= 1 << (i % 64);
                        }
                    }
                    m
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            policy,
            laws,
            cells: BTreeMap::new(),
            stats: Stats::default(),
            truth,
        }
    }
    pub fn predict(&self, context: u16, x: u8) -> Option<bool> {
        let c = self.cells.get(&context)?;
        if self.policy == Policy::Frontier && !c.stable {
            if c.n < 4 {
                return None;
            }
            let (a, b) = c.bits.as_ref()?.votes(&self.truth[x as usize]);
            return if a > 0 && b == 0 {
                Some(true)
            } else if b > 0 && a == 0 {
                Some(false)
            } else {
                None
            };
        }
        if matches!(
            self.policy,
            Policy::Local | Policy::Recall | Policy::Guarded
        ) && !c.stable
        {
            return None;
        }
        c.active.map(|i| self.laws[i].apply(x))
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    pub fn hypotheses(&self) -> usize {
        self.laws.len()
    }
    /// Choose an available experiment which most evenly divides the current
    /// plausible hypotheses. Selection uses no outcome from the environment.
    pub fn suggest(&mut self, context: u16, offers: &[u8]) -> Option<u8> {
        if !self.policy.bitset() || offers.is_empty() || offers.len() > 256 {
            return None;
        }
        let c = self.cells.get(&context)?;
        if c.stable || c.validation.is_some() {
            return None;
        }
        let b = c.bits.as_ref()?;
        self.stats.probe_word_checks += 5 * offers.len() as u64;
        offers.iter().copied().max_by_key(|&x| {
            let (a, b) = b.votes(&self.truth[x as usize]);
            a.min(b)
        })
    }
    /// Select a discriminating intervention across open contexts. The caller
    /// supplies authorized offers and their costs, and provides any outcome later.
    pub fn choose_experiment(
        &mut self,
        offers: &[Experiment],
    ) -> Result<Option<Experiment>, Failure> {
        if offers.len() > 256 {
            return Err(Failure::Budget);
        }
        if !self.policy.bitset() {
            return Ok(None);
        }
        // For equally weighted hypotheses the chance of separating two is
        // proportional to a*b/(a+b)^2. Compare that ratio per cost exactly.
        let cold = BitSpace::new();
        let mut best: Option<(Experiment, u64, u64)> = None;
        for &offer in offers {
            let space = match self.cells.get(&offer.context) {
                Some(c) if c.stable || c.validation.is_some() => continue,
                Some(c) => c.bits.as_deref().ok_or(Failure::Invalid)?,
                None if self.cells.len() >= MAX_CONTEXTS => continue,
                None => &cold,
            };
            let (a, b) = space.votes(&self.truth[usize::from(offer.input)]);
            self.stats.probe_word_checks = self.stats.probe_word_checks.saturating_add(5);
            if a == 0 || b == 0 {
                continue;
            }
            let numerator = u64::from(a * b);
            let denominator = u64::from((a + b).pow(2)) * u64::from(offer.cost.get());
            if best.is_none_or(|(_, n, d)| numerator * d > n * denominator) {
                best = Some((offer, numerator, denominator));
            }
        }
        Ok(best.map(|(offer, _, _)| offer))
    }

    pub fn consolidated(&self, context: u16) -> bool {
        self.cells.get(&context).is_some_and(|c| c.stable)
    }
    fn update(laws: &[Law], errors: &mut [u32], x: u8, y: bool, subtract: bool, stats: &mut Stats) {
        stats.candidate_checks += laws.len() as u64;
        for (i, l) in laws.iter().enumerate() {
            if l.apply(x) != y {
                if subtract {
                    errors[i] -= 1;
                } else {
                    errors[i] += 1;
                }
            }
        }
    }
    fn best(errors: &[u32]) -> (usize, u32, u32) {
        let mut best = (usize::MAX, u32::MAX);
        let mut second = u32::MAX;
        for (i, &e) in errors.iter().enumerate() {
            if e < best.1 {
                second = best.1;
                best = (i, e);
            } else {
                second = second.min(e);
            }
        }
        (best.0, best.1, second)
    }
    pub fn observe(&mut self, context: u16, x: u8, y: bool) -> Result<(), Failure> {
        if !self.cells.contains_key(&context) && self.cells.len() >= MAX_CONTEXTS {
            return Err(Failure::Budget);
        }
        let c = self.cells.entry(context).or_insert_with(|| {
            let mut c = Cell::new(if self.policy.bitset() {
                0
            } else {
                self.laws.len()
            });
            if self.policy.bitset() {
                c.bits = Some(Box::new(BitSpace::new()));
            }
            c
        });
        self.stats.observations += 1;
        if matches!(self.policy, Policy::Cumulative | Policy::Window) {
            // Exact cumulative and fixed-window controls, same hypotheses.
            if self.policy == Policy::Cumulative && c.n == 1_000_000 {
                return Err(Failure::Budget);
            }
            if self.policy == Policy::Window && c.pending.len() == WINDOW {
                let (a, b) = c.pending.pop_front().unwrap();
                Self::update(&self.laws, &mut c.errors, a, b, true, &mut self.stats);
            }
            if self.policy == Policy::Window {
                c.pending.push_back((x, y));
            }
            Self::update(&self.laws, &mut c.errors, x, y, false, &mut self.stats);
            c.active = Some(Self::best(&c.errors).0);
            c.n = c.n.saturating_add(1);
            return Ok(());
        }
        if c.stable {
            self.stats.candidate_checks += 1;
            let mismatch = self.laws[c.active.unwrap()].apply(x) != y;
            c.failures = (c.failures << 1) | u16::from(mismatch);
            if c.failures.count_ones() < 5 {
                return Ok(());
            }
            self.stats.drift += 1;
            c.reset_search(self.policy == Policy::Recall && !c.archive.is_empty());
            return Ok(());
        }
        if self.policy.bitset() {
            let b = c.bits.as_mut().unwrap();
            b.observe(&self.truth[x as usize], y);
            self.stats.word_updates += 45;
            c.n += 1;
            if let Some((i, error, second)) = b.best() {
                let known = c.archive.contains(&i);
                if self.policy == Policy::Guarded {
                    if let Some((candidate, seen, misses)) = c.validation {
                        let seen = seen + 1;
                        self.stats.candidate_checks += 1;
                        let misses = misses + u8::from(self.laws[candidate].apply(x) != y);
                        if misses > 2 {
                            c.validation = None;
                        } else if seen == 16 {
                            if candidate == i && second >= error + 2 {
                                c.admit(i);
                                if known {
                                    self.stats.reuses += 1;
                                } else {
                                    self.stats.discoveries += 1;
                                }
                                return Ok(());
                            }
                            c.validation = None;
                        } else {
                            c.validation = Some((candidate, seen, misses));
                        }
                    }
                    if c.validation.is_none() {
                        if c.n >= WINDOW as u32 {
                            c.reset_search(false);
                        } else if c.n >= if known { 8 } else { 12 }
                            && error * 8 <= c.n
                            && second >= error + 2
                        {
                            // A frozen candidate is checked against the NEXT
                            // sixteen observations, not its selection data.
                            c.validation = Some((i, 0, 0));
                        }
                    }
                } else if c.n >= if known { 8 } else { 12 }
                    && error * 4 <= c.n
                    && second >= error + 2
                {
                    c.admit(i);
                    if known {
                        self.stats.reuses += 1;
                    } else {
                        self.stats.discoveries += 1;
                    }
                } else if c.n >= WINDOW as u32 {
                    c.reset_search(false);
                }
            } else {
                c.reset_search(false);
            }
            return Ok(());
        }
        if c.recalling {
            c.pending.push_back((x, y));
            if c.pending.len() < 12 {
                return Ok(());
            }
            let mut ranked: Vec<_> = c
                .archive
                .iter()
                .map(|&i| {
                    self.stats.candidate_checks += c.pending.len() as u64;
                    (
                        c.pending
                            .iter()
                            .filter(|&&(x, y)| self.laws[i].apply(x) != y)
                            .count(),
                        i,
                    )
                })
                .collect();
            ranked.sort_unstable();
            let (error, i) = ranked[0];
            if error <= 1 && ranked.get(1).is_none_or(|&(e, _)| e >= error + 3) {
                c.admit(i);
                self.stats.reuses += 1;
                return Ok(());
            }
            while let Some((a, b)) = c.pending.pop_front() {
                Self::update(&self.laws, &mut c.errors, a, b, false, &mut self.stats);
                c.n += 1;
            }
            c.recalling = false;
        } else {
            Self::update(&self.laws, &mut c.errors, x, y, false, &mut self.stats);
            c.n += 1;
        }
        let (i, error, second) = Self::best(&c.errors);
        if c.n >= 16 && error * 4 <= c.n && second >= error + 2 {
            c.admit(i);
            self.stats.discoveries += 1;
        } else if c.n >= WINDOW as u32 {
            c.reset_search(false);
        }
        Ok(())
    }
    /// Compact consolidated rules only. The transient evidence is discarded.
    /// The caller must re-observe the world after restoration; this is not a
    /// complete checkpoint of an in-progress learner.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut b = b"AXRM0001".to_vec();
        let entries: Vec<_> = self
            .cells
            .iter()
            .filter(|(_, c)| c.stable && c.active.is_some())
            .collect();
        b.push(entries.len() as u8);
        for (&id, c) in entries {
            b.extend(id.to_le_bytes());
            b.extend((c.active.unwrap() as u16).to_le_bytes());
            b.push(c.archive.len() as u8);
            for &i in &c.archive {
                b.extend((i as u16).to_le_bytes());
            }
        }
        b
    }
    pub fn restore(mut b: &[u8], policy: Policy) -> Result<Self, Failure> {
        if b.len() > 1024
            || !b.starts_with(b"AXRM0001")
            || !matches!(
                policy,
                Policy::Local | Policy::Recall | Policy::Frontier | Policy::Guarded
            )
        {
            return Err(Failure::Invalid);
        }
        b = &b[8..];
        let mut m = Self::new(policy);
        fn byte(b: &mut &[u8]) -> Result<u8, Failure> {
            let (&v, r) = b.split_first().ok_or(Failure::Invalid)?;
            *b = r;
            Ok(v)
        }
        fn word(b: &mut &[u8]) -> Result<u16, Failure> {
            Ok(u16::from_le_bytes([byte(b)?, byte(b)?]))
        }
        let count = byte(&mut b)? as usize;
        if count > MAX_CONTEXTS {
            return Err(Failure::Invalid);
        }
        for _ in 0..count {
            let id = word(&mut b)?;
            let active = word(&mut b)? as usize;
            let n = byte(&mut b)? as usize;
            if active >= m.laws.len() || n == 0 || n > ARCHIVE || m.cells.contains_key(&id) {
                return Err(Failure::Invalid);
            }
            let mut c = Cell::new(if policy.bitset() { 0 } else { m.laws.len() });
            if policy.bitset() {
                c.bits = Some(Box::new(BitSpace::new()));
            }
            for _ in 0..n {
                let i = word(&mut b)? as usize;
                if i >= m.laws.len() || c.archive.contains(&i) {
                    return Err(Failure::Invalid);
                }
                c.archive.push(i);
            }
            if !c.archive.contains(&active) {
                return Err(Failure::Invalid);
            }
            c.active = Some(active);
            c.stable = true;
            m.cells.insert(id, c);
        }
        if !b.is_empty() {
            return Err(Failure::Invalid);
        }
        Ok(m)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn local_learning_and_checkpoint() {
        let mut m = Metabolism::new(Policy::Recall);
        for x in 0..=255 {
            m.observe(1, x, (x & 1 != 0) ^ (x & 4 != 0)).unwrap();
        }
        for x in 0..=255 {
            assert_eq!(m.predict(1, x), Some((x & 1 != 0) ^ (x & 4 != 0)));
        }
        let b = m.checkpoint();
        let q = Metabolism::restore(&b, Policy::Recall).unwrap();
        assert_eq!(q.predict(1, 4), Some(true));
        assert_eq!(q.predict(2, 4), None);
        assert!(Metabolism::restore(&b[..b.len() - 1], Policy::Recall).is_err());
    }
    #[test]
    fn hypotheses_are_unique() {
        let l = laws();
        let mut signatures = std::collections::BTreeSet::new();
        for v in l {
            assert!(signatures.insert((0..=255).map(|x| v.apply(x)).collect::<Vec<_>>()));
        }
        assert_eq!(signatures.len(), 298);
    }
    #[test]
    fn bit_layers_match_scalar_errors() {
        let mut m = Metabolism::new(Policy::Frontier);
        let mut b = BitSpace::new();
        let mut scalar = [0u32; 298];
        let mut s = Stats::default();
        for x in [7, 21, 84, 36, 45, 211, 8, 63, 192, 48, 17, 24] {
            let y = x % 3 == 0;
            b.observe(&m.truth[x as usize], y);
            Metabolism::update(&m.laws, &mut scalar, x, y, false, &mut s);
            for (i, &e) in scalar.iter().enumerate() {
                for (j, l) in b.layers.iter().enumerate() {
                    assert_eq!(l[i / 64] & (1 << (i % 64)) != 0, e == j as u32);
                }
            }
        }
        for x in 0..=255 {
            m.observe(1, x, (x & 1 != 0) ^ (x & 4 != 0)).unwrap();
        }
        assert!(m.consolidated(1));
        for x in 0..=255 {
            assert_eq!(m.predict(1, x), Some((x & 1 != 0) ^ (x & 4 != 0)));
        }
    }
}
