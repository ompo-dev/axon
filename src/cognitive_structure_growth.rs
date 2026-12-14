//! Grow a compact rule from observations rather than enumerate every
//! possible truth table. The search space is subsets of eight attributes;
//! prospective evidence gates consolidation. No global retraining.
use crate::cognitive_hierarchy::Failure;
use std::collections::BTreeMap;

const MAX_CONTEXTS: usize = 64;
const MAX_EVIDENCE: u32 = 1024;
const VALIDATE: u32 = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    mask: u8,
    table: u16,
}
const fn project_bits(x: u8, mut mask: u8) -> usize {
    let mut index = 0;
    let mut bit = 1;
    while mask != 0 {
        let k = mask.trailing_zeros();
        index |= ((x & (1 << k) != 0) as usize) * bit;
        bit <<= 1;
        mask &= mask - 1;
    }
    index
}
const fn make_projections() -> [[u8; 256]; 256] {
    let mut table = [[0; 256]; 256];
    let mut m = 0;
    while m < 256 {
        let mut x = 0;
        while x < 256 {
            table[m][x] = project_bits(x as u8, m as u8) as u8;
            x += 1;
        }
        m += 1;
    }
    table
}
static PROJECTIONS: [[u8; 256]; 256] = make_projections();
fn project(x: u8, mask: u8) -> usize {
    PROJECTIONS[mask as usize][x as usize] as usize
}
impl Rule {
    pub fn arity(self) -> u32 {
        self.mask.count_ones()
    }
    pub fn apply(self, x: u8) -> bool {
        self.table & (1 << project(x, self.mask)) != 0
    }
}
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stats {
    pub observations: u64,
    pub fits: u64,
    pub masks: u64,
    pub projections: u64,
    pub discoveries: u64,
    pub reuses: u64,
    pub revisions: u64,
    pub rejected: u64,
}
impl Stats {
    fn merge(&mut self, other: Self) {
        self.observations += other.observations;
        self.fits += other.fits;
        self.masks += other.masks;
        self.projections += other.projections;
        self.discoveries += other.discoveries;
        self.reuses += other.reuses;
        self.revisions += other.revisions;
        self.rejected += other.rejected;
    }
}
type Histogram = [[u16; 2]; 256];
struct Trial {
    rule: Rule,
    n: u32,
    errors: u32,
    ones: [u32; 8],
}
struct Cell {
    hist: Box<Histogram>,
    n: u32,
    active: Option<Rule>,
    archive: Vec<Rule>,
    trial: Option<Trial>,
    failures: u16,
}
impl Default for Cell {
    fn default() -> Self {
        Self {
            hist: Box::new([[0; 2]; 256]),
            n: 0,
            active: None,
            archive: Vec::new(),
            trial: None,
            failures: 0,
        }
    }
}
impl Cell {
    fn reset(&mut self) {
        self.hist.fill([0; 2]);
        self.n = 0;
        self.trial = None;
        self.failures = 0;
    }
    fn admit(&mut self, rule: Rule, s: &mut Stats) {
        if self.archive.contains(&rule) {
            s.reuses += 1;
        } else {
            s.discoveries += 1;
        }
        self.archive.retain(|&r| r != rule);
        self.archive.push(rule);
        if self.archive.len() > 4 {
            self.archive.remove(0);
        }
        self.active = Some(rule);
        self.reset();
    }
}
pub struct Growth {
    arity: u8,
    cells: BTreeMap<u16, Cell>,
    stats: Stats,
}
impl Growth {
    pub fn new(arity: u8) -> Result<Self, Failure> {
        if arity > 4 {
            return Err(Failure::Invalid);
        }
        Ok(Self {
            arity,
            cells: BTreeMap::new(),
            stats: Stats::default(),
        })
    }
    pub fn rule(&self, id: u16) -> Option<Rule> {
        self.cells.get(&id)?.active
    }
    pub fn predict(&self, id: u16, x: u8) -> Option<bool> {
        self.rule(id).map(|r| r.apply(x))
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    /// Select an authorized intervention while acquiring a rule. Prefer
    /// under-observed inputs and informative one-bit contrasts. No feedback
    /// is consumed here; validation and drift monitoring use the caller's
    /// independent stream instead of this acquisition policy.
    pub fn suggest(&self, id: u16, offers: &[u8]) -> Result<Option<u8>, Failure> {
        if offers.len() > 256 {
            return Err(Failure::Budget);
        }
        let Some(c) = self.cells.get(&id) else {
            return Ok(offers.first().copied());
        };
        if c.active.is_some() || c.trial.is_some() {
            return Ok(None);
        }
        let count = |x: u8| {
            let v = c.hist[x as usize];
            u32::from(v[0]) + u32::from(v[1])
        };
        Ok(offers.iter().copied().min_by_key(|&x| {
            let neighbours = (0..8).filter(|&i| count(x ^ (1 << i)) > 0).count();
            (count(x), std::cmp::Reverse(neighbours), x)
        }))
    }
    /// Alternative experimental policy: balance observed pairs of input
    /// coordinates instead of clustering around already seen neighbours.
    pub fn suggest_balanced(&self, id: u16, offers: &[u8]) -> Result<Option<u8>, Failure> {
        if offers.len() > 256 {
            return Err(Failure::Budget);
        }
        let Some(c) = self.cells.get(&id) else {
            return Ok(offers.first().copied());
        };
        if c.active.is_some() || c.trial.is_some() {
            return Ok(None);
        }
        let scores = pair_scores(&c.hist);
        Ok(offers.iter().copied().min_by_key(|&x| {
            let n = c.hist[x as usize];
            (scores[x as usize], u32::from(n[0]) + u32::from(n[1]))
        }))
    }
    fn fit(c: &Cell, max: u8, s: &mut Stats) -> Option<Rule> {
        s.fits += 1;
        let rows: Vec<_> = c
            .hist
            .iter()
            .enumerate()
            .filter(|(_, v)| v[0] + v[1] > 0)
            .collect();
        // A rule fitted while some input coordinates never vary cannot
        // establish that those coordinates are irrelevant.
        for bit in 0..8 {
            let ones: u32 = rows
                .iter()
                .filter(|(x, _)| x & (1 << bit) != 0)
                .map(|(_, v)| u32::from(v[0]) + u32::from(v[1]))
                .sum();
            if ones < 4 || c.n - ones < 4 {
                return None;
            }
        }
        // Try familiar rules before creating a more expensive structure.
        for &r in c.archive.iter().rev() {
            let error: u32 = rows
                .iter()
                .map(|&(x, v)| u32::from(v[usize::from(!r.apply(x as u8))]))
                .sum();
            s.projections += rows.len() as u64;
            if error * 16 <= c.n {
                return Some(r);
            }
        }
        let mut best: Option<(u32, Rule)> = None;
        for arity in 0..=max {
            if best.is_some_and(|(score, _)| score <= 1 << arity) {
                break;
            }
            for mask in 0..=255u8 {
                if mask.count_ones() != u32::from(arity) {
                    continue;
                }
                s.masks += 1;
                s.projections += rows.len() as u64;
                let mut groups = [[0u32; 2]; 16];
                for &(x, v) in &rows {
                    let p = &mut groups[project(x as u8, mask)];
                    p[0] += u32::from(v[0]);
                    p[1] += u32::from(v[1]);
                }
                let g = &groups[..1 << arity];
                if g.iter().any(|v| v[0] + v[1] < 3 || v[0].abs_diff(v[1]) < 2) {
                    continue;
                }
                let error = g.iter().map(|v| v[0].min(v[1])).sum::<u32>();
                if error * 8 > c.n {
                    continue;
                }
                let table = g
                    .iter()
                    .enumerate()
                    .fold(0u16, |t, (i, v)| t | (u16::from(v[1] > v[0]) << i));
                let score = 8 * error + (1 << arity);
                if best.is_none_or(|(e, _)| score < e) {
                    best = Some((score, Rule { mask, table }));
                }
            }
        }
        best.map(|(_, r)| r)
    }
    pub fn observe(&mut self, id: u16, x: u8, y: bool) -> Result<(), Failure> {
        if !self.cells.contains_key(&id) && self.cells.len() >= MAX_CONTEXTS {
            return Err(Failure::Budget);
        }
        let c = self.cells.entry(id).or_default();
        Self::observe_cell(c, self.arity, &mut self.stats, x, y);
        Ok(())
    }
    /// Independent contexts may evaluate and consolidate their hypotheses
    /// concurrently. Order within each context is preserved; no cross-context
    /// feedback is permitted in this batch. Budgets are checked before mutation.
    pub fn observe_batch(
        &mut self,
        observations: &[(u16, u8, bool)],
        workers: usize,
    ) -> Result<(), Failure> {
        if workers == 0 || workers > 8 || observations.len() > 65_536 {
            return Err(Failure::Budget);
        }
        let mut streams: BTreeMap<u16, Vec<(u8, bool)>> = BTreeMap::new();
        for &(id, x, y) in observations {
            streams.entry(id).or_default().push((x, y));
        }
        if self.cells.len()
            + streams
                .keys()
                .filter(|&&id| !self.cells.contains_key(&id))
                .count()
            > MAX_CONTEXTS
        {
            return Err(Failure::Budget);
        }
        if streams.is_empty() {
            return Ok(());
        }
        if workers == 1 || streams.len() == 1 {
            for &(id, x, y) in observations {
                self.observe(id, x, y)?;
            }
            return Ok(());
        }
        for &id in streams.keys() {
            self.cells.entry(id).or_default();
        }
        let mut tasks: Vec<_> = self
            .cells
            .iter_mut()
            .filter_map(|(id, cell)| streams.remove(id).map(|stream| (cell, stream)))
            .collect();
        let chunk = tasks.len().div_ceil(workers);
        let arity = self.arity;
        std::thread::scope(|scope| {
            let handles: Vec<_> = tasks
                .chunks_mut(chunk)
                .map(|part| {
                    scope.spawn(move || {
                        let mut stats = Stats::default();
                        for (cell, stream) in part {
                            for &(x, y) in stream.iter() {
                                Self::observe_cell(cell, arity, &mut stats, x, y);
                            }
                        }
                        stats
                    })
                })
                .collect();
            for handle in handles {
                self.stats
                    .merge(handle.join().expect("independent growth worker"));
            }
        });
        Ok(())
    }
    fn observe_cell(c: &mut Cell, arity: u8, stats: &mut Stats, x: u8, y: bool) {
        stats.observations += 1;
        if let Some(r) = c.active {
            c.failures = (c.failures << 1) | u16::from(r.apply(x) != y);
            if c.failures.count_ones() >= 5 {
                c.active = None;
                c.reset();
                stats.revisions += 1;
            }
            return;
        }
        // Validation observations are not used to select the frozen rule.
        if let Some(t) = &mut c.trial {
            t.n += 1;
            t.errors += u32::from(t.rule.apply(x) != y);
            for (bit, n) in t.ones.iter_mut().enumerate() {
                *n += u32::from(x & (1 << bit) != 0);
            }
            let required = if t.rule.arity() <= 2 { 32 } else { VALIDATE };
            let covered = t.ones.iter().all(|&n| n >= 4 && t.n - n >= 4);
            if t.errors > (required.max(t.n) / 10).max(3) || t.n >= 256 && !covered {
                c.trial = None;
                stats.rejected += 1;
            } else if t.n >= required && covered {
                let rule = t.rule;
                c.admit(rule, stats);
                return;
            } else {
                return;
            }
        }
        if c.n >= MAX_EVIDENCE {
            c.reset();
        }
        c.hist[x as usize][usize::from(y)] += 1;
        c.n += 1;
        if c.n >= 32 && c.n.is_multiple_of(if c.n <= 256 { 32 } else { 128 }) {
            c.trial = Self::fit(c, arity, stats).map(|rule| Trial {
                rule,
                n: 0,
                errors: 0,
                ones: [0; 8],
            });
        }
    }
    /// Store validated rules and historical alternatives, including dormant contexts.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut b = b"AXGR0002".to_vec();
        b.push(self.arity);
        b.push(
            self.cells
                .values()
                .filter(|c| !c.archive.is_empty())
                .count() as u8,
        );
        for (&id, c) in &self.cells {
            if let Some(r) = c.active.or_else(|| c.archive.last().copied()) {
                b.extend(id.to_le_bytes());
                b.push(r.mask);
                b.extend(r.table.to_le_bytes());
                b.push(c.archive.len() as u8 | if c.active.is_none() { 0x80 } else { 0 });
                for h in &c.archive {
                    b.push(h.mask);
                    b.extend(h.table.to_le_bytes());
                }
            }
        }
        b
    }
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        let v2 = bytes.starts_with(b"AXGR0002");
        if bytes.len() < 10 || bytes.len() > 2048 || (!v2 && !bytes.starts_with(b"AXGR0001")) {
            return Err(Failure::Invalid);
        }
        let mut g = Self::new(bytes[8])?;
        let n = bytes[9] as usize;
        if n > MAX_CONTEXTS {
            return Err(Failure::Invalid);
        }
        let mut i = 10;
        fn rule(b: &[u8], arity: u8) -> Result<Rule, Failure> {
            if b.len() != 3 {
                return Err(Failure::Invalid);
            }
            let mask = b[0];
            let table = u16::from_le_bytes([b[1], b[2]]);
            if mask.count_ones() > u32::from(arity)
                || u32::from(table) >= (1u32 << (1 << mask.count_ones()))
            {
                return Err(Failure::Invalid);
            }
            Ok(Rule { mask, table })
        }
        for _ in 0..n {
            let h = bytes.get(i..i + 6).ok_or(Failure::Invalid)?;
            i += 6;
            let id = u16::from_le_bytes([h[0], h[1]]);
            let r = rule(&h[2..5], g.arity)?;
            let dormant = v2 && h[5] & 0x80 != 0;
            let count = (if v2 { h[5] & 0x7f } else { h[5] }) as usize;
            if count == 0 || count > 4 || g.cells.contains_key(&id) {
                return Err(Failure::Invalid);
            }
            let mut c = Cell {
                active: (!dormant).then_some(r),
                ..Cell::default()
            };
            for _ in 0..count {
                let h = rule(bytes.get(i..i + 3).ok_or(Failure::Invalid)?, g.arity)?;
                i += 3;
                if c.archive.contains(&h) {
                    return Err(Failure::Invalid);
                }
                c.archive.push(h);
            }
            if !c.archive.contains(&r) {
                return Err(Failure::Invalid);
            }
            if dormant && c.archive.last() != Some(&r) {
                return Err(Failure::Invalid);
            }
            g.cells.insert(id, c);
        }
        if i != bytes.len() {
            return Err(Failure::Invalid);
        }
        Ok(g)
    }
}
// Convolution on the eight-bit Boolean cube. The kernel counts pairs of
// equal coordinates: C(8 - popcount(x xor y), 2). Its Walsh spectrum has
// only degrees 0, 1 and 2, with coefficients 7, 7/4 and 1/4. Scale by 4
// to keep the transform integer and use a single exact final division.
fn pair_scores(hist: &Histogram) -> [u32; 256] {
    fn transform(a: &mut [i32; 256]) {
        let mut step = 1;
        while step < 256 {
            for chunk in a.chunks_exact_mut(step * 2) {
                let (l, r) = chunk.split_at_mut(step);
                for (x, y) in l.iter_mut().zip(r) {
                    let (u, v) = (*x, *y);
                    *x = u + v;
                    *y = u - v;
                }
            }
            step *= 2;
        }
    }
    let mut a = std::array::from_fn(|i| i32::from(hist[i][0]) + i32::from(hist[i][1]));
    transform(&mut a);
    for (i, v) in a.iter_mut().enumerate() {
        *v *= match i.count_ones() {
            0 => 28,
            1 => 7,
            2 => 1,
            _ => 0,
        };
    }
    transform(&mut a);
    // The multiplier above is the normalized spectrum, scaled by 4;
    // the unnormalized inverse transform therefore leaves only that factor.
    // Maximum numerator is 4 * 28 * MAX_EVIDENCE, fits i32.
    a.map(|x| {
        debug_assert!(x >= 0 && x % 4 == 0);
        (x / 4) as u32
    })
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pair_convolution_matches_all_projected_marginals() {
        let mut state = 0x58123401u32;
        for count in [0, 1, 16, 64, 256, 1024] {
            let mut hist = [[0u16; 2]; 256];
            for _ in 0..count {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                hist[(state >> 16 & 255) as usize][(state >> 31) as usize] += 1;
            }
            let got = pair_scores(&hist);
            for x in 0..=255u8 {
                let mut expected = 0;
                for m in 0..=255u8 {
                    if m.count_ones() == 2 {
                        for (y, v) in hist.iter().enumerate() {
                            if project(x, m) == project(y as u8, m) {
                                expected += u32::from(v[0]) + u32::from(v[1]);
                            }
                        }
                    }
                }
                assert_eq!(got[x as usize], expected);
            }
        }
    }
    #[test]
    fn independent_batches_preserve_serial_hypotheses_and_budgets() {
        let mut serial = Growth::new(4).unwrap();
        let mut parallel = Growth::new(4).unwrap();
        for phase in 0..3 {
            let rows: Vec<_> = (0..1024u16)
                .flat_map(|i| {
                    (0..8u16).map(move |id| {
                        let x = i.wrapping_mul(173).wrapping_add(id * 31) as u8;
                        let mask = 0x95u8.rotate_left(u32::from(id));
                        (
                            id,
                            x,
                            (!(x & mask).count_ones().is_multiple_of(2)) ^ (phase == 1),
                        )
                    })
                })
                .collect();
            for &(id, x, y) in &rows {
                serial.observe(id, x, y).unwrap();
            }
            parallel.observe_batch(&rows, 4).unwrap();
            assert_eq!(serial.checkpoint(), parallel.checkpoint());
            assert_eq!(serial.stats(), parallel.stats());
            for id in 0..8 {
                for x in 0..=255 {
                    assert_eq!(serial.predict(id, x), parallel.predict(id, x));
                }
            }
        }
        let before = parallel.checkpoint();
        let stats = parallel.stats();
        let overflow: Vec<_> = (8..65).map(|id| (id, 0, false)).collect();
        assert_eq!(parallel.observe_batch(&overflow, 4), Err(Failure::Budget));
        assert_eq!(
            parallel.observe_batch(&[(0, 1, true)], 0),
            Err(Failure::Budget)
        );
        assert_eq!(parallel.checkpoint(), before);
        assert_eq!(parallel.stats(), stats);
    }
    #[test]
    fn dormant_archive_survives_checkpoint_without_reactivating() {
        let mut g = Growth::new(4).unwrap();
        let law = |x: u8| !(x & 0x95).count_ones().is_multiple_of(2);
        for _ in 0..4 {
            for x in 0..=255 {
                g.observe(1, x, law(x)).unwrap();
            }
        }
        let rule = g.rule(1).unwrap();
        let mut legacy = g.checkpoint();
        legacy[7] = b'1';
        assert_eq!(Growth::restore(&legacy).unwrap().rule(1), Some(rule));
        for x in 0..5 {
            g.observe(1, x, !law(x)).unwrap();
        }
        assert_eq!(g.rule(1), None);
        let bytes = g.checkpoint();
        let mut restored = Growth::restore(&bytes).unwrap();
        assert_eq!(restored.checkpoint(), bytes);
        assert_eq!(restored.rule(1), None);
        assert_eq!(restored.cells[&1].archive, vec![rule]);
        for _ in 0..4 {
            for x in 0..=255 {
                restored.observe(1, x, law(x)).unwrap();
            }
        }
        assert_eq!(restored.rule(1), Some(rule));
        assert_eq!(restored.stats().reuses, 1);
    }
    #[test]
    fn expands_and_reuses() {
        let mut g = Growth::new(4).unwrap();
        let law = |x: u8| !(x & 0x95).count_ones().is_multiple_of(2);
        for _ in 0..4 {
            for x in 0..=255 {
                g.observe(1, x, law(x)).unwrap();
            }
        }
        assert_eq!(g.rule(1).unwrap().mask, 0x95);
        let b = g.checkpoint();
        let r = Growth::restore(&b).unwrap();
        for x in 0..=255 {
            assert_eq!(r.predict(1, x), Some(law(x)));
        }
        assert!(Growth::restore(&b[..b.len() - 1]).is_err());
        for _ in 0..4 {
            for x in 0..=255 {
                g.observe(1, x, !law(x)).unwrap();
            }
        }
        for _ in 0..4 {
            for x in 0..=255 {
                g.observe(1, x, law(x)).unwrap();
            }
        }
        assert!(g.stats().reuses > 0);
    }
}
