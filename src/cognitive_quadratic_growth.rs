//! Active identification of degree <= 2 Boolean polynomials in sixteen variables.
//! The host must offer the requested intervention; labels never enter predictions.
//! Admission uses a separate validation stream; a bounded archive permits recall.
use crate::cognitive_hierarchy::Failure;
use serde::{Deserialize, Serialize};

const POINTS: usize = 137;
const REPEATS: u8 = 9;
const VALIDATE: u16 = 256;
const MAX_ERRORS: u16 = 23;
const RECALL: u16 = 64;
const ARCHIVE: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum Policy {
    #[default]
    Fixed,
    EarlyStop,
    Guarded,
}
impl Policy {
    fn validation(self) -> (u16, u16) {
        if self == Self::Guarded {
            (768, 69)
        } else {
            (VALIDATE, MAX_ERRORS)
        }
    }
    fn early(self) -> bool {
        self != Self::Fixed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Quadratic {
    constant: bool,
    linear: u16,
    upper: [u16; 16],
}
impl Quadratic {
    pub fn apply(self, x: u16) -> bool {
        let mut parity = self.constant ^ ((x & self.linear).count_ones() & 1 != 0);
        let mut bits = x;
        while bits != 0 {
            let i = bits.trailing_zeros() as usize;
            parity ^= (x & self.upper[i]).count_ones() & 1 != 0;
            bits &= bits - 1;
        }
        parity
    }
    fn valid(self) -> bool {
        self.upper
            .iter()
            .enumerate()
            .all(|(i, &v)| u32::from(v) & ((1u32 << (i + 1)) - 1) == 0)
    }
    fn fit(votes: &[u8]) -> Self {
        let bit = |i: usize| votes[i] > REPEATS / 2;
        let constant = bit(0);
        let mut linear = 0;
        for i in 0..16 {
            if bit(1 + i) ^ constant {
                linear |= 1 << i;
            }
        }
        let mut upper = [0; 16];
        let mut k = 17;
        for (i, row) in upper.iter_mut().enumerate() {
            for j in i + 1..16 {
                if bit(k) ^ bit(1 + i) ^ bit(1 + j) ^ constant {
                    *row |= 1 << j;
                }
                k += 1;
            }
        }
        Self {
            constant,
            linear,
            upper,
        }
    }
}
fn point(k: usize) -> u16 {
    if k == 0 {
        return 0;
    }
    if k < 17 {
        return 1 << (k - 1);
    }
    let mut k = k - 17;
    for i in 0..16 {
        let n = 15 - i;
        if k < n {
            return (1 << i) | (1 << (i + 1 + k));
        }
        k -= n;
    }
    unreachable!("bounded fit point")
}
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stats {
    pub observations: u64,
    pub interventions: u64,
    pub admitted: u64,
    pub reused: u64,
    pub rejected: u64,
    pub drift: u64,
}

#[derive(Serialize, Deserialize)]
#[serde(tag = "stage", deny_unknown_fields)]
enum State {
    Fit {
        votes: Vec<u8>,
        point: usize,
        repeats: u8,
    },
    Validate {
        law: Quadratic,
        n: u16,
        errors: u16,
    },
    Recall {
        n: u16,
        errors: [u16; ARCHIVE],
    },
    Active {
        law: Quadratic,
        recent: u32,
    },
}
impl State {
    fn fit() -> Self {
        Self::Fit {
            votes: vec![0; POINTS],
            point: 0,
            repeats: 0,
        }
    }
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct QuadraticGrowth {
    #[serde(default)]
    policy: Policy,
    state: State,
    archive: Vec<Quadratic>,
    stats: Stats,
}
impl Default for QuadraticGrowth {
    fn default() -> Self {
        Self {
            policy: Policy::Fixed,
            state: State::fit(),
            archive: vec![],
            stats: Stats::default(),
        }
    }
}
impl QuadraticGrowth {
    pub fn new(policy: Policy) -> Self {
        Self {
            policy,
            ..Self::default()
        }
    }
    /// Return the next required intervention, or None for a passive observation.
    pub fn suggest(&self) -> Option<u16> {
        match self.state {
            State::Fit { point: k, .. } => Some(point(k)),
            _ => None,
        }
    }
    pub fn predict(&self, x: u16) -> Option<bool> {
        match self.state {
            State::Active { law, .. } => Some(law.apply(x)),
            _ => None,
        }
    }
    pub fn stats(&self) -> &Stats {
        &self.stats
    }
    fn admit(&mut self, law: Quadratic) {
        if self.archive.contains(&law) {
            self.stats.reused += 1;
        } else {
            self.stats.admitted += 1;
        }
        self.archive.retain(|x| *x != law);
        self.archive.push(law);
        if self.archive.len() > ARCHIVE {
            self.archive.remove(0);
        }
        self.state = State::Active { law, recent: 0 };
    }
    pub fn observe(&mut self, x: u16, y: bool) -> Result<(), Failure> {
        if self.suggest().is_some_and(|expected| expected != x)
            || self.stats.observations >= u64::MAX / 2
        {
            return Err(Failure::Invalid);
        }
        self.stats.observations += 1;
        let policy = self.policy;
        let (validation, max_errors) = policy.validation();
        match &mut self.state {
            State::Fit {
                votes,
                point: k,
                repeats,
            } => {
                self.stats.interventions += 1;
                votes[*k] += u8::from(y);
                *repeats += 1;
                if *repeats == REPEATS
                    || policy.early() && (votes[*k] >= 5 || *repeats - votes[*k] >= 5)
                {
                    if policy.early() {
                        votes[*k] = if votes[*k] >= 5 { REPEATS } else { 0 };
                    }
                    *repeats = 0;
                    *k += 1;
                    if *k == POINTS {
                        self.state = State::Validate {
                            law: Quadratic::fit(votes),
                            n: 0,
                            errors: 0,
                        };
                    }
                }
            }
            State::Validate { law, n, errors } => {
                *n += 1;
                *errors += u16::from(law.apply(x) != y);
                if *errors > max_errors {
                    self.stats.rejected += 1;
                    self.state = State::fit();
                } else if *n == validation {
                    let law = *law;
                    self.admit(law);
                }
            }
            State::Recall { n, errors } => {
                *n += 1;
                for (e, law) in errors.iter_mut().zip(&self.archive) {
                    *e += u16::from(law.apply(x) != y);
                }
                if *n == RECALL {
                    let mut ranked: Vec<_> =
                        errors[..self.archive.len()].iter().enumerate().collect();
                    ranked.sort_unstable_by_key(|&(i, e)| (*e, i));
                    let candidate = ranked
                        .first()
                        .filter(|(_, e)| **e <= 6)
                        .filter(|(_, e)| {
                            ranked.get(1).is_none_or(|(_, runner)| **runner >= **e + 10)
                        })
                        .map(|(i, _)| self.archive[*i]);
                    self.state = if let Some(law) = candidate {
                        State::Validate {
                            law,
                            n: 0,
                            errors: 0,
                        }
                    } else {
                        State::fit()
                    };
                }
            }
            State::Active { law, recent } => {
                *recent = (*recent << 1) | u32::from(law.apply(x) != y);
                if recent.count_ones() >= 10 {
                    self.stats.drift += 1;
                    self.state = State::Recall {
                        n: 0,
                        errors: [0; ARCHIVE],
                    };
                }
            }
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Vec<u8> {
        serde_json::to_vec(self).expect("finite bounded state")
    }
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() > 8192 {
            return Err(Failure::Budget);
        }
        let s: Self = serde_json::from_slice(b).map_err(|_| Failure::Invalid)?;
        let n = s.stats.observations;
        let (validation, max_errors) = s.policy.validation();
        if n > u64::MAX / 2
            || [
                s.stats.interventions,
                s.stats.admitted,
                s.stats.reused,
                s.stats.rejected,
                s.stats.drift,
            ]
            .iter()
            .any(|&v| v > n)
            || s.archive.len() > ARCHIVE
            || s.archive
                .iter()
                .enumerate()
                .any(|(i, l)| !l.valid() || s.archive[..i].contains(l))
        {
            return Err(Failure::Invalid);
        }
        let valid = match &s.state {
            State::Fit {
                votes,
                point,
                repeats,
            } => {
                votes.len() == POINTS
                    && *point < POINTS
                    && *repeats < REPEATS
                    && (*point as u64
                        * if s.policy.early() {
                            5
                        } else {
                            u64::from(REPEATS)
                        }
                        + u64::from(*repeats))
                        <= s.stats.interventions
                    && (!s.policy.early()
                        || (votes[*point] < 5
                            && *repeats - votes[*point].min(*repeats) < 5
                            && votes[..*point].iter().all(|&v| v == 0 || v == REPEATS)))
                    && votes.iter().enumerate().all(|(i, &v)| {
                        v <= if i < *point {
                            REPEATS
                        } else if i == *point {
                            *repeats
                        } else {
                            0
                        }
                    })
            }
            State::Validate {
                law,
                n: seen,
                errors,
            } => {
                law.valid()
                    && *seen < validation
                    && *errors <= max_errors
                    && errors <= seen
                    && u64::from(*seen) <= n
            }
            State::Recall { n: seen, errors } => {
                !s.archive.is_empty()
                    && *seen < RECALL
                    && u64::from(*seen) <= n
                    && errors
                        .iter()
                        .enumerate()
                        .all(|(i, &e)| e <= if i < s.archive.len() { *seen } else { 0 })
            }
            State::Active { law, recent } => {
                s.archive.last() == Some(law) && recent.count_ones() < 10
            }
        };
        if !valid {
            return Err(Failure::Invalid);
        }
        Ok(s)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn guarded_stops_at_five_and_validates_longer() {
        let mut g = QuadraticGrowth::new(Policy::Guarded);
        let truth = |x: u16| x & 3 == 3;
        for _ in 0..POINTS * 5 {
            let x = g.suggest().unwrap();
            g.observe(x, truth(x)).unwrap();
            let b = g.snapshot();
            g = QuadraticGrowth::restore(&b).unwrap();
        }
        assert_eq!(g.stats.interventions, 685);
        assert!(g.suggest().is_none());
        for x in 0..767 {
            g.observe(x, truth(x)).unwrap();
            assert!(g.predict(x).is_none());
        }
        g.observe(767, truth(767)).unwrap();
        assert!((0..=u16::MAX).all(|x| g.predict(x) == Some(truth(x))));
    }
    #[test]
    fn active_fit_and_restore() {
        let truth = |x: u16| !(x & 7).count_ones().is_multiple_of(2) ^ ((x & 0x8100) == 0x8100);
        let mut g = QuadraticGrowth::default();
        assert!(g.observe(2, true).is_err());
        for _ in 0..POINTS * usize::from(REPEATS) {
            let x = g.suggest().unwrap();
            g.observe(x, truth(x)).unwrap();
        }
        assert_eq!(g.predict(0), None);
        for x in 0..VALIDATE {
            g.observe(x, truth(x)).unwrap();
        }
        assert!((0..=u16::MAX).all(|x| g.predict(x) == Some(truth(x))));
        let bytes = g.snapshot();
        assert_eq!(QuadraticGrowth::restore(&bytes).unwrap().snapshot(), bytes);
        assert!(QuadraticGrowth::restore(b"{}").is_err());
    }
}
