//! Experimental learned relation proposals, not certified logical entailment.
//! Explicit order, alignment and polarity features; no external inference.
use crate::{cognitive_angular_tissue::AngularTissue, cognitive_hierarchy::Failure};
use std::collections::BTreeSet;
const N: usize = 4096;
const MAX_WORDS: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Lexical,
    Ordered,
    Angular,
}
impl Mode {
    fn id(self) -> u8 {
        match self {
            Self::Lexical => 0,
            Self::Ordered => 1,
            Self::Angular => 2,
        }
    }
}
type Features = Vec<(usize, f32)>;
fn tokenize(s: &str) -> Result<Vec<String>, Failure> {
    if s.len() > 8192 {
        return Err(Failure::Budget);
    }
    let t: Vec<_> = s
        .split(|c: char| !c.is_alphanumeric())
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase)
        .collect();
    if t.len() > MAX_WORDS {
        return Err(Failure::Budget);
    }
    if t.is_empty() {
        return Err(Failure::Invalid);
    }
    Ok(t)
}
fn hash(prefix: &str, s: &str) -> usize {
    let mut h = 2166136261u32;
    for b in prefix.bytes().chain([255]).chain(s.bytes()) {
        h = (h ^ u32::from(b)).wrapping_mul(16777619);
    }
    64 + h as usize % (N - 64)
}
fn ratio(a: usize, b: usize) -> f32 {
    a as f32 / b.max(1) as f32
}
fn neg(w: &str) -> bool {
    matches!(
        w,
        "no" | "not" | "never" | "none" | "neither" | "nobody" | "nothing" | "without" | "cannot"
    )
}
fn anchor(w: &str) -> bool {
    !matches!(
        w,
        "a" | "an"
            | "the"
            | "of"
            | "in"
            | "on"
            | "at"
            | "to"
            | "for"
            | "from"
            | "with"
            | "and"
            | "or"
            | "is"
            | "are"
            | "was"
            | "were"
            | "be"
            | "been"
            | "being"
            | "has"
            | "have"
            | "had"
            | "it"
            | "its"
    )
}
fn features(
    p: &str,
    h: &str,
    mode: Mode,
    tissue: Option<&AngularTissue>,
) -> Result<Features, Failure> {
    let p = tokenize(p)?;
    let h = tokenize(h)?;
    let a: BTreeSet<_> = p.iter().map(String::as_str).collect();
    let b: BTreeSet<_> = h.iter().map(String::as_str).collect();
    let common = a.intersection(&b).count();
    let left: Vec<_> = a.difference(&b).copied().collect();
    let right: Vec<_> = b.difference(&a).copied().collect();
    let cov_p = ratio(common, a.len());
    let cov_h = ratio(common, b.len());
    let jac = ratio(common, a.union(&b).count());
    let mut f = vec![
        (0, 1.),
        (1, cov_p),
        (2, cov_h),
        (3, jac),
        (4, ratio(p.len().min(h.len()), p.len().max(h.len()))),
        (5, ratio(p.len(), MAX_WORDS)),
        (6, ratio(h.len(), MAX_WORDS)),
        (7, f32::from(p == h)),
        (8, cov_p * cov_h),
        (9, f32::from(left.is_empty())),
        (10, f32::from(right.is_empty())),
    ];
    // Residual lexical observations are learned, not hard-coded class rules.
    for &w in &left {
        f.push((hash("p-only", w), 0.5));
    }
    for &w in &right {
        f.push((hash("h-only", w), 0.5));
    }
    if mode != Mode::Lexical {
        let mut dp = [0usize; MAX_WORDS + 1];
        let mut contiguous = [0usize; MAX_WORDS + 1];
        let mut longest = 0;
        for x in &p {
            let mut prev = 0;
            let mut prev_c = 0;
            for (j, y) in h.iter().enumerate() {
                let k = j + 1;
                let old = dp[k];
                let old_c = contiguous[k];
                if x == y {
                    dp[k] = prev + 1;
                    contiguous[k] = prev_c + 1;
                    longest = longest.max(contiguous[k]);
                } else {
                    dp[k] = dp[k].max(dp[k - 1]);
                    contiguous[k] = 0;
                }
                prev = old;
                prev_c = old_c;
            }
        }
        let lcs = dp[h.len()];
        let order = ratio(lcs, common);
        let prefix = p.iter().zip(&h).take_while(|(x, y)| x == y).count();
        let suffix = p
            .iter()
            .rev()
            .zip(h.iter().rev())
            .take_while(|(x, y)| x == y)
            .count();
        let pn = p.iter().filter(|w| neg(w)).count();
        let hn = h.iter().filter(|w| neg(w)).count();
        let mismatch = f32::from((pn == 0) != (hn == 0));
        let pb = p
            .windows(2)
            .filter(|w| h.windows(2).any(|v| v == *w))
            .count();
        let hb = h
            .windows(2)
            .filter(|w| p.windows(2).any(|v| v == *w))
            .count();
        let swap = f32::from(left.is_empty() && right.is_empty() && p != h);
        f.extend([
            (11, ratio(lcs, p.len())),
            (12, ratio(lcs, h.len())),
            (13, order.min(1.)),
            (14, ratio(longest, h.len())),
            (15, ratio(longest, p.len())),
            (16, ratio(prefix, p.len().min(h.len()))),
            (17, ratio(suffix, p.len().min(h.len()))),
            (18, f32::from(pn > 0)),
            (19, f32::from(hn > 0)),
            (20, mismatch),
            (21, mismatch * jac),
            (22, f32::from(pn > hn)),
            (23, f32::from(hn > pn)),
            (24, ratio(pb, p.len().saturating_sub(1))),
            (25, ratio(hb, h.len().saturating_sub(1))),
            (26, swap),
            (27, swap * order.min(1.)),
            (28, f32::from(lcs == h.len())),
            (29, f32::from(longest == h.len())),
            (30, f32::from(p.first() == h.first())),
            (31, f32::from(p.last() == h.last())),
        ]);
        // Learn local sequence differences as additional evidence, including
        // function words; do not infer contradiction from a cue alone.
        for (side, x, y) in [("p-bigram", &p, &h), ("h-bigram", &h, &p)] {
            for pair in x.windows(2) {
                if !y.windows(2).any(|v| v == pair) {
                    f.push((hash(side, &format!("{} {}", pair[0], pair[1])), 0.25));
                }
            }
        }
    }
    if mode == Mode::Angular {
        let t = tissue.ok_or(Failure::Invalid)?;
        let sim = |x: &str, y: &str| {
            if x == y {
                1.
            } else {
                t.distance(x, y)
                    .map_or(0., |d| (1. - d as f32 / 256.).max(0.))
            }
        };
        // Directional best matches on salient residuals; order is an
        // independent signal, not discarded by the angular representation.
        let directed = |x: &[&str], y: &[&str]| {
            let v: Vec<_> = x
                .iter()
                .filter(|w| anchor(w))
                .map(|w| {
                    y.iter()
                        .filter(|z| anchor(z))
                        .map(|z| sim(w, z))
                        .fold(0f32, f32::max)
                })
                .collect();
            if v.is_empty() {
                1.
            } else {
                v.iter().sum::<f32>() / v.len() as f32
            }
        };
        let l = directed(&left, &right);
        let r = directed(&right, &left);
        let ap: Vec<_> = p.iter().filter(|w| anchor(w)).map(String::as_str).collect();
        let ah: Vec<_> = h.iter().filter(|w| anchor(w)).map(String::as_str).collect();
        let mut dp = [0f32; MAX_WORDS + 1];
        for x in &ap {
            let mut prev = 0.;
            for (j, y) in ah.iter().enumerate() {
                let k = j + 1;
                let old = dp[k];
                dp[k] = dp[k].max(dp[k - 1]).max(prev + sim(x, y));
                prev = old;
            }
        }
        f.extend([
            (32, l),
            (33, r),
            (34, l * r),
            (35, directed(&ap, &ah)),
            (36, directed(&ah, &ap)),
            (37, dp[ah.len()] / ap.len().max(1) as f32),
            (38, dp[ah.len()] / ah.len().max(1) as f32),
            (39, l * jac),
            (40, r * jac),
        ]);
    }
    Ok(f)
}

pub struct Learner {
    mode: Mode,
    weights: Vec<[f32; 3]>,
}
#[derive(serde::Serialize, Debug, PartialEq)]
pub struct Proposal {
    pub label: u8,
    pub confidence: f32,
    pub probabilities: [f32; 3],
}
impl Learner {
    pub fn new(mode: Mode) -> Self {
        Self {
            mode,
            weights: vec![[0.; 3]; N],
        }
    }
    fn probabilities(&self, f: &Features) -> [f32; 3] {
        let mut z = [0f32; 3];
        for &(i, x) in f {
            for (v, w) in z.iter_mut().zip(self.weights[i]) {
                *v += x * w;
            }
        }
        let max = z.into_iter().fold(f32::NEG_INFINITY, f32::max);
        let mut p = z.map(|v| (v - max).exp());
        let s = p.iter().sum::<f32>();
        for v in &mut p {
            *v /= s;
        }
        p
    }
    pub fn learn(
        &mut self,
        p: &str,
        h: &str,
        label: u8,
        tissue: Option<&AngularTissue>,
    ) -> Result<(), Failure> {
        if label > 2 {
            return Err(Failure::Invalid);
        }
        let f = features(p, h, self.mode, tissue)?;
        let prob = self.probabilities(&f);
        for (i, x) in f {
            for (c, w) in self.weights[i].iter_mut().enumerate() {
                *w = (*w * (1. - 0.0001)
                    + 0.08 * x * (f32::from(c == usize::from(label)) - prob[c]))
                    .clamp(-16., 16.);
            }
        }
        Ok(())
    }
    pub fn propose(
        &self,
        p: &str,
        h: &str,
        tissue: Option<&AngularTissue>,
    ) -> Result<Proposal, Failure> {
        let prob = self.probabilities(&features(p, h, self.mode, tissue)?);
        let label = (0..3)
            .max_by(|&i, &j| prob[i].total_cmp(&prob[j]).then(j.cmp(&i)))
            .unwrap();
        Ok(Proposal {
            label: label as u8,
            confidence: prob[label],
            probabilities: prob,
        })
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut b = b"AXEN0001".to_vec();
        b.push(self.mode.id());
        for row in &self.weights {
            for &v in row {
                b.extend(v.to_le_bytes());
            }
        }
        b
    }
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() != 9 + N * 12 || !b.starts_with(b"AXEN0001") {
            return Err(Failure::Invalid);
        }
        let mode = match b[8] {
            0 => Mode::Lexical,
            1 => Mode::Ordered,
            2 => Mode::Angular,
            _ => return Err(Failure::Invalid),
        };
        let mut weights = Vec::with_capacity(N);
        for row in b[9..].as_chunks::<12>().0 {
            let w = std::array::from_fn(|i| {
                f32::from_le_bytes(row[i * 4..i * 4 + 4].try_into().unwrap())
            });
            if w.iter().any(|v| !v.is_finite() || v.abs() > 16.) {
                return Err(Failure::Invalid);
            }
            weights.push(w);
        }
        Ok(Self { mode, weights })
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn learns_and_preserves_order_signal() {
        let mut l = Learner::new(Mode::Ordered);
        for _ in 0..80 {
            l.learn("Alice sees Bob", "Alice sees Bob", 0, None)
                .unwrap();
            l.learn("Alice sees Bob", "Bob sees Alice", 1, None)
                .unwrap();
            l.learn("Alice sees Bob", "Alice does not see Bob", 2, None)
                .unwrap();
        }
        assert_eq!(
            l.propose("Alice sees Bob", "Bob sees Alice", None)
                .unwrap()
                .label,
            1
        );
        assert_eq!(
            l.propose("Alice sees Bob", "Alice does not see Bob", None)
                .unwrap()
                .label,
            2
        );
        let b = l.checkpoint();
        assert_eq!(
            Learner::restore(&b)
                .unwrap()
                .propose("Alice sees Bob", "Alice sees Bob", None)
                .unwrap()
                .label,
            0
        );
        assert!(Learner::restore(&b[..b.len() - 1]).is_err());
        assert!(l.learn("x", "y", 3, None).is_err());
    }
}
