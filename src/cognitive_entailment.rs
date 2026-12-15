//! Experimental learned relation proposals, not certified logical entailment.
//! Explicit order, alignment and polarity features; no external inference.
use crate::cognitive_pathways::ExpertTracker;
use crate::{cognitive_angular_tissue::AngularTissue, cognitive_hierarchy::Failure};
use std::collections::BTreeSet;
const N: usize = 4096;
const MAX_WORDS: usize = 64;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Lexical,
    Ordered,
    Angular,
    Aligned,
    Scoped,
    Projected,
}
impl Mode {
    fn id(self) -> u8 {
        match self {
            Self::Lexical => 0,
            Self::Ordered => 1,
            Self::Angular => 2,
            Self::Aligned => 3,
            Self::Scoped => 4,
            Self::Projected => 5,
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
    p_text: &str,
    h_text: &str,
    mode: Mode,
    tissue: Option<&AngularTissue>,
) -> Result<Features, Failure> {
    let p = tokenize(p_text)?;
    let h = tokenize(h_text)?;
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
    if matches!(mode, Mode::Aligned | Mode::Scoped | Mode::Projected) {
        alignment(&p, &h, &mut f);
    }
    if matches!(mode, Mode::Scoped | Mode::Projected) {
        operator_context(p_text, h_text, &mut f);
    }
    if mode == Mode::Projected {
        projected_edit(p_text, h_text, &p, &h, &mut f);
    }
    Ok(f)
}

// Project learned lexical evidence through negation for one aligned substitution.
fn projected_edit(p_text: &str, h_text: &str, p: &[String], h: &[String], out: &mut Features) {
    if p.len() != h.len() {
        return;
    }
    let Some(i) = p.iter().zip(h).position(|(x, y)| x != y) else {
        return;
    };
    let (x, y) = (p[i].as_str(), h[i].as_str());
    if p[i + 1..] != h[i + 1..] || !anchor(x) || !anchor(y) || neg(x) || neg(y) {
        return;
    }
    fn polarity(text: &str, words: &[String], index: usize) -> bool {
        let sentential = index >= 6
            && words[..6]
                .iter()
                .map(String::as_str)
                .eq(["it", "is", "not", "the", "case", "that"]);
        let mut start = 0;
        for clause in text.split([',', ';', ':', '.', '!', '?']) {
            let end = start
                + clause
                    .split(|c: char| !c.is_alphanumeric())
                    .filter(|w| !w.is_empty())
                    .count();
            if index < end {
                break;
            }
            start = end;
        }
        if sentential {
            start = start.max(6);
        }
        let count = words[start..index]
            .iter()
            .rev()
            .take_while(|w| !matches!(w.as_str(), "and" | "or" | "but"))
            .filter(|w| neg(w))
            .count();
        (count + usize::from(sentential)) % 2 != 0
    }

    let down = polarity(p_text, p, i);
    if down != polarity(h_text, h, i) {
        return;
    }
    let sign = if down { -1. } else { 1. };
    out.extend([
        (hash("p-projected", x), sign),
        (hash("h-projected", y), sign),
        (hash("projected-pair", &format!("{x} {y}")), sign),
        (
            hash("projected-suffix", "hypothesis"),
            sign * f32::from(y.len() >= 3 && x.ends_with(y)),
        ),
        (
            hash("projected-suffix", "premise"),
            sign * f32::from(x.len() >= 3 && y.ends_with(x)),
        ),
    ]);
}

/// Retain local context around operators, including contracted negation.
/// These windows contribute evidence to the learned classifier.
fn operator_context(p: &str, h: &str, out: &mut Features) {
    fn contexts(text: &str) -> [BTreeSet<String>; 3] {
        let mut sets: [BTreeSet<String>; 3] = std::array::from_fn(|_| BTreeSet::new());
        for clause in text.split([',', ';', ':', '.', '!', '?']) {
            let words: Vec<_> = clause
                .split(|c: char| !(c.is_alphanumeric() || matches!(c, '\'' | '’')))
                .filter(|s| !s.is_empty())
                .map(|s| s.to_lowercase().replace('’', "'"))
                .collect();
            for (i, word) in words.iter().enumerate() {
                let kind = match word.as_str() {
                    w if neg(w) || w.ends_with("n't") => 0,
                    "if" | "unless" | "when" | "provided" => 1,
                    "all" | "every" | "each" | "some" | "many" | "most" | "few" | "only" => 2,
                    _ => continue,
                };
                let mut nearby = words[..i]
                    .iter()
                    .rev()
                    .filter(|s| anchor(s))
                    .take(2)
                    .map(String::as_str)
                    .collect::<Vec<_>>();
                nearby.reverse();
                nearby.push(word);
                nearby.extend(
                    words[i + 1..]
                        .iter()
                        .take_while(|s| !matches!(s.as_str(), "and" | "or" | "but"))
                        .filter(|s| anchor(s))
                        .take(3)
                        .map(String::as_str),
                );
                sets[kind].insert(nearby.join(" "));
            }
        }
        sets
    }
    let a = contexts(p);
    let b = contexts(h);
    for (i, (left, right)) in a.iter().zip(&b).enumerate() {
        let base = 57 + 2 * i;
        out.push((base, f32::from(left.is_empty() != right.is_empty())));
        out.push((
            base + 1,
            f32::from(!left.is_empty() && !right.is_empty() && left.is_disjoint(right)),
        ));
        for (side, from, to) in [("p-operator", left, right), ("h-operator", right, left)] {
            for context in from.difference(to) {
                out.push((hash(side, context), 0.5));
            }
        }
    }
}

/// Align only unambiguous token identities, then distinguish coherent
/// movement of a block from changes to the relative order of its anchors.
/// Repeated tokens are deliberately not given an arbitrary correspondence.
fn alignment(p: &[String], h: &[String], f: &mut Features) {
    use std::collections::BTreeMap;
    fn positions(words: &[String]) -> BTreeMap<&str, Option<usize>> {
        let mut out = BTreeMap::new();
        for (i, w) in words.iter().enumerate() {
            out.entry(w.as_str())
                .and_modify(|v| *v = None)
                .or_insert(Some(i));
        }
        out
    }
    let left = positions(p);
    let right = positions(h);
    let mut pairs: Vec<_> = left
        .iter()
        .filter_map(|(w, i)| Some(((*i)?, (*right.get(w)?)?)))
        .collect();
    pairs.sort_unstable();
    let n = pairs.len();
    if n == 0 {
        return;
    }
    let mut ranks: Vec<_> = (0..n).collect();
    ranks.sort_unstable_by_key(|&i| pairs[i].1);
    let mut inverse = vec![0; n];
    for (rank, &i) in ranks.iter().enumerate() {
        inverse[i] = rank;
    }
    let mut inversions = 0;
    let mut far = 0;
    let mut moved = 0;
    let mut max_shift = 0;
    let mut shift = 0;
    let mut runs = 1;
    let mut local = 0;
    let mut context = 0;
    for (i, &(x, y)) in pairs.iter().enumerate() {
        let d = i.abs_diff(inverse[i]);
        moved += usize::from(d > 0);
        max_shift = max_shift.max(d);
        shift += d;
        if i > 0 && inverse[i] != inverse[i - 1] + 1 {
            runs += 1;
        }
        if i > 0 && x == pairs[i - 1].0 + 1 && y == pairs[i - 1].1 + 1 {
            local += 1;
        }
        let prev = x.checked_sub(1).and_then(|j| p.get(j));
        let next = p.get(x + 1);
        let prev_h = y.checked_sub(1).and_then(|j| h.get(j));
        let next_h = h.get(y + 1);
        context += usize::from(prev == prev_h) + usize::from(next == next_h);
        if d > 0 {
            // Learn which surrounding contexts tend to admit movement. No
            // fixed semantic verdict is assigned to an inversion.
            for (prefix, w) in [("move-prev", prev), ("move-next", next)] {
                if let Some(w) = w {
                    f.push((hash(prefix, w), 0.25));
                }
            }
            f.push((hash("move-token", &p[x]), 0.25));
        }
        for j in i + 1..n {
            if inverse[i] > inverse[j] {
                inversions += 1;
                far += usize::from(j - i > 2);
            }
        }
    }
    let denom = n.saturating_mul(n.saturating_sub(1)) / 2;
    let inv = ratio(inversions, denom);
    let mov = ratio(moved, n);
    let mean = ratio(shift, n * n);
    f.extend([
        (41, ratio(n, p.len())),
        (42, ratio(n, h.len())),
        (43, inv),
        (44, mov),
        (45, mean),
        (46, ratio(max_shift, n)),
        (47, ratio(runs, n)),
        (48, ratio(local, n.saturating_sub(1))),
        (49, ratio(context, 2 * n)),
        (50, ratio(far, denom)),
        (51, inv * mov),
        (52, mean * mov),
        (53, f32::from(inversions == 0)),
        (54, f32::from(moved == 2)),
        (55, f32::from(moved > 2)),
        (56, f32::from(n == p.len() && n == h.len())),
    ]);
}

pub struct Learner {
    mode: Mode,
    weights: Vec<[f32; 3]>,
}

/// Three independent acquired equivalence specialists. The prediction uses
/// one route; explicit feedback evaluates the two other routes and updates
/// only selection weights. Specialist checkpoints remain unchanged.
pub struct RelationCouncil<'a> {
    models: [&'a Learner; 3],
    tracker: ExpertTracker,
    identities: [u64; 3],
    pending: Option<Pending>,
}
struct Pending {
    ticket: u64,
    bucket: usize,
    route: usize,
    label: Option<u8>,
    premise: String,
    hypothesis: String,
}
#[derive(serde::Serialize, Debug, PartialEq)]
pub struct CouncilPrediction {
    pub ticket: u64,
    pub route: usize,
    pub bucket: usize,
    pub label: Option<u8>,
    pub confidence: Option<f32>,
    pub weights: [f64; 3],
}
#[derive(serde::Serialize, Debug, PartialEq)]
pub struct CouncilFeedback {
    pub predictions: [Option<u8>; 3],
    pub correct: [bool; 3],
}
impl<'a> RelationCouncil<'a> {
    pub fn new(models: [&'a Learner; 3], contextual: bool) -> Result<Self, Failure> {
        if models
            .iter()
            .map(|m| m.mode())
            .ne([Mode::Lexical, Mode::Ordered, Mode::Aligned])
        {
            return Err(Failure::Invalid);
        }
        let identities = models.map(|m| {
            m.checkpoint()
                .into_iter()
                .fold(14695981039346656037u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(1099511628211)
                })
        });
        Ok(Self {
            models,
            tracker: ExpertTracker::new(contextual),
            identities,
            pending: None,
        })
    }
    fn bucket(p: &str, h: &str) -> Result<usize, Failure> {
        let a = tokenize(p)?;
        let b = tokenize(h)?;
        let mut x = a.iter().collect::<Vec<_>>();
        let mut y = b.iter().collect::<Vec<_>>();
        x.sort_unstable();
        y.sort_unstable();
        let group = if x == y {
            0
        } else {
            x.dedup();
            y.dedup();
            let (x, y) = (
                x.into_iter().collect::<BTreeSet<_>>(),
                y.into_iter().collect::<BTreeSet<_>>(),
            );
            let overlap = x.intersection(&y).count();
            let union = x.union(&y).count();
            if overlap * 2 < union {
                1
            } else if overlap * 4 < union * 3 {
                2
            } else if overlap * 10 < union * 9 {
                3
            } else {
                4
            }
        };
        Ok(1 + group + 5 * usize::from(p.trim_end().ends_with('?') && h.trim_end().ends_with('?')))
    }
    fn symmetric(
        &self,
        route: usize,
        p: &str,
        h: &str,
    ) -> Result<(Option<u8>, Option<f32>), Failure> {
        let a = self.models[route].propose(p, h, None)?;
        let b = self.models[route].propose(h, p, None)?;
        let prob = std::array::from_fn::<_, 3, _>(|i| {
            (f64::from(a.probabilities[i]) + f64::from(b.probabilities[i])) / 2.
        });
        let label = (0..3)
            .max_by(|&i, &j| prob[i].total_cmp(&prob[j]).then(j.cmp(&i)))
            .unwrap();
        Ok(if label == 2 {
            (None, None)
        } else {
            (Some(label as u8), Some(prob[label] as f32))
        })
    }
    pub fn predict(
        &mut self,
        premise: String,
        hypothesis: String,
    ) -> Result<CouncilPrediction, Failure> {
        if self.pending.is_some() {
            return Err(Failure::Invalid);
        }
        let bucket = Self::bucket(&premise, &hypothesis)?;
        let route = self.tracker.choose(bucket);
        let (label, confidence) = self.symmetric(route, &premise, &hypothesis)?;
        let ticket = self.tracker.count().checked_add(1).ok_or(Failure::Budget)?;
        let weights = self.tracker.weights(bucket);
        self.pending = Some(Pending {
            ticket,
            bucket,
            route,
            label,
            premise,
            hypothesis,
        });
        Ok(CouncilPrediction {
            ticket,
            route,
            bucket,
            label,
            confidence,
            weights,
        })
    }
    pub fn feedback(&mut self, ticket: u64, label: u8) -> Result<CouncilFeedback, Failure> {
        let p = self.pending.as_ref().ok_or(Failure::Invalid)?;
        if p.ticket != ticket || label > 1 {
            return Err(Failure::Invalid);
        }
        let mut predictions = [None; 3];
        for (i, v) in predictions.iter_mut().enumerate() {
            *v = if i == p.route {
                p.label
            } else {
                self.symmetric(i, &p.premise, &p.hypothesis)?.0
            };
        }
        let correct = predictions.map(|v| v == Some(label));
        self.tracker.feedback(p.bucket, correct);
        self.pending = None;
        Ok(CouncilFeedback {
            predictions,
            correct,
        })
    }
    /// Save only after the prediction/feedback transaction is complete.
    /// Model identity detects accidental checkpoint swaps, not authenticity.
    pub fn snapshot(&self) -> Result<Vec<u8>, Failure> {
        if self.pending.is_some() {
            return Err(Failure::Invalid);
        }
        let mut b = b"AXRC0001".to_vec();
        for h in self.identities {
            b.extend(h.to_le_bytes());
        }
        b.extend(self.tracker.snapshot());
        Ok(b)
    }
    pub fn restore(models: [&'a Learner; 3], contextual: bool, b: &[u8]) -> Result<Self, Failure> {
        let mut s = Self::new(models, contextual)?;
        if b.len() < 32
            || &b[..8] != b"AXRC0001"
            || b[8..32]
                .as_chunks::<8>()
                .0
                .iter()
                .zip(s.identities)
                .any(|(x, y)| u64::from_le_bytes(*x) != y)
        {
            return Err(Failure::Invalid);
        }
        let tracker = ExpertTracker::restore(&b[32..]).ok_or(Failure::Invalid)?;
        if tracker.contextual() != contextual {
            return Err(Failure::Invalid);
        }
        s.tracker = tracker;
        Ok(s)
    }
}
#[derive(serde::Serialize, Debug, PartialEq)]
pub struct Proposal {
    pub label: u8,
    pub confidence: f32,
    pub probabilities: [f32; 3],
}
impl Learner {
    pub fn mode(&self) -> Mode {
        self.mode
    }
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
        let mut target = [0.; 3];
        *target.get_mut(usize::from(label)).ok_or(Failure::Invalid)? = 1.;
        self.learn_distribution(p, h, target, tissue)
    }

    pub fn learn_distribution(
        &mut self,
        p: &str,
        h: &str,
        target: [f32; 3],
        tissue: Option<&AngularTissue>,
    ) -> Result<(), Failure> {
        if target.iter().any(|v| !(0.0..=1.0).contains(v))
            || (target.iter().sum::<f32>() - 1.).abs() > 1e-5
        {
            return Err(Failure::Invalid);
        }
        let f = features(p, h, self.mode, tissue)?;
        let prob = self.probabilities(&f);
        for (i, x) in f {
            for (c, w) in self.weights[i].iter_mut().enumerate() {
                *w = (*w * (1. - 0.0001) + 0.08 * x * (target[c] - prob[c])).clamp(-16., 16.);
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
            3 => Mode::Aligned,
            4 => Mode::Scoped,
            5 => Mode::Projected,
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
    fn lexical_projection_respects_the_local_clause_and_double_negation() {
        let weight = |p, h| {
            let mut signals = Vec::new();
            projected_edit(
                p,
                h,
                &tokenize(p).unwrap(),
                &tokenize(h).unwrap(),
                &mut signals,
            );
            signals
                .into_iter()
                .find(|&(i, _)| i == hash("p-projected", "sparrow"))
                .map(|(_, v)| v)
        };
        assert_eq!(weight("I see a sparrow", "I see a bird"), Some(1.));
        assert_eq!(weight("I see no sparrow", "I see no bird"), Some(-1.));
        assert_eq!(
            weight(
                "I do not run, but I see a sparrow",
                "I do not run, but I see a bird"
            ),
            Some(1.)
        );
        assert_eq!(
            weight(
                "It is not the case that I see no sparrow",
                "It is not the case that I see no bird"
            ),
            Some(1.)
        );
        assert_eq!(weight("I see no sparrow", "I see a bird"), None);
        assert_eq!(
            Learner::restore(&Learner::new(Mode::Projected).checkpoint())
                .unwrap()
                .mode(),
            Mode::Projected
        );
    }

    #[test]
    fn distribution_update_preserves_hard_labels_and_rejects_invalid_targets() {
        let (p, h) = ("Alice sees Bob", "Bob sees Alice");
        let mut hard = Learner::new(Mode::Scoped);
        let mut soft = Learner::new(Mode::Scoped);
        hard.learn(p, h, 1, None).unwrap();
        soft.learn_distribution(p, h, [0., 1., 0.], None).unwrap();
        let before = soft.checkpoint();
        assert_eq!(hard.checkpoint(), before);
        for target in [
            [f32::NAN, 0., 1.],
            [f32::INFINITY, 0., 0.],
            [1.1, -0.1, 0.],
            [0.5, 0.2, 0.],
        ] {
            assert!(soft.learn_distribution(p, h, target, None).is_err());
            assert_eq!(soft.checkpoint(), before);
        }
        for _ in 0..30 {
            soft.learn_distribution(p, h, [0.65, 0.25, 0.10], None)
                .unwrap();
        }
        let [a, b, c] = soft.propose(p, h, None).unwrap().probabilities;
        assert!(a > b && b > c);
        assert!(a < 0.75 && c > 0.05);
    }

    #[test]
    fn council_feedback_is_bound_to_prediction_and_resumable() {
        let models = [
            Learner::new(Mode::Lexical),
            Learner::new(Mode::Ordered),
            Learner::new(Mode::Aligned),
        ];
        let refs = models.each_ref();
        let mut c = RelationCouncil::new(refs, true).unwrap();
        let first = c
            .predict("Alice sees Bob".into(), "Bob sees Alice".into())
            .unwrap();
        assert!(c.snapshot().is_err());
        assert!(c.feedback(first.ticket + 1, 1).is_err());
        assert!(c.predict("a".into(), "b".into()).is_err());
        c.feedback(first.ticket, 1).unwrap();
        assert!(c.feedback(first.ticket, 1).is_err());
        let snap = c.snapshot().unwrap();
        let mut r = RelationCouncil::restore(refs, true, &snap).unwrap();
        assert_eq!(r.snapshot().unwrap(), snap);
        assert!(RelationCouncil::restore(refs, false, &snap).is_err());
        assert_eq!(
            c.predict("A?".into(), "B?".into()).unwrap(),
            r.predict("A?".into(), "B?".into()).unwrap()
        );
    }
    #[test]
    fn aligned_distinguishes_permutation_and_preserves_format() {
        let feature = |a, b| features(a, b, Mode::Aligned, None).unwrap();
        let score = |v: &Features, i| v.iter().find(|(j, _)| *j == i).unwrap().1;
        let same = feature("alice sees bob", "alice sees bob");
        let swapped = feature("alice sees bob", "bob sees alice");
        assert_eq!(score(&same, 43), 0.0);
        assert_eq!(score(&swapped, 43), 1.0);
        assert_eq!(score(&swapped, 54), 1.0);
        let repeated = feature("alice sees alice", "alice alice sees");
        assert_eq!(score(&repeated, 41), 1.0 / 3.0);
        let mut l = Learner::new(Mode::Aligned);
        l.learn("alice sees bob", "bob sees alice", 1, None)
            .unwrap();
        let b = l.checkpoint();
        let r = Learner::restore(&b).unwrap();
        assert_eq!(r.mode(), Mode::Aligned);
        assert_eq!(r.checkpoint(), b);
    }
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
