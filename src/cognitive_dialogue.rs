//! Experimental native, evidence-grounded dialogue and heritable neural ranking.
//! Observations are data, not instructions; a citation is not a truth certificate.
use crate::{EpisodeData, EpisodeError, EpisodeStamp, EpisodeStore, EpisodeValue, FactKey};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeSet, path::Path};

const CONTEXT: &str = "axon/cognitive-dialogue-v1";
const D: usize = 14;
const Q: usize = 32;
const INPUT: usize = D + Q;
const MAX_NEURONS: usize = 64;
const MAX_DOCUMENTS: usize = 128;
const MAX_SENTENCES: usize = 4096;

fn words(s: &str) -> Vec<String> {
    s.split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
        .map(str::to_lowercase)
        .collect()
}
fn prefix(w: &str) -> Option<String> {
    let p: String = w.chars().take(5).collect();
    (p.chars().count() == 5).then_some(p)
}
fn pieces(s: &str) -> Vec<(usize, &str)> {
    let mut out = Vec::new();
    let mut start = 0;
    for (i, c) in s.char_indices() {
        let end = i + c.len_utf8();
        if matches!(c, '.' | '!' | '?' | ';' | '\n')
            && (c == '\n' || s[end..].chars().next().is_none_or(char::is_whitespace))
        {
            let raw = &s[start..end];
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                out.push((start + raw.len() - raw.trim_start().len(), trimmed));
            }
            start = end;
        }
    }
    let raw = &s[start..];
    let trimmed = raw.trim();
    if !trimmed.is_empty() {
        out.push((start + raw.len() - raw.trim_start().len(), trimmed));
    }
    out
}

#[derive(Clone)]
struct Query {
    words: Vec<String>,
    distinct: BTreeSet<String>,
    prefixes: BTreeSet<String>,
    cue: [f32; Q],
}
impl Query {
    fn new(s: &str) -> Self {
        let words = words(s);
        let distinct = words.iter().cloned().collect();
        let prefixes = words.iter().filter_map(|w| prefix(w)).collect();
        let mut cue = [0.; Q];
        for (i, w) in words.iter().take(3).enumerate() {
            cue[(crate::live_store::checksum(format!("{i}:{w}").as_bytes()) % Q as u64)
                as usize] += 1.;
        }
        let norm = cue.iter().map(|x| x * x).sum::<f32>().sqrt().max(1.);
        for x in &mut cue {
            *x /= norm;
        }
        Self {
            words,
            distinct,
            prefixes,
            cue,
        }
    }
    fn features(&self, s: &str, at: usize, count: usize) -> [f32; INPUT] {
        let w = words(s);
        let set: BTreeSet<_> = w.iter().cloned().collect();
        let n = w.len().max(1) as f32;
        let overlap = self.distinct.intersection(&set).count() as f32;
        let qn = self.distinct.len().max(1) as f32;
        let pairs: BTreeSet<_> = w.windows(2).map(|p| (&p[0], &p[1])).collect();
        let big = self
            .words
            .windows(2)
            .filter(|p| pairs.contains(&(&p[0], &p[1])))
            .count() as f32
            / self.words.len().saturating_sub(1).max(1) as f32;
        let pre: BTreeSet<_> = w.iter().filter_map(|v| prefix(v)).collect();
        let common = |v: &String| self.distinct.contains(v);
        let local = w
            .windows(8)
            .map(|v| v.iter().filter(|x| common(x)).count())
            .max()
            .unwrap_or_else(|| w.iter().filter(|x| common(x)).count()) as f32
            / 8.;
        let values = [
            1.,
            overlap / qn,
            overlap / (set.len().max(1) as f32),
            big,
            self.prefixes.intersection(&pre).count() as f32 / self.prefixes.len().max(1) as f32,
            (n / 60.).min(2.),
            at as f32 / count.saturating_sub(1).max(1) as f32,
            w.iter()
                .filter(|v| v.chars().any(|c| c.is_numeric()))
                .count() as f32
                / n,
            s.split_whitespace()
                .filter(|v| v.chars().next().is_some_and(char::is_uppercase))
                .count() as f32
                / n,
            w.iter().take(8).filter(|v| common(v)).count() as f32 / 8.,
            w.iter().rev().take(8).filter(|v| common(v)).count() as f32 / 8.,
            local,
            w.iter().filter(|v| common(v)).count() as f32 / n,
            overlap / (n.sqrt() * qn.sqrt()),
        ];
        let mut x = [0.; INPUT];
        x[..D].copy_from_slice(&values);
        x[D..].copy_from_slice(&self.cue);
        x
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Neuron {
    weights: Vec<f32>,
    bias: f32,
    output: f32,
}
const GATE_BINS: usize = 16_384;
const GATE_FEATURES: usize = 6;
#[derive(Clone, Debug, Serialize, Deserialize)]
struct DocumentGate {
    documents: u32,
    df: Vec<u16>,
    weights: [f32; GATE_FEATURES],
    threshold: f32,
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct GateReceipt {
    pub calibration: usize,
    pub associated_accepted: usize,
    pub swapped_rejected: usize,
}
impl DocumentGate {
    fn bin(w: &str) -> usize {
        (crate::live_store::checksum(w.as_bytes()) % GATE_BINS as u64) as usize
    }
    fn idf(&self, w: &str) -> f32 {
        (1. + self.documents as f32 / (1. + self.df[Self::bin(w)] as f32)).ln()
    }
    fn features(&self, q: &Query, text: &str) -> [f32; GATE_FEATURES] {
        let ws: BTreeSet<_> = words(text).into_iter().collect();
        let total = q.distinct.iter().map(|w| self.idf(w)).sum::<f32>().max(1.);
        let covered = q
            .distinct
            .intersection(&ws)
            .map(|w| self.idf(w))
            .sum::<f32>()
            / total;
        let rare: Vec<_> = q.distinct.iter().filter(|w| self.idf(w) > 2.).collect();
        let rare_overlap =
            rare.iter().filter(|w| ws.contains(**w)).count() as f32 / rare.len().max(1) as f32;
        let local = pieces(text)
            .into_iter()
            .map(|(_, s)| {
                let sw: BTreeSet<_> = words(s).into_iter().collect();
                q.distinct
                    .intersection(&sw)
                    .map(|w| self.idf(w))
                    .sum::<f32>()
                    / total
            })
            .fold(0., f32::max);
        [
            1.,
            covered,
            rare_overlap,
            local,
            q.distinct.intersection(&ws).count() as f32 / q.distinct.len().max(1) as f32,
            covered * local,
        ]
    }
    fn score(&self, q: &Query, text: &str) -> f32 {
        self.features(q, text)
            .iter()
            .zip(self.weights)
            .map(|(x, w)| x * w)
            .sum()
    }
    fn validate(&self) -> bool {
        self.documents > 0
            && self.documents <= 50_000
            && self.df.len() == GATE_BINS
            && self.df.iter().all(|&n| u32::from(n) <= self.documents)
            && self.threshold.is_finite()
            && self
                .weights
                .iter()
                .all(|w| w.is_finite() && w.abs() <= 100.)
    }
    fn fit(
        train: &[Experience],
        validation: &[Experience],
    ) -> Result<(Self, GateReceipt), &'static str> {
        if train.len() < 2
            || validation.len() < 2
            || train.len() > 50_000
            || validation.len() > 50_000
        {
            return Err("gate dataset budget");
        }
        let docs: Vec<_> = train.iter().map(|e| e.candidates.join(" ")).collect();
        let mut seen = BTreeSet::new();
        let mut gate = Self {
            documents: 0,
            df: vec![0; GATE_BINS],
            weights: [0.; GATE_FEATURES],
            threshold: 0.,
        };
        for d in &docs {
            if seen.insert(crate::live_store::checksum(d.as_bytes())) {
                gate.documents += 1;
                let bins: BTreeSet<_> = words(d).iter().map(|w| Self::bin(w)).collect();
                for b in bins {
                    gate.df[b] += 1;
                }
            }
        }
        let mut samples = Vec::new();
        for (i, e) in train.iter().enumerate().take(3000) {
            let q = Query::new(&e.question);
            let j = (i + docs.len() / 2) % docs.len();
            if docs[i] != docs[j] {
                samples.push((gate.features(&q, &docs[i]), 1.));
                samples.push((gate.features(&q, &docs[j]), 0.));
            }
        }
        if samples.is_empty() {
            return Err("gate requires distinct documents");
        }
        for _ in 0..400 {
            let mut grad = [0.; GATE_FEATURES];
            for (x, y) in &samples {
                let z = x.iter().zip(gate.weights).map(|(v, w)| v * w).sum::<f32>();
                let p = 1. / (1. + (-z.clamp(-30., 30.)).exp());
                for i in 0..GATE_FEATURES {
                    grad[i] += (p - y) * x[i];
                }
            }
            for (i, w) in gate.weights.iter_mut().enumerate() {
                *w -= 0.5 * (grad[i] / samples.len() as f32 + 0.0001 * *w);
            }
        }
        let docs: Vec<_> = validation.iter().map(|e| e.candidates.join(" ")).collect();
        let mut good = Vec::new();
        let mut bad = Vec::new();
        for (i, e) in validation.iter().enumerate() {
            let q = Query::new(&e.question);
            let j = (i + docs.len() / 2) % docs.len();
            if docs[i] != docs[j] {
                good.push(gate.score(&q, &docs[i]));
                bad.push(gate.score(&q, &docs[j]));
            }
        }
        if good.is_empty() {
            return Err("gate calibration requires distinct documents");
        }
        good.sort_by(f32::total_cmp);
        gate.threshold = good[good.len() / 10];
        let receipt = GateReceipt {
            calibration: good.len(),
            associated_accepted: good.iter().filter(|&&v| v >= gate.threshold).count(),
            swapped_rejected: bad.iter().filter(|&&v| v < gate.threshold).count(),
        };
        Ok((gate, receipt))
    }
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Policy {
    version: u32,
    linear: Vec<f32>,
    cross: Vec<f32>,
    neurons: Vec<Neuron>,
    #[serde(default)]
    gate: Option<DocumentGate>,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Experience {
    pub question: String,
    pub candidates: Vec<String>,
    pub relevant: Vec<usize>,
}
#[derive(Clone)]
pub struct Lesson {
    x: Vec<[f32; INPUT]>,
    relevant: Vec<bool>,
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Metrics {
    pub count: usize,
    pub correct: usize,
    pub mrr: f64,
}
#[derive(Clone, Debug, Serialize)]
pub struct EvolutionReceipt {
    pub accepted: bool,
    pub before: Metrics,
    pub after: Metrics,
    pub retention: Metrics,
    pub neurons: usize,
    pub candidates: usize,
}

fn next(seed: &mut u64) -> u64 {
    *seed ^= *seed << 13;
    *seed ^= *seed >> 7;
    *seed ^= *seed << 17;
    *seed
}
fn random(seed: &mut u64) -> f32 {
    ((next(seed) >> 40) as f32 / (1u32 << 24) as f32 - 0.5) * 0.2
}
impl Lesson {
    pub fn from_experience(e: &Experience) -> Result<Self, &'static str> {
        if e.candidates.len() < 2 || e.relevant.is_empty() || e.relevant.len() >= e.candidates.len()
        {
            return Err("training requires positive and negative evidence");
        }
        Self::for_evaluation(e)
    }
    pub fn for_evaluation(e: &Experience) -> Result<Self, &'static str> {
        if e.question.is_empty()
            || e.question.len() > 2048
            || e.candidates.is_empty()
            || e.candidates.len() > 128
            || e.candidates.iter().any(|s| s.is_empty() || s.len() > 16384)
            || e.relevant.iter().any(|&i| i >= e.candidates.len())
        {
            return Err("lesson budget or labels");
        }
        let q = Query::new(&e.question);
        let x = e
            .candidates
            .iter()
            .enumerate()
            .map(|(i, s)| q.features(s, i, e.candidates.len()))
            .collect();
        let relevant = (0..e.candidates.len())
            .map(|i| e.relevant.contains(&i))
            .collect();
        Ok(Self { x, relevant })
    }
}
impl Policy {
    pub fn new(neurons: usize, seed: u64) -> Result<Self, &'static str> {
        if !(1..=MAX_NEURONS).contains(&neurons) || seed == 0 {
            return Err("invalid genotype");
        }
        let mut p = Self {
            version: 1,
            linear: vec![0.; D],
            cross: vec![0.; D * Q],
            neurons: Vec::new(),
            gate: None,
        };
        // Stable lexical baseline; learning is a residual, not answer-specific logic.
        p.linear[1] = 3.;
        p.linear[3] = 1.;
        p.linear[4] = 1.;
        p.linear[11] = 1.;
        p.grow(neurons, seed)?;
        Ok(p)
    }
    pub fn neurons(&self) -> usize {
        self.neurons.len()
    }
    pub fn validate(&self) -> Result<(), &'static str> {
        if self.version != 1
            || self.linear.len() != D
            || self.cross.len() != D * Q
            || !(1..=MAX_NEURONS).contains(&self.neurons.len())
            || self.neurons.iter().any(|n| n.weights.len() != INPUT)
            || self.gate.as_ref().is_some_and(|g| !g.validate())
        {
            return Err("invalid policy shape");
        }
        if self
            .linear
            .iter()
            .chain(&self.cross)
            .chain(
                self.neurons
                    .iter()
                    .flat_map(|n| n.weights.iter().chain([&n.bias, &n.output])),
            )
            .any(|v| !v.is_finite() || v.abs() > 100.)
        {
            return Err("invalid policy values");
        }
        Ok(())
    }
    pub fn grow(&mut self, target: usize, mut seed: u64) -> Result<(), &'static str> {
        if target < self.neurons.len() || target > MAX_NEURONS || seed == 0 {
            return Err("growth budget");
        }
        while self.neurons.len() < target {
            self.neurons.push(Neuron {
                weights: (0..INPUT).map(|_| random(&mut seed)).collect(),
                bias: 0.,
                output: 0.,
            });
        }
        Ok(())
    }
    pub fn train_gate(
        &mut self,
        train: &[Experience],
        validation: &[Experience],
    ) -> Result<GateReceipt, &'static str> {
        let (gate, receipt) = DocumentGate::fit(train, validation)?;
        self.gate = Some(gate);
        Ok(receipt)
    }
    fn score(&self, x: &[f32; INPUT]) -> f32 {
        let mut z = self.linear.iter().zip(x).map(|(w, v)| w * v).sum::<f32>();
        for j in 0..Q {
            for i in 0..D {
                z += x[D + j] * x[i] * self.cross[j * D + i];
            }
        }
        for n in &self.neurons {
            z += (n.bias + n.weights.iter().zip(x).map(|(w, v)| w * v).sum::<f32>()).tanh()
                * n.output;
        }
        z
    }
    fn step(&mut self, l: &Lesson, lr: f32) {
        let scores: Vec<_> = l.x.iter().map(|x| self.score(x)).collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let exp: Vec<_> = scores.iter().map(|v| (v - max).exp()).collect();
        let sum = exp.iter().sum::<f32>();
        let gold = exp
            .iter()
            .zip(&l.relevant)
            .filter(|(_, y)| **y)
            .map(|(v, _)| v)
            .sum::<f32>()
            .max(1e-30);
        let mut lin = vec![0.; D];
        let mut cross = vec![0.; D * Q];
        let mut grad: Vec<_> = self
            .neurons
            .iter()
            .map(|_| (vec![0.; INPUT], 0., 0.))
            .collect();
        for ((x, v), y) in l.x.iter().zip(exp).zip(&l.relevant) {
            let d = v / sum - if *y { v / gold } else { 0. };
            for i in 0..D {
                lin[i] += d * x[i];
                for j in 0..Q {
                    cross[j * D + i] += d * x[i] * x[D + j];
                }
            }
            for (n, (weights, bias, out)) in self.neurons.iter().zip(&mut grad) {
                let h = (n.bias + n.weights.iter().zip(x).map(|(w, v)| w * v).sum::<f32>()).tanh();
                let k = d * n.output * (1. - h * h);
                for (w, v) in weights.iter_mut().zip(x) {
                    *w += k * v;
                }
                *bias += k;
                *out += d * h;
            }
        }
        let update = |p: &mut f32, g: f32| {
            *p = (*p - lr * (g.clamp(-4., 4.) + 1e-5 * *p)).clamp(-100., 100.)
        };
        for (p, g) in self.linear.iter_mut().zip(lin) {
            update(p, g);
        }
        for (p, g) in self.cross.iter_mut().zip(cross) {
            update(p, g);
        }
        for (n, (w, b, o)) in self.neurons.iter_mut().zip(grad) {
            for (p, g) in n.weights.iter_mut().zip(w) {
                update(p, g);
            }
            update(&mut n.bias, b);
            update(&mut n.output, o);
        }
    }
    pub fn evaluate(&self, lessons: &[Lesson]) -> Metrics {
        let mut correct = 0;
        let mut mrr = 0.;
        for l in lessons {
            let scores: Vec<_> = l.x.iter().map(|x| self.score(x)).collect();
            let mut order: Vec<_> = (0..l.x.len()).collect();
            order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
            if l.relevant[order[0]] {
                correct += 1;
            }
            if let Some(rank) = order.iter().position(|&i| l.relevant[i]) {
                mrr += 1. / (rank + 1) as f64;
            }
        }
        Metrics {
            count: lessons.len(),
            correct,
            mrr: mrr / lessons.len().max(1) as f64,
        }
    }
    /// Bounded selection. The caller supplies disjoint train/validation/retention experiences.
    pub fn evolve(
        &mut self,
        train: &[Lesson],
        validation: &[Lesson],
        retention: &[Lesson],
        mut seed: u64,
    ) -> Result<EvolutionReceipt, &'static str> {
        if train.is_empty()
            || validation.is_empty()
            || retention.is_empty()
            || train.len() > 50_000
            || seed == 0
            || train
                .iter()
                .any(|l| !l.relevant.iter().any(|v| *v) || l.relevant.iter().all(|v| *v))
        {
            return Err("evolution budget or missing contrasts");
        }
        self.validate()?;
        let before = self.evaluate(validation);
        let old = self.evaluate(retention);
        let mut best = before;
        let mut winner = None;
        let mut order: Vec<_> = (0..train.len()).collect();
        for i in (1..order.len()).rev() {
            let j = (next(&mut seed) % (i + 1) as u64) as usize;
            order.swap(i, j);
        }
        for (size, lr) in [
            (self.neurons(), 0.025),
            (self.neurons(), 0.008),
            ((self.neurons() * 2).min(MAX_NEURONS), 0.025),
        ] {
            let mut child = self.clone();
            child.grow(size, next(&mut seed).max(1))?;
            for _ in 0..3 {
                for &i in &order {
                    child.step(&train[i], lr);
                }
            }
            let val = child.evaluate(validation);
            let kept = child.evaluate(retention);
            if kept.mrr >= old.mrr - 0.015 && val.mrr > best.mrr + 0.0005 {
                best = val;
                winner = Some(child);
            }
        }
        let accepted = winner.is_some();
        if let Some(p) = winner {
            *self = p;
        }
        Ok(EvolutionReceipt {
            accepted,
            before,
            after: best,
            retention: self.evaluate(retention),
            neurons: self.neurons(),
            candidates: 3,
        })
    }
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct Evidence {
    pub source: String,
    pub document: String,
    pub episode: u64,
    pub start: usize,
    pub end: usize,
    pub text: String,
}
#[derive(Clone, Debug, Serialize, PartialEq)]
#[serde(tag = "status", rename_all = "kebab-case")]
pub enum Answer {
    Evidence { evidence: Evidence },
    Ambiguous { evidence: Vec<Evidence> },
    Abstain,
}

pub struct Dialogue {
    store: EpisodeStore,
    policy: Policy,
}
impl Dialogue {
    pub fn open(path: impl AsRef<Path>, policy: Policy) -> Result<Self, EpisodeError> {
        policy.validate().map_err(EpisodeError::Invalid)?;
        Ok(Self {
            store: EpisodeStore::open(path)?.0,
            policy,
        })
    }
    pub fn observe(
        &mut self,
        stamp: EpisodeStamp,
        document: &str,
        text: &str,
    ) -> Result<u64, EpisodeError> {
        if document.is_empty() || document.len() > 128 || text.is_empty() || text.len() > 4096 {
            return Err(EpisodeError::Invalid("document budget"));
        }
        Ok(self
            .store
            .observe(
                stamp,
                FactKey::new(document, "document", CONTEXT),
                EpisodeValue::Text(text.into()),
            )?
            .id)
    }
    fn document(&self, id: u64) -> Result<(), EpisodeError> {
        match self.store.episode(id)?.data() {
            EpisodeData::Fact { key, .. }
                if key.context == CONTEXT && key.predicate == "document" =>
            {
                Ok(())
            }
            _ => Err(EpisodeError::Invalid("not a dialogue document")),
        }
    }
    pub fn revise(
        &mut self,
        id: u64,
        source: &str,
        event: &str,
        text: &str,
    ) -> Result<u64, EpisodeError> {
        self.document(id)?;
        if text.is_empty() || text.len() > 4096 {
            return Err(EpisodeError::Invalid("document budget"));
        }
        Ok(self
            .store
            .revise(id, source, event, EpisodeValue::Text(text.into()))?
            .id)
    }
    pub fn retract(&mut self, id: u64, source: &str, event: &str) -> Result<u64, EpisodeError> {
        self.document(id)?;
        Ok(self.store.retract(id, source, event)?.id)
    }
    pub fn answer(&self, question: &str) -> Result<Answer, EpisodeError> {
        if question.is_empty() || question.len() > 2048 {
            return Err(EpisodeError::Invalid("question budget"));
        }
        let q = Query::new(question);
        if q.words.is_empty() {
            return Ok(Answer::Abstain);
        }
        let mut keys = BTreeSet::new();
        for e in self.store.episodes()? {
            if let EpisodeData::Fact { key, .. } = e.data()
                && key.context == CONTEXT
                && key.predicate == "document"
            {
                keys.insert(key.clone());
            }
        }
        if keys.len() > MAX_DOCUMENTS {
            return Err(EpisodeError::Limit("dialogue documents"));
        }
        let mut ranked = Vec::new();
        let mut work = 0;
        for key in keys {
            let belief = self.store.belief(&key, None, None)?;
            let conflicting = belief.status == crate::BeliefStatus::Conflict;
            for source in belief.evidence {
                let EpisodeValue::Text(text) = source.value else {
                    continue;
                };
                let parts = pieces(&text);
                work += parts.len();
                if work > MAX_SENTENCES {
                    return Err(EpisodeError::Limit("dialogue sentences"));
                }
                let doc_score = if let Some(g) = &self.policy.gate {
                    let v = g.score(&q, &text);
                    if v < g.threshold {
                        continue;
                    }
                    v
                } else {
                    0.
                };
                for (i, (at, s)) in parts.iter().enumerate() {
                    let x = q.features(s, i, parts.len());
                    if self.policy.gate.is_none() && (x[1] < 0.15 || x[1] + x[4] < 0.35) {
                        continue;
                    }
                    ranked.push((
                        doc_score,
                        self.policy.score(&x),
                        conflicting,
                        Evidence {
                            source: source.source.clone(),
                            document: key.subject.clone(),
                            episode: source.episode_id,
                            start: *at,
                            end: *at + s.len(),
                            text: (*s).into(),
                        },
                    ));
                }
            }
        }
        ranked.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then(b.1.total_cmp(&a.1))
                .then(a.3.episode.cmp(&b.3.episode))
        });
        let Some((_, _, conflict, best)) = ranked.first() else {
            return Ok(Answer::Abstain);
        };
        if *conflict {
            let evidence = ranked
                .iter()
                .filter(|(_, _, _, e)| e.document == best.document)
                .map(|(_, _, _, e)| e.clone())
                .take(8)
                .collect();
            return Ok(Answer::Ambiguous { evidence });
        }
        Ok(Answer::Evidence {
            evidence: best.clone(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn birth_preserves_scores_and_revision_survives_restart() {
        let mut p = Policy::new(2, 42).unwrap();
        let x = Query::new("Qual código da estação Aurora?").features(
            "O código da estação Aurora é 120.",
            0,
            1,
        );
        let old = p.score(&x);
        p.grow(4, 43).unwrap();
        assert_eq!(old, p.score(&x));
        let dir = std::env::temp_dir().join(format!(
            "axon-dialogue-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&dir).unwrap();
        let path = dir.join("memory.axep");
        let id;
        {
            let mut m = Dialogue::open(&path, p.clone()).unwrap();
            let a = m
                .observe(
                    EpisodeStamp::new("sensor", "1", 1),
                    "aurora",
                    "O código da estação Aurora é 120.",
                )
                .unwrap();
            id = m
                .revise(a, "sensor", "2", "O código da estação Aurora é 720.")
                .unwrap();
            assert!(m.revise(id, "other", "3", "bad").is_err());
        }
        {
            let mut m = Dialogue::open(&path, p).unwrap();
            let a = m.answer("Qual código da estação Aurora?").unwrap();
            assert!(
                matches!(a,Answer::Evidence{evidence} if evidence.episode==id&&evidence.text.contains("720"))
            );
            m.retract(id, "sensor", "4").unwrap();
            assert_eq!(
                m.answer("Qual código da estação Aurora?").unwrap(),
                Answer::Abstain
            );
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn learning_contract_and_policy_validation() {
        let e = Experience {
            question: "Qual código da estação?".into(),
            candidates: vec!["O código da estação é 123.".into(), "O céu é azul.".into()],
            relevant: vec![0],
        };
        let l = Lesson::from_experience(&e).unwrap();
        let mut p = Policy::new(2, 1).unwrap();
        let r = p
            .evolve(
                std::slice::from_ref(&l),
                std::slice::from_ref(&l),
                std::slice::from_ref(&l),
                2,
            )
            .unwrap();
        assert!(r.after.mrr >= r.before.mrr);
        p.validate().unwrap();
        let mut b = p.clone();
        b.linear.clear();
        assert!(b.validate().is_err());
    }
}
