//! Acquired extractive response proposals. A returned span is an observation,
//! not a verified answer. No token generator or foreign model is executed.
use crate::cognitive_hierarchy::Failure;
use std::collections::{BTreeMap, BTreeSet};
const BINS: usize = 32768;
const MAX_TOKENS: usize = 1024;
const MAX_SPAN: usize = 12;
const MAX_EXTENDED_SPAN: usize = 48;
const MAX_EXTENDED_BOUNDARIES: usize = 2;

struct Token {
    start: usize,
    end: usize,
    word: String,
    shape: &'static str,
}
fn tokens(text: &str) -> Vec<Token> {
    let mut result = Vec::new();
    let mut start = None;
    for (i, c) in text
        .char_indices()
        .chain(std::iter::once((text.len(), ' ')))
    {
        if c.is_alphanumeric() {
            start.get_or_insert(i);
        } else if let Some(s) = start.take() {
            let raw = &text[s..i];
            let shape = if raw.chars().any(char::is_numeric) {
                "number"
            } else if raw.chars().next().is_some_and(char::is_uppercase) {
                "capital"
            } else {
                "word"
            };
            result.push(Token {
                start: s,
                end: i,
                word: raw.to_lowercase(),
                shape,
            });
        }
    }
    result
}
fn hash(parts: &[&str]) -> usize {
    let mut h = 14695981039346656037u64;
    for p in parts {
        for b in p.bytes().chain(std::iter::once(255)) {
            h = (h ^ u64::from(b)).wrapping_mul(1099511628211);
        }
    }
    h as usize % BINS
}
type Features = Vec<usize>;
struct Input {
    tokens: Vec<Token>,
    start: Vec<Features>,
    end: Vec<Features>,
    length: Vec<Features>,
    boundaries: Vec<Features>,
    null: Features,
    segments: Option<Vec<usize>>,
}
// V2 uses local context evidence rather than treating all tokens in a
// passage as equally plausible answers. No answer labels enter this step.
fn local_context(
    ts: &[Token],
    q: &[Token],
    h: &[Token],
    text: &str,
) -> (Vec<usize>, Vec<[usize; 5]>) {
    const STOP: &str = "a an the of in on at to for from with and or but is are was were be been being it its he his she her they their them we you your i my me this that these those who what when where why how which did does do had has have can could would should will as by";
    let salient = |s: &str| !STOP.split_whitespace().any(|v| v == s);
    let query: BTreeSet<_> = q
        .iter()
        .filter(|t| salient(&t.word))
        .map(|t| t.word.as_str())
        .collect();
    let history: BTreeSet<_> = h
        .iter()
        .filter(|t| salient(&t.word))
        .map(|t| t.word.as_str())
        .collect();
    let mut counts = BTreeMap::new();
    for t in ts {
        *counts.entry(t.word.as_str()).or_insert(0usize) += 1;
    }
    let mut groups = vec![0; ts.len()];
    let mut group = 0;
    for i in 1..ts.len() {
        if text[ts[i - 1].end..ts[i].start]
            .chars()
            .any(|c| matches!(c, '.' | '!' | '?' | '\n'))
        {
            group += 1;
        }
        groups[i] = group;
    }
    let mut hits = vec![BTreeSet::new(); group + 1];
    let mut past = vec![BTreeSet::new(); group + 1];
    for (i, t) in ts.iter().enumerate() {
        let w = t.word.as_str();
        if query.contains(w) {
            hits[groups[i]].insert(w);
        }
        if history.contains(w) {
            past[groups[i]].insert(w);
        }
    }
    let score: Vec<usize> = hits
        .iter()
        .map(|s| {
            s.iter()
                .map(|w| match counts[w] {
                    1 => 4,
                    2..=3 => 3,
                    4..=7 => 2,
                    _ => 1,
                })
                .sum()
        })
        .collect();
    let max = score.iter().copied().max().unwrap_or(0);
    let mut ranks = score.clone();
    ranks.sort_unstable_by(|a, b| b.cmp(a));
    ranks.dedup();
    let mut left = vec![usize::MAX; ts.len()];
    let mut right = left.clone();
    let mut last = None;
    for i in 0..ts.len() {
        if query.contains(ts[i].word.as_str()) {
            last = Some(i);
        }
        if let Some(j) = last
            && groups[i] == groups[j]
        {
            left[i] = i - j;
        }
    }
    last = None;
    for i in (0..ts.len()).rev() {
        if query.contains(ts[i].word.as_str()) {
            last = Some(i);
        }
        if let Some(j) = last
            && groups[i] == groups[j]
        {
            right[i] = j - i;
        }
    }
    let bin = |d: usize| match d {
        0 => 0,
        1 => 1,
        2..=3 => 2,
        4..=7 => 3,
        8..=15 => 4,
        _ => 5,
    };
    let features = (0..ts.len())
        .map(|i| {
            let g = groups[i];
            [
                ranks
                    .iter()
                    .position(|&s| s == score[g])
                    .unwrap_or(0)
                    .min(5),
                (score[g] * 8).checked_div(max).unwrap_or(0),
                bin(left[i]),
                bin(right[i]),
                past[g].len().min(5),
            ]
        })
        .collect();
    (groups, features)
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ReaderVersion {
    Lexical,
    Contextual,
    Anchored,
    Extended,
}

fn stem(word: &str) -> &str {
    for suffix in ["ing", "ed", "es", "s"] {
        if let Some(base) = word.strip_suffix(suffix)
            && base.len() >= 4
            && base.is_ascii()
        {
            return base;
        }
    }
    word
}

impl Input {
    fn build(
        question: &str,
        history: &str,
        text: &str,
        version: ReaderVersion,
    ) -> Result<Self, Failure> {
        if question.len() > 8192 || history.len() > 8192 || text.len() > 32768 {
            return Err(Failure::Budget);
        }
        let ts = tokens(text);
        let q = tokens(question);
        let h = tokens(history);
        if ts.len() > MAX_TOKENS || q.len() > 128 || h.len() > 128 {
            return Err(Failure::Budget);
        }
        if q.is_empty() {
            return Err(Failure::Invalid);
        }
        let cue = q[0].word.as_str();
        let cue2 = q.get(1).map_or("", |t| t.word.as_str());
        let qs: BTreeSet<_> = q.iter().map(|t| t.word.as_str()).collect();
        let hs: BTreeSet<_> = h.iter().map(|t| t.word.as_str()).collect();
        let n = ts.len();
        let local = (version != ReaderVersion::Lexical).then(|| local_context(&ts, &q, &h, text));
        let extended = version == ReaderVersion::Extended;
        let anchors =
            matches!(version, ReaderVersion::Anchored | ReaderVersion::Extended).then(|| {
                let terms: BTreeSet<_> = q
                    .iter()
                    .filter(|t| t.word.len() >= 4)
                    .map(|t| stem(&t.word))
                    .collect();
                ts.iter()
                    .map(|t| terms.contains(stem(&t.word)))
                    .collect::<Vec<_>>()
            });
        let matches: Vec<_> = ts.iter().map(|t| qs.contains(t.word.as_str())).collect();
        let history_matches: Vec<_> = ts.iter().map(|t| hs.contains(t.word.as_str())).collect();
        let mut start = Vec::with_capacity(n);
        let mut end = Vec::with_capacity(n);
        for (i, t) in ts.iter().enumerate() {
            let prev = i.checked_sub(1).map_or("", |j| ts[j].word.as_str());
            let next = ts.get(i + 1).map_or("", |t| t.word.as_str());
            let left = matches[i.saturating_sub(6)..i]
                .iter()
                .filter(|&&x| x)
                .count();
            let right = matches[i + 1..(i + 7).min(n)]
                .iter()
                .filter(|&&x| x)
                .count();
            let nearby = history_matches[i.saturating_sub(6)..(i + 7).min(n)]
                .iter()
                .filter(|&&x| x)
                .count();
            let position = (i * 8 / n.max(1)).to_string();
            let left = left.to_string();
            let right = right.to_string();
            let nearby = nearby.to_string();
            let matched = if matches[i] { "match" } else { "new" };
            let before = if i > 0 && matches[i - 1] {
                "match"
            } else {
                "new"
            };
            let after = if i + 1 < n && matches[i + 1] {
                "match"
            } else {
                "new"
            };
            for (side, features) in [("s", &mut start), ("e", &mut end)] {
                let mut f = vec![
                    hash(&[side, "bias"]),
                    hash(&[side, "word", &t.word]),
                    hash(&[side, "prev", prev]),
                    hash(&[side, "next", next]),
                    hash(&[side, "shape", t.shape]),
                    hash(&[side, cue, "shape", t.shape]),
                    hash(&[side, cue, "word", &t.word]),
                    hash(&[side, cue, "prev", prev]),
                    hash(&[side, cue, "next", next]),
                    hash(&[side, cue, cue2, "shape", t.shape]),
                    hash(&[side, "pos", &position]),
                    hash(&[side, cue, "pos", &position]),
                    hash(&[side, "overlap", matched]),
                    hash(&[side, cue, "overlap", matched]),
                    hash(&[side, cue, "before", before]),
                    hash(&[side, cue, "after", after]),
                    hash(&[side, "left", &left]),
                    hash(&[side, "right", &right]),
                    hash(&[side, cue, "left", &left]),
                    hash(&[side, cue, "right", &right]),
                ];
                if !h.is_empty() {
                    f.push(hash(&[side, "history", &nearby]));
                    f.push(hash(&[side, cue, "history", &nearby]));
                }
                if let Some((_, rows)) = &local {
                    for (key, v) in [
                        "segment-rank",
                        "segment-match",
                        "left-anchor",
                        "right-anchor",
                        "history-segment",
                    ]
                    .into_iter()
                    .zip(rows[i])
                    {
                        let value = v.to_string();
                        f.push(hash(&[side, key, &value]));
                        f.push(hash(&[side, cue, key, &value]));
                    }
                }
                if let (Some(anchors), Some((groups, _))) = (&anchors, &local) {
                    let g = groups[i];
                    let bounded = |j: usize| groups[j] == g && anchors[j];
                    let hit_left = (i.saturating_sub(8)..i).rev().find(|&j| bounded(j));
                    let hit_right = (i + 1..(i + 9).min(n)).find(|&j| bounded(j));
                    let distance = |j: Option<usize>| match j.map(|j| i.abs_diff(j)) {
                        Some(1) => "adjacent",
                        Some(2..=4) => "near",
                        Some(_) => "far",
                        None => "none",
                    };
                    let word = stem(&t.word);
                    let boundary = if side == "s" {
                        i == 0 || groups[i - 1] != g
                    } else {
                        i + 1 == n || groups[i + 1] != g
                    };
                    let is_anchor = if anchors[i] { "anchor" } else { "novel" };
                    f.extend([
                        hash(&[side, cue, "stem", word]),
                        hash(&[side, cue, "stem-prev", stem(prev)]),
                        hash(&[side, cue, "stem-next", stem(next)]),
                        hash(&[side, cue, "anchor", is_anchor, t.shape]),
                        hash(&[
                            side,
                            cue,
                            "anchor-distances",
                            distance(hit_left),
                            distance(hit_right),
                        ]),
                        hash(&[
                            side,
                            cue,
                            "segment-edge",
                            if boundary { "edge" } else { "inside" },
                            t.shape,
                        ]),
                    ]);
                }
                features.push(f);
            }
        }
        let max_span = if extended {
            MAX_EXTENDED_SPAN
        } else {
            MAX_SPAN
        };
        let length = (1..=max_span)
            .map(|n| {
                let k = n.to_string();
                let mut f = vec![
                    hash(&["length", &k]),
                    hash(&["length", cue, &k]),
                    hash(&["length", cue, cue2, &k]),
                ];
                if extended {
                    let bucket = n.ilog2().to_string();
                    f.extend([
                        hash(&["span-length-bucket", &bucket]),
                        hash(&["span-length-bucket", cue, &bucket]),
                    ]);
                }
                f
            })
            .collect();
        let boundaries = if extended {
            (0..=MAX_EXTENDED_BOUNDARIES)
                .map(|n| {
                    let n = n.to_string();
                    vec![
                        hash(&["span-boundaries", &n]),
                        hash(&["span-boundaries", cue, &n]),
                    ]
                })
                .collect()
        } else {
            vec![Vec::new()]
        };
        let coverage = qs
            .iter()
            .filter(|&&w| ts.iter().any(|t| t.word == w))
            .count()
            * 8
            / qs.len().max(1);
        let null = vec![
            hash(&["null", "bias"]),
            hash(&["null", cue]),
            hash(&["null", cue, cue2]),
            hash(&["null", "coverage", &coverage.to_string()]),
            hash(&["null", cue, &coverage.to_string()]),
        ];
        Ok(Self {
            tokens: ts,
            start,
            end,
            length,
            boundaries,
            null,
            segments: local.map(|(groups, _)| groups),
        })
    }
    fn crossings(&self, i: usize, j: usize) -> usize {
        self.segments.as_ref().map_or(0, |v| v[j] - v[i])
    }
    fn features(&self, span: Option<(usize, usize)>) -> Vec<usize> {
        if let Some((i, j)) = span {
            self.start[i]
                .iter()
                .chain(&self.end[j])
                .chain(&self.length[j - i])
                .chain(&self.boundaries[self.crossings(i, j)])
                .copied()
                .collect()
        } else {
            self.null.clone()
        }
    }
}

#[derive(serde::Serialize, Debug, PartialEq, Eq)]
pub struct Proposal {
    pub start: usize,
    pub end: usize,
    pub text: String,
    pub margin: i32,
}
pub struct Reader {
    weights: Vec<i32>,
    version: ReaderVersion,
}
/// Lazy exact accumulation of post-update weights. Only touched parameters
/// need bookkeeping; inference uses the existing Reader representation.
pub struct ReaderAverage {
    steps: u64,
    totals: Vec<i64>,
    last: Vec<u64>,
}
impl Default for ReaderAverage {
    fn default() -> Self {
        Self {
            steps: 0,
            totals: vec![0; BINS],
            last: vec![0; BINS],
        }
    }
}
impl ReaderAverage {
    fn touch(&mut self, i: usize, w: i32) {
        self.totals[i] += (self.steps - self.last[i]) as i64 * i64::from(w);
        self.last[i] = self.steps;
    }
    pub fn finish(&self, reader: &Reader) -> Result<Reader, Failure> {
        if self.steps == 0 {
            return Err(Failure::Invalid);
        }
        let weights = reader
            .weights
            .iter()
            .enumerate()
            .map(|(i, &w)| {
                let sum = self.totals[i] + (self.steps - self.last[i]) as i64 * i64::from(w);
                ((sum * 16) as f64 / self.steps as f64)
                    .round()
                    .clamp(-100000., 100000.) as i32
            })
            .collect();
        Ok(Reader {
            weights,
            version: reader.version,
        })
    }
}
impl Default for Reader {
    fn default() -> Self {
        Self {
            weights: vec![0; BINS],
            version: ReaderVersion::Lexical,
        }
    }
}
impl Reader {
    pub fn contextual() -> Self {
        Self {
            version: ReaderVersion::Contextual,
            ..Self::default()
        }
    }
    pub fn anchored() -> Self {
        Self {
            version: ReaderVersion::Anchored,
            ..Self::default()
        }
    }
    pub fn extended() -> Self {
        Self {
            version: ReaderVersion::Extended,
            ..Self::default()
        }
    }
    fn sum(&self, f: &[usize]) -> i32 {
        f.iter().map(|&i| self.weights[i]).sum()
    }
    fn best(&self, input: &Input) -> (Option<(usize, usize)>, i32) {
        let start: Vec<_> = input.start.iter().map(|f| self.sum(f)).collect();
        let end: Vec<_> = input.end.iter().map(|f| self.sum(f)).collect();
        let length: Vec<_> = input.length.iter().map(|f| self.sum(f)).collect();
        let boundaries: Vec<_> = input.boundaries.iter().map(|f| self.sum(f)).collect();
        let mut best = (None, i32::MIN);
        let null = self.sum(&input.null);
        for (i, &s) in start.iter().enumerate() {
            for (j, &e) in end.iter().enumerate().skip(i).take(length.len()) {
                let Some(&boundary) = boundaries.get(input.crossings(i, j)) else {
                    break;
                };
                let score = s + e + length[j - i] + boundary;
                if score > best.1 {
                    best = (Some((i, j)), score);
                }
            }
        }
        if best.0.is_none() {
            (None, i32::MIN)
        } else {
            (best.0, best.1 - null)
        }
    }
    /// Learn only an exact observed span or an explicitly supervised refusal.
    /// Non-extractive answer labels are unsupported, never converted to facts.
    pub fn learn(
        &mut self,
        question: &str,
        history: &str,
        text: &str,
        answer: Option<&str>,
    ) -> Result<bool, Failure> {
        self.learn_inner(question, history, text, answer, None)
    }
    pub fn learn_averaged(
        &mut self,
        question: &str,
        history: &str,
        text: &str,
        answer: Option<&str>,
        average: &mut ReaderAverage,
    ) -> Result<bool, Failure> {
        if average.steps >= 10_000_000 {
            return Err(Failure::Budget);
        }
        self.learn_inner(question, history, text, answer, Some(average))
    }
    fn learn_inner(
        &mut self,
        question: &str,
        history: &str,
        text: &str,
        answer: Option<&str>,
        mut average: Option<&mut ReaderAverage>,
    ) -> Result<bool, Failure> {
        let input = Input::build(question, history, text, self.version)?;
        let gold = if let Some(answer) = answer {
            let a = tokens(answer);
            if a.is_empty() || a.len() > input.length.len() {
                return Ok(false);
            }
            let Some(i) = input
                .tokens
                .windows(a.len())
                .enumerate()
                .filter(|(i, w)| {
                    w.iter().zip(&a).all(|(x, y)| x.word == y.word)
                        && input.crossings(*i, *i + a.len() - 1) < input.boundaries.len()
                })
                .map(|(i, _)| i)
                .max_by_key(|&i| {
                    if self.version != ReaderVersion::Lexical {
                        (
                            self.sum(&input.start[i]) + self.sum(&input.end[i + a.len() - 1]),
                            std::cmp::Reverse(i),
                        )
                    } else {
                        (0, std::cmp::Reverse(i))
                    }
                })
            else {
                return Ok(false);
            };
            Some((i, i + a.len() - 1))
        } else {
            None
        };
        let (pred, margin) = self.best(&input);
        let pred = if margin > 0 { pred } else { None };
        let same = match (gold, pred) {
            (Some((i, j)), Some((a, b))) => input.tokens[i..=j]
                .iter()
                .map(|t| &t.word)
                .eq(input.tokens[a..=b].iter().map(|t| &t.word)),
            (None, None) => true,
            _ => false,
        };
        if !same {
            for (span, delta) in [(gold, 1), (pred, -1)] {
                for i in input.features(span) {
                    if let Some(a) = average.as_deref_mut() {
                        a.touch(i, self.weights[i]);
                    }
                    self.weights[i] = (self.weights[i] + delta).clamp(-100_000, 100_000);
                }
            }
        }
        if let Some(a) = average {
            a.steps += 1;
        }
        Ok(true)
    }
    /// Expose the best span and its score relative to refusal. The caller
    /// selects a threshold calibrated on separate experiences.
    pub fn propose(
        &self,
        question: &str,
        history: &str,
        text: &str,
    ) -> Result<Option<Proposal>, Failure> {
        let input = Input::build(question, history, text, self.version)?;
        let (span, margin) = self.best(&input);
        Ok(span.map(|(i, j)| {
            let start = input.tokens[i].start;
            let end = input.tokens[j].end;
            Proposal {
                start,
                end,
                text: text[start..end].to_owned(),
                margin,
            }
        }))
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut b = match self.version {
            ReaderVersion::Lexical => b"AXSR0001",
            ReaderVersion::Contextual => b"AXSR0002",
            ReaderVersion::Anchored => b"AXSR0003",
            ReaderVersion::Extended => b"AXSR0004",
        }
        .to_vec();
        for &v in &self.weights {
            b.extend(v.to_le_bytes());
        }
        b
    }
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() != 8 + 4 * BINS {
            return Err(Failure::Invalid);
        }
        let version = match &b[..8] {
            b"AXSR0001" => ReaderVersion::Lexical,
            b"AXSR0002" => ReaderVersion::Contextual,
            b"AXSR0003" => ReaderVersion::Anchored,
            b"AXSR0004" => ReaderVersion::Extended,
            _ => return Err(Failure::Invalid),
        };
        let weights: Vec<_> = b[8..]
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&v| i32::from_le_bytes(v))
            .collect();
        if weights.iter().any(|&v| !(-100_000..=100_000).contains(&v)) {
            return Err(Failure::Invalid);
        }
        Ok(Self { weights, version })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn averaged_reader_matches_dense_accumulation() {
        let mut r = Reader::anchored();
        let mut a = ReaderAverage::default();
        let mut sum = vec![0i64; BINS];
        for answer in [Some("blue"), Some("red"), None, Some("blue"), Some("blue")] {
            assert!(
                r.learn_averaged(
                    "What is the color?",
                    "",
                    "The color is blue. The car is red.",
                    answer,
                    &mut a
                )
                .unwrap()
            );
            for (v, w) in sum.iter_mut().zip(&r.weights) {
                *v += i64::from(*w);
            }
        }
        let avg = a.finish(&r).unwrap();
        assert_eq!(
            avg.weights,
            sum.iter()
                .map(|x| (*x as f64 * 16. / 5.).round() as i32)
                .collect::<Vec<_>>()
        );
        assert!(Reader::restore(&avg.checkpoint()).is_ok());
    }
    #[test]
    fn extended_spans_cross_sentences_and_roundtrip() {
        let q = "What happened after unloading?";
        let answer = "A caixa chegou. Depois a equipe encontrou uma etiqueta azul sob a alça";
        let text = format!("Antes disso fez frio. {answer}. Nada mais aconteceu.");
        assert!(
            !Reader::anchored()
                .learn(q, "", &text, Some(answer))
                .unwrap()
        );
        let mut reader = Reader::extended();
        for _ in 0..40 {
            assert!(reader.learn(q, "", &text, Some(answer)).unwrap());
        }
        let artifact = reader.checkpoint();
        assert!(artifact.starts_with(b"AXSR0004"));
        let restored = Reader::restore(&artifact).unwrap();
        let proposal = restored.propose(q, "", &text).unwrap().unwrap();
        assert_eq!(proposal.text, answer);
        assert_eq!(&text[proposal.start..proposal.end], answer);
    }
    #[test]
    fn contextual_reader_respects_sentence_boundaries() {
        let mut r = Reader::contextual();
        let text = "Blue sky. The station code is 720.";
        assert!(
            !r.learn("What is the station code?", "", text, Some("sky The"))
                .unwrap()
        );
        for _ in 0..8 {
            r.learn("What is the station code?", "", text, Some("720"))
                .unwrap();
        }
        let p = r
            .propose("What is the station code?", "", text)
            .unwrap()
            .unwrap();
        assert_eq!(p.text, "720");
        let b = r.checkpoint();
        assert!(b.starts_with(b"AXSR0002"));
        assert_eq!(
            Reader::restore(&b)
                .unwrap()
                .propose("What is the station code?", "", text)
                .unwrap(),
            Some(p)
        );
    }
    #[test]
    fn exact_span_and_checkpoint() {
        let mut r = Reader::default();
        let q = "What is the code?";
        let text = "The code is 720. The sky is blue.";
        for _ in 0..8 {
            assert!(r.learn(q, "", text, Some("720")).unwrap());
        }
        let p = r.propose(q, "", text).unwrap().unwrap();
        assert_eq!(p.text, "720");
        assert_eq!(&text[p.start..p.end], p.text);
        assert!(p.margin > 0);
        let b = r.checkpoint();
        assert_eq!(
            Reader::restore(&b).unwrap().propose(q, "", text).unwrap(),
            Some(p)
        );
        assert!(Reader::restore(&b[..b.len() - 1]).is_err());
        assert!(!r.learn(q, "", text, Some("absent")).unwrap());
    }
}
