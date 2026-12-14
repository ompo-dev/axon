//! Durable raw observations with a rebuilt, multi-scale evidence index.
//! Retrieval only: no claim that retrieved passages are verified answers.
use crate::{cognitive_hierarchy::Failure, cognitive_relational_tissue::Tissue};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
const MAX_TURNS: usize = 4096;
const MAX_BYTES: usize = 8 * 1024 * 1024;
const K: usize = 2048;
const STOP: &str = "a an the is was were are be been being of to in on at for from by with and or but as it this that these those i me my you your he him his she her they them their we our us do does did have has had can could would should will what which when where who how why about am s t";

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub id: String,
    pub session: u32,
    pub speaker: String,
    pub text: String,
    pub date: String,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DialogueMemory {
    version: u32,
    turns: Vec<Turn>,
}
impl Default for DialogueMemory {
    fn default() -> Self {
        Self {
            version: 1,
            turns: Vec::new(),
        }
    }
}
fn field(s: &str, max: usize) -> bool {
    !s.is_empty()
        && s.len() <= max
        && !s
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n'))
}
fn valid_turn(t: &Turn) -> bool {
    field(&t.id, 128)
        && !t.id.chars().any(char::is_whitespace)
        && t.session > 0
        && field(&t.speaker, 256)
        && t.text.len() <= 32768
        && !t
            .text
            .chars()
            .any(|c| c.is_control() && !matches!(c, '\t' | '\r' | '\n'))
        && field(&t.date, 256)
}
impl DialogueMemory {
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > MAX_BYTES {
            return Err(Failure::Budget);
        }
        let m: Self = serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        m.validate()?;
        Ok(m)
    }
    fn validate(&self) -> Result<(), Failure> {
        if self.version != 1 || self.turns.len() > MAX_TURNS {
            return Err(Failure::Invalid);
        }
        let mut ids = BTreeSet::new();
        let mut last = 0;
        let mut size = 0usize;
        for t in &self.turns {
            if !valid_turn(t) || t.session < last || !ids.insert(&t.id) {
                return Err(Failure::Invalid);
            }
            last = t.session;
            size += t.id.len() + t.speaker.len() + t.text.len() + t.date.len();
        }
        if size > MAX_BYTES / 2 {
            return Err(Failure::Budget);
        }
        Ok(())
    }
    pub fn snapshot(&self) -> Result<Vec<u8>, Failure> {
        self.validate()?;
        let b = serde_json::to_vec(self).map_err(|_| Failure::Invalid)?;
        if b.len() > MAX_BYTES {
            return Err(Failure::Budget);
        }
        Ok(b)
    }
    pub fn observe(&mut self, turn: Turn) -> Result<(), Failure> {
        if self.turns.len() >= MAX_TURNS {
            return Err(Failure::Budget);
        }
        self.turns.push(turn);
        if let Err(e) = self.validate() {
            self.turns.pop();
            return Err(e);
        }
        Ok(())
    }
    pub fn revise(&mut self, id: &str, text: String) -> Result<(), Failure> {
        let i = self
            .turns
            .iter()
            .position(|t| t.id == id)
            .ok_or(Failure::Invalid)?;
        let old = std::mem::replace(&mut self.turns[i].text, text);
        if let Err(e) = self.validate() {
            self.turns[i].text = old;
            return Err(e);
        }
        Ok(())
    }
    pub fn retract(&mut self, id: &str) -> bool {
        let Some(i) = self.turns.iter().position(|t| t.id == id) else {
            return false;
        };
        self.turns.remove(i);
        true
    }
    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }
}
type Counts = BTreeMap<String, u32>;
fn count(s: &str) -> Counts {
    let lower = s.to_lowercase().replace('ß', "ss");
    let mut out = Counts::new();
    for w in lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty() && !STOP.split_whitespace().any(|s| s == *w))
    {
        *out.entry(w.to_owned()).or_default() += 1;
    }
    out
}
fn chars(c: &Counts) -> Counts {
    let mut out = Counts::new();
    for word in c.keys() {
        let s: Vec<_> = std::iter::once('^')
            .chain(word.chars())
            .chain(std::iter::once('$'))
            .collect();
        for n in [3, 4] {
            for p in s.windows(n) {
                *out.entry(p.iter().collect()).or_default() += 1;
            }
        }
    }
    out
}
fn merge(a: &mut Counts, b: &Counts) {
    for (k, v) in b {
        *a.entry(k.clone()).or_default() += v;
    }
}
struct Lexical {
    n: usize,
    postings: BTreeMap<String, Vec<(usize, f32)>>,
}
impl Lexical {
    fn build(rows: &[Counts]) -> Self {
        let n = rows.len();
        let len: Vec<_> = rows
            .iter()
            .map(|r| r.values().sum::<u32>() as f32)
            .collect();
        let mean = (len.iter().sum::<f32>() / (n.max(1) as f32)).max(1.);
        let mut postings: BTreeMap<String, Vec<(usize, f32)>> = BTreeMap::new();
        for (i, row) in rows.iter().enumerate() {
            let den = 1.2 * (0.25 + 0.75 * len[i] / mean);
            for (w, &f) in row {
                let f = f as f32;
                postings
                    .entry(w.clone())
                    .or_default()
                    .push((i, 2.2 * f / (f + den)));
            }
        }
        for p in postings.values_mut() {
            let df = p.len() as f32;
            let idf = ((n as f32 - df + 0.5) / (df + 0.5)).ln_1p();
            for (_, v) in p {
                *v *= idf;
            }
        }
        Self { n, postings }
    }
    fn score(&self, q: &Counts) -> Vec<f32> {
        let mut s = vec![0.; self.n];
        for w in q.keys() {
            if let Some(p) = self.postings.get(w) {
                for &(i, v) in p {
                    s[i] += v;
                }
            }
        }
        scale(&mut s);
        s
    }
}
fn scale(s: &mut [f32]) {
    let max = s.iter().copied().fold(0., f32::max);
    if max > 1e-8 {
        for v in s {
            *v /= max;
        }
    }
}
fn landmarks(t: &Tissue, row: &Counts) -> BTreeMap<usize, f32> {
    let mut a = BTreeMap::new();
    for (w, &n) in row {
        if let Some(v) = t.memberships(w) {
            for &j in v {
                *a.entry(j as usize).or_default() += n.min(2) as f32;
            }
        }
    }
    a
}
struct Semantic {
    n: usize,
    idf: Vec<f32>,
    postings: Vec<Vec<(usize, f32)>>,
}
impl Semantic {
    fn build(t: &Tissue, rows: &[Counts]) -> Self {
        let n = rows.len();
        let counts: Vec<_> = rows.iter().map(|r| landmarks(t, r)).collect();
        let mut df = vec![0usize; K];
        for row in &counts {
            for &i in row.keys() {
                df[i] += 1;
            }
        }
        let idf: Vec<_> = df
            .iter()
            .map(|&d| (((n - d) as f32 + 0.5) / (d as f32 + 0.5)).ln_1p().sqrt())
            .collect();
        let mut postings = vec![Vec::new(); K];
        for (i, row) in counts.iter().enumerate() {
            let norm = row
                .iter()
                .map(|(&k, &v)| (v * idf[k]).powi(2))
                .sum::<f32>()
                .sqrt()
                .max(1e-8);
            for (&k, &v) in row {
                postings[k].push((i, v * idf[k] / norm));
            }
        }
        Self { n, idf, postings }
    }
    fn score(&self, t: &Tissue, q: &Counts) -> Vec<f32> {
        let q = landmarks(t, q);
        let norm = q
            .iter()
            .map(|(&k, &v)| (v * self.idf[k]).powi(2))
            .sum::<f32>()
            .sqrt()
            .max(1e-8);
        let mut s = vec![0.; self.n];
        for (k, v) in q {
            let w = v * self.idf[k] / norm;
            for &(i, f) in &self.postings[k] {
                s[i] += w * f;
            }
        }
        scale(&mut s);
        s
    }
}
pub struct EvidenceIndex<'a> {
    memory: &'a DialogueMemory,
    tissue: &'a Tissue,
    lex: Lexical,
    chars: Lexical,
    semantic: Semantic,
    window: Lexical,
    sessions: Lexical,
    session_ids: Vec<usize>,
}
impl<'a> EvidenceIndex<'a> {
    pub fn build(memory: &'a DialogueMemory, tissue: &'a Tissue) -> Self {
        let rows: Vec<_> = memory
            .turns
            .iter()
            .map(|t| count(&format!("{} {}", t.speaker, t.text)))
            .collect();
        let mut window = Vec::new();
        let mut session_rows = Vec::new();
        let mut session_ids = Vec::new();
        let mut last = None;
        for (i, t) in memory.turns.iter().enumerate() {
            let mut row = Counts::new();
            for (j, adjacent) in rows
                .iter()
                .enumerate()
                .take((i + 2).min(rows.len()))
                .skip(i.saturating_sub(1))
            {
                if memory.turns[j].session == t.session {
                    merge(&mut row, adjacent);
                }
            }
            window.push(row);
            if last != Some(t.session) {
                last = Some(t.session);
                session_rows.push(Counts::new());
            }
            merge(session_rows.last_mut().unwrap(), &rows[i]);
            session_ids.push(session_rows.len() - 1);
        }
        Self {
            memory,
            tissue,
            lex: Lexical::build(&rows),
            chars: Lexical::build(&rows.iter().map(chars).collect::<Vec<_>>()),
            semantic: Semantic::build(tissue, &rows),
            window: Lexical::build(&window),
            sessions: Lexical::build(&session_rows),
            session_ids,
        }
    }
    pub fn recall(&self, speaker: &str, query: &str, k: usize) -> Result<Vec<&'a Turn>, Failure> {
        if query.len() > 8192 || speaker.len() > 256 || k > 64 {
            return Err(Failure::Budget);
        }
        let q = count(&format!("{speaker} {query}"));
        if q.is_empty() {
            return Ok(Vec::new());
        }
        let b = self.lex.score(&q);
        let c = self.chars.score(&chars(&q));
        let s = self.semantic.score(self.tissue, &q);
        let w = self.window.score(&q);
        let session = self.sessions.score(&q);
        let mut ranks: Vec<_> = (0..self.memory.turns.len())
            .map(|i| {
                (
                    i,
                    0.7 * (0.55 * b[i] + 0.25 * c[i] + 0.2 * s[i])
                        + 0.3 * (0.75 * w[i] + 0.25 * session[self.session_ids[i]]),
                )
            })
            .filter(|(_, v)| *v > 0.)
            .collect();
        ranks.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        Ok(ranks
            .into_iter()
            .take(k)
            .map(|(i, _)| &self.memory.turns[i])
            .collect())
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn turn(id: &str, text: &str) -> Turn {
        Turn {
            id: id.into(),
            session: 1,
            speaker: "Ada".into(),
            text: text.into(),
            date: "2026-01-01".into(),
        }
    }
    #[test]
    fn durable_revision_and_retraction() {
        let mut m = DialogueMemory::default();
        m.observe(turn("a", "first")).unwrap();
        assert!(m.observe(turn("a", "duplicate")).is_err());
        assert_eq!(m.turns().len(), 1);
        m.revise("a", "second".into()).unwrap();
        assert!(m.revise("missing", "x".into()).is_err());
        let b = m.snapshot().unwrap();
        let mut restored = DialogueMemory::restore(&b).unwrap();
        assert_eq!(restored.turns()[0].text, "second");
        assert!(restored.retract("a"));
        assert!(restored.turns().is_empty());
        assert!(DialogueMemory::restore(b"{}").is_err());
    }
    #[test]
    fn lexical_index_matches_terms() {
        let d = [count("red red flower"), count("blue ocean")];
        let p = Lexical::build(&d);
        let s = p.score(&count("flower"));
        assert_eq!(s, [1., 0.]);
        assert!(count("the and").is_empty());
    }
}
