//! Durable raw observations with a rebuilt, multi-scale evidence index.
//! Retrieval only: no claim that retrieved passages are verified answers.
use crate::{cognitive_hierarchy::Failure, cognitive_relational_tissue::Tissue};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::collections::BTreeMap;
const MAX_TURNS: usize = 4096;
const _: () = assert!(MAX_TURNS <= u16::MAX as usize);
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
#[derive(Clone, Serialize)]
pub struct DialogueMemory {
    version: u32,
    turns: Vec<Turn>,
    #[serde(skip)]
    ids: BTreeMap<String, usize>,
    #[serde(skip)]
    raw_bytes: usize,
    #[serde(skip)]
    encoded_bytes: usize,
    #[serde(skip)]
    sizes: Vec<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u32,
    turns: Vec<Turn>,
}
const EMPTY_SNAPSHOT_BYTES: usize = br#"{"version":1,"turns":[]}"#.len();
impl Default for DialogueMemory {
    fn default() -> Self {
        Self {
            version: 1,
            turns: Vec::new(),
            ids: BTreeMap::new(),
            raw_bytes: 0,
            encoded_bytes: EMPTY_SNAPSHOT_BYTES,
            sizes: Vec::new(),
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
        let snapshot: Snapshot = serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        if snapshot.version != 1 || snapshot.turns.len() > MAX_TURNS {
            return Err(Failure::Invalid);
        }
        let mut m = Self::default();
        for t in snapshot.turns {
            m.observe(t)?;
        }
        Ok(m)
    }
    pub fn snapshot(&self) -> Result<Vec<u8>, Failure> {
        let b = serde_json::to_vec(self).map_err(|_| Failure::Invalid)?;
        if b.len() != self.encoded_bytes || b.len() > MAX_BYTES {
            return Err(Failure::Invalid);
        }
        Ok(b)
    }
    pub fn observe(&mut self, turn: Turn) -> Result<(), Failure> {
        if self.turns.len() >= MAX_TURNS {
            return Err(Failure::Budget);
        }
        if !valid_turn(&turn)
            || self.ids.contains_key(&turn.id)
            || self.turns.last().is_some_and(|t| t.session > turn.session)
        {
            return Err(Failure::Invalid);
        }
        let raw = raw_size(&turn);
        let size = serde_json::to_vec(&turn)
            .map_err(|_| Failure::Invalid)?
            .len();
        let encoded = self.encoded_bytes + size + usize::from(!self.turns.is_empty());
        if self.raw_bytes + raw > MAX_BYTES / 2 || encoded > MAX_BYTES {
            return Err(Failure::Budget);
        }
        self.raw_bytes += raw;
        self.encoded_bytes = encoded;
        self.sizes.push(size);
        self.ids.insert(turn.id.clone(), self.turns.len());
        self.turns.push(turn);
        Ok(())
    }
    pub fn revise(&mut self, id: &str, text: String) -> Result<(), Failure> {
        let i = *self.ids.get(id).ok_or(Failure::Invalid)?;
        let mut revised = self.turns[i].clone();
        revised.text = text;
        if !valid_turn(&revised) {
            return Err(Failure::Invalid);
        }
        let raw = self.raw_bytes - raw_size(&self.turns[i]) + raw_size(&revised);
        let size = serde_json::to_vec(&revised)
            .map_err(|_| Failure::Invalid)?
            .len();
        let encoded = self.encoded_bytes - self.sizes[i] + size;
        if raw > MAX_BYTES / 2 || encoded > MAX_BYTES {
            return Err(Failure::Budget);
        }
        self.raw_bytes = raw;
        self.encoded_bytes = encoded;
        self.sizes[i] = size;
        self.turns[i] = revised;
        Ok(())
    }
    pub fn retract(&mut self, id: &str) -> bool {
        let Some(i) = self.ids.remove(id) else {
            return false;
        };
        let old = self.turns.remove(i);
        // Removing from the ordered vector shifts exactly this suffix.
        for (position, t) in self.turns.iter().enumerate().skip(i) {
            *self.ids.get_mut(&t.id).expect("indexed turn") = position;
        }
        self.raw_bytes -= raw_size(&old);
        self.encoded_bytes -= self.sizes.remove(i) + usize::from(!self.turns.is_empty());
        true
    }
    pub(crate) fn turn(&self, id: &str) -> Option<&Turn> {
        self.ids.get(id).map(|&i| &self.turns[i])
    }
    pub(crate) fn position(&self, id: &str) -> Option<usize> {
        self.ids.get(id).copied()
    }
    pub fn turns(&self) -> &[Turn] {
        &self.turns
    }
}
fn raw_size(t: &Turn) -> usize {
    t.id.len() + t.speaker.len() + t.text.len() + t.date.len()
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
    postings: BTreeMap<String, Vec<(u16, f32)>>,
}
impl Lexical {
    fn build(rows: &[Counts]) -> Self {
        let n = rows.len();
        let len: Vec<_> = rows
            .iter()
            .map(|r| r.values().sum::<u32>() as f32)
            .collect();
        let mean = (len.iter().sum::<f32>() / (n.max(1) as f32)).max(1.);
        let mut postings: BTreeMap<String, Vec<(u16, f32)>> = BTreeMap::new();
        for (i, row) in rows.iter().enumerate() {
            let den = 1.2 * (0.25 + 0.75 * len[i] / mean);
            for (w, &f) in row {
                let f = f as f32;
                postings
                    .entry(w.clone())
                    .or_default()
                    .push((i as u16, 2.2 * f / (f + den)));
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
                    s[i as usize] += v;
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
fn landmarks(t: &Tissue, row: &Counts) -> Vec<(usize, f32)> {
    let mut a = [0f32; K];
    for (w, &n) in row {
        if let Some(v) = t.memberships(w) {
            for &j in v {
                a[j as usize] += n.min(2) as f32;
            }
        }
    }
    a.into_iter().enumerate().filter(|&(_, v)| v > 0.).collect()
}
struct Semantic {
    n: usize,
    idf: Vec<f32>,
    postings: Vec<Vec<(u16, f32)>>,
}
impl Semantic {
    fn build(t: &Tissue, rows: &[Counts]) -> Self {
        let n = rows.len();
        let counts: Vec<_> = rows.iter().map(|r| landmarks(t, r)).collect();
        let mut df = vec![0usize; K];
        for row in &counts {
            for &(i, _) in row {
                df[i] += 1;
            }
        }
        let idf: Vec<_> = df
            .iter()
            .map(|&d| (((n - d) as f32 + 0.5) / (d as f32 + 0.5)).ln_1p().sqrt())
            .collect();
        let mut postings: Vec<_> = df.iter().map(|&n| Vec::with_capacity(n)).collect();
        for (i, row) in counts.iter().enumerate() {
            let norm = row
                .iter()
                .map(|&(k, v)| (v * idf[k]).powi(2))
                .sum::<f32>()
                .sqrt()
                .max(1e-8);
            for &(k, v) in row {
                postings[k].push((i as u16, v * idf[k] / norm));
            }
        }
        Self { n, idf, postings }
    }
    fn score(&self, t: &Tissue, q: &Counts) -> Vec<f32> {
        let q = landmarks(t, q);
        let norm = q
            .iter()
            .map(|&(k, v)| (v * self.idf[k]).powi(2))
            .sum::<f32>()
            .sqrt()
            .max(1e-8);
        let mut s = vec![0.; self.n];
        for (k, v) in q {
            let w = v * self.idf[k] / norm;
            for &(i, f) in &self.postings[k] {
                s[i as usize] += w * f;
            }
        }
        scale(&mut s);
        s
    }
}
pub struct EvidenceIndex<'a> {
    memory: Cow<'a, DialogueMemory>,
    tissue: &'a Tissue,
    lex: Lexical,
    chars: Lexical,
    semantic: Semantic,
    semantic_window: Option<Semantic>,
    window: Lexical,
    sessions: Lexical,
    session_ids: Vec<usize>,
}
impl<'a> EvidenceIndex<'a> {
    pub fn build(memory: &'a DialogueMemory, tissue: &'a Tissue) -> Self {
        Self::from_memory(Cow::Borrowed(memory), tissue, false)
    }
    /// Experimental contextual semantic retrieval; baseline remains unchanged.
    pub fn build_contextual(memory: &'a DialogueMemory, tissue: &'a Tissue) -> Self {
        Self::from_memory(Cow::Borrowed(memory), tissue, true)
    }
    pub(crate) fn owned(memory: DialogueMemory, tissue: &'a Tissue, contextual: bool) -> Self {
        Self::from_memory(Cow::Owned(memory), tissue, contextual)
    }
    fn from_memory(memory: Cow<'a, DialogueMemory>, tissue: &'a Tissue, contextual: bool) -> Self {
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
            semantic_window: contextual.then(|| Semantic::build(tissue, &window)),
            window: Lexical::build(&window),
            sessions: Lexical::build(&session_rows),
            session_ids,
        }
    }
    pub(crate) fn rank(&self, speaker: &str, query: &str, k: usize) -> Result<Vec<usize>, Failure> {
        if query.len() > 8192 || speaker.len() > 256 || k > 64 {
            return Err(Failure::Budget);
        }
        let q = count(&format!("{speaker} {query}"));
        if q.is_empty() || k == 0 {
            return Ok(Vec::new());
        }
        let b = self.lex.score(&q);
        let c = self.chars.score(&chars(&q));
        let s = self.semantic.score(self.tissue, &q);
        let w = self.window.score(&q);
        let session = self.sessions.score(&q);
        let context = self
            .semantic_window
            .as_ref()
            .map(|index| index.score(self.tissue, &count(query)));
        let mut ranks: Vec<_> = (0..self.memory.turns.len())
            .map(|i| {
                let base = 0.7 * (0.55 * b[i] + 0.25 * c[i] + 0.2 * s[i])
                    + 0.3 * (0.75 * w[i] + 0.25 * session[self.session_ids[i]]);
                (
                    i,
                    context.as_ref().map_or(base, |v| 0.65 * base + 0.35 * v[i]),
                )
            })
            .filter(|(_, v)| *v > 0.)
            .collect();
        let order = |a: &(usize, f32), b: &(usize, f32)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if ranks.len() > k {
            ranks.select_nth_unstable_by(k, order);
            ranks.truncate(k);
        }
        ranks.sort_unstable_by(order);
        Ok(ranks.into_iter().map(|(i, _)| i).collect())
    }
    pub(crate) fn turn_at(&self, i: usize) -> &Turn {
        &self.memory.turns[i]
    }
    pub fn recall(&self, speaker: &str, query: &str, k: usize) -> Result<Vec<&Turn>, Failure> {
        Ok(self
            .rank(speaker, query, k)?
            .into_iter()
            .map(|i| self.turn_at(i))
            .collect())
    }
}
impl DialogueMemory {
    /// Historical prefix of the currently corrected observation sequence.
    /// This is event order, not wall-clock time or an audit of past revisions.
    pub(crate) fn through(&self, id: &str) -> Option<Self> {
        let end = self.ids.get(id)? + 1;
        let mut m = Self::default();
        for (t, &size) in self.turns[..end].iter().zip(&self.sizes[..end]) {
            m.raw_bytes += raw_size(t);
            m.encoded_bytes += size + usize::from(!m.turns.is_empty());
            m.sizes.push(size);
            m.ids.insert(t.id.clone(), m.turns.len());
            m.turns.push(t.clone());
        }
        Some(m)
    }
    pub(crate) fn scoped(&self, session: u32) -> Self {
        self.scoped_to(session, "")
    }
    pub(crate) fn scoped_to(&self, session: u32, speaker: &str) -> Self {
        let mut m = Self::default();
        for (t, &size) in self.turns.iter().zip(&self.sizes).filter(|(t, _)| {
            (session == 0 || t.session == session) && (speaker.is_empty() || t.speaker == speaker)
        }) {
            m.raw_bytes += raw_size(t);
            m.encoded_bytes += size + usize::from(!m.turns.is_empty());
            m.sizes.push(size);
            m.ids.insert(t.id.clone(), m.turns.len());
            m.turns.push(t.clone());
        }
        m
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
        assert_eq!(restored.snapshot().unwrap().len(), EMPTY_SNAPSHOT_BYTES);
        restored
            .observe(turn("a", "escaped \" quote \\ slash \n"))
            .unwrap();
        let before = restored.snapshot().unwrap();
        assert!(restored.revise("a", "x".repeat(32769)).is_err());
        assert_eq!(restored.snapshot().unwrap(), before);
        assert_eq!(restored.scoped(1).snapshot().unwrap(), before);
        assert!(DialogueMemory::restore(&before).is_ok());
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
    #[test]
    fn semantic_windows_respect_boundaries_and_retractions() {
        // A deterministic synthetic tissue, with disjoint memberships for
        // the first three words. No external model or corpus needed.
        let mut bytes = b"AXTI0001".to_vec();
        bytes.extend([0; 32]);
        for n in [2048u16, 2048, 32] {
            bytes.extend(n.to_le_bytes());
        }
        for i in 0..2048u16 {
            bytes.extend(i.to_le_bytes());
        }
        for i in 0..2048u16 {
            let w = [
                b'w',
                b'a' + (i / 676) as u8,
                b'a' + (i / 26 % 26) as u8,
                b'a' + (i % 26) as u8,
            ];
            bytes.push(w.len() as u8);
            bytes.extend(w);
            for j in 0..32u16 {
                bytes.extend((i % 64 * 32 + j).to_le_bytes());
            }
        }
        let tissue = Tissue::restore(&bytes).unwrap();
        let mut m = DialogueMemory::default();
        m.observe(turn("a", "waaa")).unwrap();
        m.observe(turn("b", "waab")).unwrap();
        let mut foreign = turn("c", "waac");
        foreign.session = 2;
        m.observe(foreign).unwrap();
        let query = count("waaa");
        let baseline = EvidenceIndex::build(&m, &tissue);
        assert!(baseline.semantic_window.is_none());
        assert_eq!(baseline.semantic.score(&tissue, &query), [1., 0., 0.]);
        let contextual = EvidenceIndex::build_contextual(&m, &tissue);
        assert_eq!(
            contextual
                .semantic_window
                .as_ref()
                .unwrap()
                .score(&tissue, &query),
            [1., 1., 0.]
        );
        assert_eq!(
            contextual.rank("", "the and", 5).unwrap(),
            Vec::<usize>::new()
        );
        assert!(contextual.rank("", "waaa", 0).unwrap().is_empty());
        assert!(contextual.rank("", "waaa", 65).is_err());
        m.retract("a");
        let contextual = EvidenceIndex::build_contextual(&m, &tissue);
        assert_eq!(
            contextual
                .semantic_window
                .as_ref()
                .unwrap()
                .score(&tissue, &query),
            [0., 0.]
        );
    }
}
