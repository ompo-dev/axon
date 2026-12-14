//! Acquired categorical memberships and integer relation programs.
//! No teacher weights or per-query answer cache.
use crate::cognitive_hierarchy::Failure;
use serde::Deserialize;
use std::collections::HashMap;
const K: usize = 2048;
const D: usize = 32;
type Edit = (String, String, String, String, i32, i32);

pub struct Tissue {
    words: Vec<String>,
    ids: HashMap<String, u16>,
    members: Vec<[u16; D]>,
}
#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Demonstrations {
    examples: Vec<(String, String)>,
    config: [i32; 3],
    route: String,
    edits: Vec<Edit>,
}
pub struct Program<'a> {
    tissue: &'a Tissue,
    base: Box<[i32; K]>,
    n: i32,
    source: i32,
    route: u8,
    edits: Vec<Edit>,
}
impl Tissue {
    pub fn restore(mut b: &[u8]) -> Result<Self, Failure> {
        if b.len() > 4 * 1024 * 1024 {
            return Err(Failure::Budget);
        }
        fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8], Failure> {
            if b.len() < n {
                return Err(Failure::Invalid);
            }
            let (a, r) = b.split_at(n);
            *b = r;
            Ok(a)
        }
        fn u16le(b: &mut &[u8]) -> Result<u16, Failure> {
            Ok(u16::from_le_bytes(take(b, 2)?.try_into().unwrap()))
        }
        if take(&mut b, 8)? != b"AXTI0001" {
            return Err(Failure::Invalid);
        }
        take(&mut b, 32)?;
        let n = u16le(&mut b)? as usize;
        if n < K || u16le(&mut b)? as usize != K || u16le(&mut b)? as usize != D {
            return Err(Failure::Invalid);
        }
        let mut last = None;
        for _ in 0..K {
            let j = u16le(&mut b)?;
            if j as usize >= n || last.is_some_and(|v| v >= j) {
                return Err(Failure::Invalid);
            }
            last = Some(j);
        }
        let mut words = Vec::with_capacity(n);
        let mut ids = HashMap::with_capacity(n);
        let mut members = Vec::with_capacity(n);
        for i in 0..n {
            let len = take(&mut b, 1)?[0] as usize;
            if len == 0 || len > 160 {
                return Err(Failure::Invalid);
            }
            let w = std::str::from_utf8(take(&mut b, len)?)
                .map_err(|_| Failure::Invalid)?
                .to_owned();
            if !w.chars().all(char::is_alphabetic)
                || words.last().is_some_and(|v| v >= &w)
                || ids.insert(w.clone(), i as u16).is_some()
            {
                return Err(Failure::Invalid);
            }
            words.push(w);
            let mut row = [0u16; D];
            for j in 0..D {
                let k = u16le(&mut b)?;
                if k as usize >= K || (j > 0 && row[j - 1] >= k) {
                    return Err(Failure::Invalid);
                }
                row[j] = k;
            }
            members.push(row);
        }
        if !b.is_empty() {
            return Err(Failure::Invalid);
        }
        Ok(Self {
            words,
            ids,
            members,
        })
    }
    pub fn len(&self) -> usize {
        self.words.len()
    }
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
    /// Discrete memberships in acquired semantic landmarks, without
    /// exposing or retaining any foreign neural weights.
    pub fn memberships(&self, word: &str) -> Option<&[u16; D]> {
        self.ids.get(word).map(|&i| &self.members[i as usize])
    }
    pub fn learn(&self, d: Demonstrations) -> Result<Program<'_>, Failure> {
        if d.examples.is_empty()
            || d.examples.len() > 128
            || d.config.iter().any(|&v| !(0..=2).contains(&v))
            || d.config[2] == 0
            || d.edits.len() > 4096
        {
            return Err(Failure::Invalid);
        }
        let route = match d.route.as_str() {
            "tissue" => 0,
            "edit" => 1,
            "hybrid" => 2,
            "open-semantic" => 3,
            "open-edit" => 4,
            "open-fallback" => 5,
            _ => return Err(Failure::Invalid),
        };
        let total = d.examples.len() as i32;
        let mut n = 0;
        let mut base = Box::new([0; K]);
        let [delta, target, source] = d.config;
        for (x, y) in &d.examples {
            if [x, y]
                .iter()
                .any(|v| v.is_empty() || v.len() > 160 || v.chars().any(char::is_control))
            {
                return Err(Failure::Invalid);
            }
            let (Some(&i), Some(&j)) = (self.ids.get(x), self.ids.get(y)) else {
                if route < 3 {
                    return Err(Failure::Invalid);
                }
                continue;
            };
            let (i, j) = (i as usize, j as usize);
            n += 1;
            for &k in &self.members[i] {
                base[k as usize] -= delta;
            }
            for &k in &self.members[j] {
                base[k as usize] += delta + target;
            }
        }
        for (a, b, c, e, good, bad) in &d.edits {
            if [a, b, c, e]
                .iter()
                .any(|s| s.len() > 160 || s.chars().any(char::is_control))
                || *good <= 0
                || *good > total
                || *bad < 0
                || *bad > total
                || good + bad > total
            {
                return Err(Failure::Invalid);
            }
        }
        Ok(Program {
            tissue: self,
            base,
            n,
            source,
            route,
            edits: d.edits,
        })
    }
}
impl<'a> Program<'a> {
    /// Open edit programs synthesize previously unseen strings. They do not
    /// claim lexical existence or factual verification of the candidates.
    pub fn respond(&self, word: &str) -> Option<Vec<String>> {
        if word.is_empty() || word.len() > 160 || word.chars().any(char::is_control) {
            return None;
        }
        if self.route >= 4 {
            let mut votes = HashMap::<String, i32>::new();
            for (a, b, c, d, g, bad) in &self.edits {
                let Some(mid) = word.strip_prefix(a).and_then(|s| s.strip_suffix(c)) else {
                    continue;
                };
                if mid.chars().count() < 2 {
                    continue;
                }
                let y = format!("{b}{mid}{d}");
                if y == word || y.len() > 160 || !y.chars().all(char::is_alphabetic) {
                    continue;
                }
                let q = 100 * g / (bad + 1);
                votes.entry(y).and_modify(|v| *v = (*v).max(q)).or_insert(q);
            }
            let mut out: Vec<_> = votes.into_iter().collect();
            out.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            if !out.is_empty() {
                return Some(out.into_iter().take(5).map(|v| v.0).collect());
            }
            if self.route == 4 {
                return None;
            }
        }
        if self.n == 0 {
            return None;
        }
        self.rank(word)
            .map(|v| v.into_iter().map(str::to_owned).collect())
    }
    pub fn rank(&self, word: &str) -> Option<Vec<&'a str>> {
        if self.n == 0 {
            return None;
        }
        let i = *self.tissue.ids.get(word)? as usize;
        let mut w = self.base.clone();
        for &j in &self.tissue.members[i] {
            w[j as usize] += self.source * self.n;
        }
        let mut votes = HashMap::<usize, i32>::new();
        if self.route == 1 || self.route == 2 {
            for (a, b, c, d, g, bad) in &self.edits {
                let Some(mid) = word.strip_prefix(a).and_then(|s| s.strip_suffix(c)) else {
                    continue;
                };
                if mid.chars().count() < 2 {
                    continue;
                }
                let y = format!("{b}{mid}{d}");
                if y == word {
                    continue;
                }
                if let Some(&j) = self.tissue.ids.get(&y) {
                    let q = 100 * g / (bad + 1);
                    votes
                        .entry(j as usize)
                        .and_modify(|v| *v = (*v).max(q))
                        .or_insert(q);
                }
            }
        }
        let mut best = [(i32::MIN, i32::MIN, usize::MAX); 5];
        let mut admit = |j: usize, primary: i32, secondary: i32| {
            let v = (primary, secondary, usize::MAX - j);
            if v > best[4] {
                best[4] = v;
                for k in (1..5).rev() {
                    if best[k] > best[k - 1] {
                        best.swap(k, k - 1);
                    }
                }
            }
        };
        let score = |j: usize| {
            self.tissue.members[j]
                .iter()
                .map(|&k| w[k as usize])
                .sum::<i32>()
        };
        if self.route == 1 && !votes.is_empty() {
            for (j, q) in votes {
                admit(j, q, score(j));
            }
        } else {
            for j in 0..self.tissue.len() {
                if j == i {
                    continue;
                }
                let s = score(j)
                    + if self.route == 2 {
                        votes.get(&j).copied().unwrap_or(0) * self.n / 20
                    } else {
                        0
                    };
                admit(j, s, 0);
            }
        }
        Some(
            best.iter()
                .filter(|v| v.0 != i32::MIN)
                .map(|v| self.tissue.words[usize::MAX - v.2].as_str())
                .collect(),
        )
    }
}
/// Sparse, acquired relation demonstrations. This model proposes hypotheses
/// over the vocabulary; a proposal is never a verified proposition.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ConditionalDemonstrations {
    examples: Vec<(String, Vec<String>)>,
    conditional: (u32, f32, f32, f32),
    selected: ConditionalChoice,
}
#[derive(Deserialize)]
#[serde(untagged)]
enum ConditionalChoice {
    Config((u32, f32, f32, f32)),
    Control(String),
}
type ConditionalExample = (u16, Vec<(u16, f32)>);
pub struct ConditionalProgram<'a> {
    tissue: &'a Tissue,
    examples: Vec<ConditionalExample>,
    idf: Box<[f32; K]>,
    prior: Box<[f32; K]>,
    config: (u32, f32, f32, f32),
    selected: ConditionalChoice,
}
fn valid_config((e, a, p, b): (u32, f32, f32, f32)) -> bool {
    matches!(e, 1 | 2 | 4)
        && matches!(a, 0.0 | 0.25 | 0.5)
        && matches!(p, 0.0 | 0.5)
        && matches!(b, 0.0 | 0.25)
}
impl Tissue {
    pub fn learn_conditional(
        &self,
        d: ConditionalDemonstrations,
    ) -> Result<ConditionalProgram<'_>, Failure> {
        if d.examples.is_empty() || d.examples.len() > 128 || !valid_config(d.conditional) {
            return Err(Failure::Invalid);
        }
        match &d.selected {
            ConditionalChoice::Config(c) if valid_config(*c) => (),
            ConditionalChoice::Control(c) if matches!(c.as_str(), "prior" | "neighbor") => (),
            _ => return Err(Failure::Invalid),
        }
        let mut df = Box::new([0u32; K]);
        for row in &self.members {
            for &k in row {
                df[k as usize] += 1;
            }
        }
        let idf = Box::new(std::array::from_fn(|i| {
            ((self.len() as f32 - df[i] as f32 + 0.5) / (df[i] as f32 + 0.5)).ln_1p()
        }));
        let mut examples = Vec::new();
        let mut prior = Box::new([0.; K]);
        let mut sources = std::collections::BTreeSet::new();
        let n = d.examples.len() as f32;
        for (x, ys) in d.examples {
            let i = *self.ids.get(&x).ok_or(Failure::Invalid)?;
            if !sources.insert(i) || ys.is_empty() || ys.len() > 128 {
                return Err(Failure::Invalid);
            }
            let count = ys.len() as f32;
            let mut seen = std::collections::BTreeSet::new();
            let mut row = std::collections::BTreeMap::<u16, f32>::new();
            for y in ys {
                let j = *self.ids.get(&y).ok_or(Failure::Invalid)?;
                if j == i || !seen.insert(j) {
                    return Err(Failure::Invalid);
                }
                for &k in &self.members[j as usize] {
                    *row.entry(k).or_default() += 1. / count;
                }
            }
            for (&k, &v) in &row {
                prior[k as usize] += v / n;
            }
            examples.push((i, row.into_iter().collect()));
        }
        Ok(ConditionalProgram {
            tissue: self,
            examples,
            idf,
            prior,
            config: d.conditional,
            selected: d.selected,
        })
    }
}
impl<'a> ConditionalProgram<'a> {
    pub fn rank(&self, word: &str, selected: bool) -> Option<Vec<&'a str>> {
        let i = *self.tissue.ids.get(word)? as usize;
        let mut query = [false; K];
        for &j in &self.tissue.members[i] {
            query[j as usize] = true;
        }
        let mut field = Box::new([0f32; K]);
        let mut blend = 0.;
        let mut config = self.config;
        let mut control = None;
        if selected {
            match &self.selected {
                ConditionalChoice::Config(c) => config = *c,
                ConditionalChoice::Control(c) => control = Some(c.as_str()),
            }
        }
        if control == Some("prior") {
            field.copy_from_slice(self.prior.as_slice());
        } else if control == Some("neighbor") {
            for &k in &self.tissue.members[i] {
                field[k as usize] = 1.;
            }
        } else {
            let (exp, alpha, penalty, b) = config;
            blend = b;
            let mut weight = 0.;
            for (source, row) in &self.examples {
                let s = self.tissue.members[*source as usize]
                    .iter()
                    .filter(|&&k| query[k as usize])
                    .map(|&k| self.idf[k as usize])
                    .sum::<f32>()
                    .powi(exp as i32);
                weight += s;
                for &(k, v) in row {
                    field[k as usize] += s * v;
                }
            }
            for (k, v) in field.iter_mut().enumerate() {
                *v = (*v / weight.max(1e-8) * (1. - alpha) + alpha * self.prior[k])
                    * if penalty == 0.5 {
                        self.idf[k].sqrt()
                    } else {
                        1.
                    };
            }
        }
        let mut scores: Vec<f32> = self
            .tissue
            .members
            .iter()
            .map(|row| row.iter().map(|&k| field[k as usize]).sum())
            .collect();
        let max = scores.iter().copied().fold(1e-8, f32::max);
        let mut best: Vec<(usize, f32)> = Vec::with_capacity(6);
        for (j, s) in scores.iter_mut().enumerate() {
            if j == i {
                continue;
            }
            *s = *s / max
                + blend
                    * (self.tissue.members[j]
                        .iter()
                        .filter(|&&k| query[k as usize])
                        .count() as f32
                        / D as f32);
            let p = best.partition_point(|&(k, v)| v > *s || v == *s && k < j);
            if p < 5 {
                best.insert(p, (j, *s));
                best.truncate(5);
            }
        }
        Some(
            best.into_iter()
                .map(|(j, _)| self.tissue.words[j].as_str())
                .collect(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conditional_uses_subject_and_rejects_duplicate_seeds() {
        let t = Tissue {
            words: vec!["a".into(), "b".into(), "c".into(), "d".into()],
            ids: HashMap::from([
                ("a".into(), 0),
                ("b".into(), 1),
                ("c".into(), 2),
                ("d".into(), 3),
            ]),
            members: vec![
                std::array::from_fn(|i| i as u16),
                std::array::from_fn(|i| i as u16 + 32),
                std::array::from_fn(|i| i as u16 + 64),
                std::array::from_fn(|i| i as u16 + 96),
            ],
        };
        let data=br#"{"examples":[["a",["b"]],["c",["d"]]],"conditional":[1,0,0,0],"selected":[1,0,0,0]}"#;
        let p = t
            .learn_conditional(serde_json::from_slice(data).unwrap())
            .unwrap();
        assert_eq!(p.rank("a", false).unwrap()[0], "b");
        assert_eq!(p.rank("c", true).unwrap()[0], "d");
        assert!(p.rank("unknown", false).is_none());
        let bad = br#"{"examples":[["a",["b","b"]]],"conditional":[1,0,0,0],"selected":"prior"}"#;
        assert!(
            t.learn_conditional(serde_json::from_slice(bad).unwrap())
                .is_err()
        );
    }
    #[test]
    fn learning_and_unknown() {
        let t = Tissue {
            words: vec!["a".into(), "b".into(), "c".into()],
            ids: HashMap::from([("a".into(), 0), ("b".into(), 1), ("c".into(), 2)]),
            members: vec![[0; D], [1; D], [2; D]],
        };
        let d = Demonstrations {
            examples: vec![("a".into(), "b".into())],
            config: [1, 1, 1],
            route: "tissue".into(),
            edits: vec![],
        };
        let p = t.learn(d).unwrap();
        assert_eq!(p.rank("a").unwrap()[0], "b");
        assert!(p.rank("missing").is_none());
        assert!(Tissue::restore(b"AXTI0001").is_err());
        let d = Demonstrations {
            examples: vec![("mip".into(), "mips".into())],
            config: [0, 0, 1],
            route: "open-edit".into(),
            edits: vec![("".into(), "".into(), "".into(), "s".into(), 1, 0)],
        };
        let p = t.learn(d).unwrap();
        assert_eq!(p.respond("zog").unwrap(), ["zogs"]);
        assert!(p.respond("z").is_none());
    }
}
