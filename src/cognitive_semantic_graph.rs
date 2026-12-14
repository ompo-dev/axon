//! Acquired local graph fragments, not a general-purpose truth engine.
//! Logical forms are supplied during offline acquisition; inference sees text.
use crate::cognitive_hierarchy::Failure;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
const MAX_TOKENS: usize = 128;
pub const MAX_BYTES: usize = 4 * 1024 * 1024;
type Context = (Vec<String>, String, Vec<String>, bool, bool);
type Fragment = Vec<(String, i16)>;
type Contractions = BTreeMap<Vec<String>, (String, String)>;
type Subgraph = Vec<(usize, String, i16)>;
type Subgraphs = BTreeMap<Vec<String>, Subgraph>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u8,
    lexicon: BTreeMap<String, (String, String)>,
    literals: Vec<String>,
    rules: Vec<(usize, Context, Fragment)>,
    #[serde(default)]
    contractions: Vec<(Vec<String>, (String, String))>,
    #[serde(default)]
    subgraphs: Vec<(Vec<String>, Subgraph)>,
}
pub struct GraphBank {
    lexicon: BTreeMap<String, (String, String)>,
    literals: BTreeSet<String>,
    rules: [BTreeMap<Context, Fragment>; 7],
    contractions: Contractions,
    subgraphs: Subgraphs,
}
#[derive(Debug, Serialize, PartialEq, Eq)]
pub struct Graph {
    pub lexicon: BTreeMap<usize, (String, String)>,
    pub edges: Vec<(usize, String, i16)>,
}
fn word(s: &str) -> bool {
    !s.is_empty() && s.len() <= 128 && !s.chars().any(|c| c.is_whitespace() || c.is_control())
}
fn role(s: &str) -> bool {
    !s.is_empty()
        && s.len() <= 64
        && s.chars()
            .all(|c| c.is_ascii_alphabetic() || c == '_' || c == '.')
}
fn slot(s: &str) -> bool {
    matches!(s, "@N" | "@V" | "@P")
}
impl GraphBank {
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() > MAX_BYTES {
            return Err(Failure::Budget);
        }
        let s: Snapshot = serde_json::from_slice(b).map_err(|_| Failure::Invalid)?;
        if !matches!(s.version, 1..=3)
            || s.lexicon.is_empty()
            || s.lexicon.len() > 4096
            || s.literals.len() > 1024
            || s.rules.len() > if s.version == 3 { 32768 } else { 16384 }
            || s.contractions.len() > 256
            || s.subgraphs.len() > 512
            || s.version == 1 && !s.contractions.is_empty()
            || s.version < 3 && !s.subgraphs.is_empty()
            || s.version < 3 && b.len() > 2 * 1024 * 1024
        {
            return Err(Failure::Invalid);
        }
        if s.lexicon
            .iter()
            .any(|(w, (k, v))| !word(w) || !word(v) || !matches!(k.as_str(), "N" | "V" | "P"))
            || s.literals.iter().any(|w| !word(w) || slot(w))
        {
            return Err(Failure::Invalid);
        }
        let literals: BTreeSet<_> = s.literals.into_iter().collect();
        let valid = |w: &str| slot(w) || literals.contains(w);
        let mut rules: [BTreeMap<Context, Fragment>; 7] = std::array::from_fn(|_| BTreeMap::new());
        for (r, key, frag) in s.rules {
            if !(1..=6).contains(&r)
                || key.0.len() > r
                || key.2.len() > r
                || !matches!(key.1.as_str(), "@N" | "@V")
                || key.3 != (key.0.len() < r)
                || key.4 != (key.2.len() < r)
                || key.0.iter().chain(&key.2).any(|w| !valid(w))
                || frag.is_empty()
                || frag.len() > 16
                || frag.iter().any(|(k, n)| {
                    !role(k) || (*n != -999 && (*n == 0 || !(-127..=127).contains(n)))
                })
                || frag.windows(2).any(|p| p[0] >= p[1])
            {
                return Err(Failure::Invalid);
            }
            if rules[r].insert(key, frag).is_some() {
                return Err(Failure::Invalid);
            }
        }
        let mut contractions = BTreeMap::new();
        for (pattern, pair) in s.contractions {
            if !(3..=7).contains(&pattern.len())
                || pattern.first().map(String::as_str) != Some("@N")
                || pattern.last().map(String::as_str) != Some("@N")
                || pattern[1..pattern.len() - 1]
                    .iter()
                    .any(|w| !literals.contains(w))
                || !pair.0.starts_with("nmod.")
                || !role(&pair.0)
                || !matches!(pair.1.as_str(), "noun" | "def")
                || contractions.insert(pattern, pair).is_some()
            {
                return Err(Failure::Invalid);
            }
        }
        let mut subgraphs = Subgraphs::new();
        for (pattern, fragment) in s.subgraphs {
            if !(3..=12).contains(&pattern.len())
                || pattern[0] != "@N"
                || pattern.iter().any(|w| !valid(w))
                || fragment.is_empty()
                || fragment.len() > 32
                || fragment.windows(2).any(|p| p[0] >= p[1])
                || contractions.contains_key(&pattern)
            {
                return Err(Failure::Invalid);
            }
            let nodes: BTreeSet<_> = pattern
                .iter()
                .enumerate()
                .filter(|(_, w)| slot(w))
                .map(|(i, _)| i)
                .collect();
            if nodes.len() < 2
                || nodes.len() > 5
                || fragment.iter().any(|(x, r, y)| {
                    !nodes.contains(x)
                        || !role(r)
                        || (*y < 0 && *y != -1)
                        || (*y >= 0 && (!nodes.contains(&(*y as usize)) || *x == *y as usize))
                        || (*x == 0 && *y < 0)
                })
                || nodes
                    .iter()
                    .any(|i| !fragment.iter().any(|(x, _, y)| x == i || *y == *i as i16))
            {
                return Err(Failure::Invalid);
            }
            // All removed nodes must be connected to the retained boundary.
            let mut linked = BTreeSet::from([0usize]);
            for _ in 0..nodes.len() {
                for (x, _, y) in &fragment {
                    if *y >= 0 {
                        let d = *y as usize;
                        if linked.contains(x) || linked.contains(&d) {
                            linked.insert(*x);
                            linked.insert(d);
                        }
                    }
                }
            }
            if linked != nodes || subgraphs.insert(pattern, fragment).is_some() {
                return Err(Failure::Invalid);
            }
        }
        Ok(Self {
            lexicon: s.lexicon,
            literals,
            rules,
            contractions,
            subgraphs,
        })
    }
    pub fn parse(&self, text: &str) -> Result<Option<Graph>, Failure> {
        if text.len() > 8192 {
            return Err(Failure::Budget);
        }
        let words: Vec<_> = text.split_whitespace().collect();
        if words.len() > MAX_TOKENS {
            return Err(Failure::Budget);
        }
        if !self.subgraphs.is_empty()
            && let Some(g) = self.parse_contracted(&words, true)?
        {
            return Ok(Some(g));
        }
        if !self.contractions.is_empty()
            && let Some(g) = self.parse_contracted(&words, false)?
        {
            return Ok(Some(g));
        }
        self.parse_core(&words)
    }
    fn parse_contracted(
        &self,
        words: &[&str],
        include_subgraphs: bool,
    ) -> Result<Option<Graph>, Failure> {
        let mut shape = Vec::with_capacity(words.len());
        let mut lexicon = BTreeMap::new();
        for (i, w) in words.iter().enumerate() {
            if let Some((k, v)) = self.lexicon.get(*w) {
                shape.push(format!("@{k}"));
                lexicon.insert(i, (k.clone(), v.clone()));
            } else if self.literals.contains(*w) {
                shape.push((*w).to_owned());
            } else {
                return Ok(None);
            }
        }
        let mut ids: Vec<_> = (0..words.len()).collect();
        let mut edges = BTreeSet::new();
        // Each contraction strictly shrinks the sequence. Rightmost first
        // preserves nested attachment; stable original indices survive.
        loop {
            let mut found = None;
            'scan: for start in (0..ids.len()).rev() {
                if shape[ids[start]] != "@N" {
                    continue;
                }
                for width in (3..=if include_subgraphs { 12 } else { 7 }).rev() {
                    let end = start + width;
                    if end > ids.len() {
                        continue;
                    }
                    let pattern: Vec<_> =
                        ids[start..end].iter().map(|&i| shape[i].clone()).collect();
                    let subgraph = if include_subgraphs {
                        self.subgraphs.get(&pattern)
                    } else {
                        None
                    };
                    let pair = self.contractions.get(&pattern);
                    if subgraph.is_some() || pair.is_some() {
                        found = Some((start, end, subgraph, pair));
                        break 'scan;
                    }
                }
            }
            let Some((start, end, subgraph, pair)) = found else {
                break;
            };
            if let Some(fragment) = subgraph {
                for (x, r, y) in fragment {
                    edges.insert((
                        ids[start + x],
                        r.clone(),
                        if *y < 0 {
                            -1
                        } else {
                            ids[start + *y as usize] as i16
                        },
                    ));
                }
            } else if let Some(pair) = pair {
                let src = ids[start];
                let dst = ids[end - 1];
                edges.insert((src, pair.0.clone(), dst as i16));
                edges.insert((dst, pair.1.clone(), -1));
            }
            ids.drain(start + 1..end);
        }
        if edges.is_empty() {
            return Ok(None);
        }
        let reduced: Vec<_> = ids.iter().map(|&i| words[i]).collect();
        let Some(core) = self.parse_core(&reduced)? else {
            return Ok(None);
        };
        for (x, r, y) in core.edges {
            edges.insert((ids[x], r, if y < 0 { -1 } else { ids[y as usize] as i16 }));
        }
        if lexicon
            .keys()
            .any(|i| !ids.contains(i) && !edges.iter().any(|(x, _, y)| x == i || *y == *i as i16))
        {
            return Ok(None);
        }
        Ok(Some(Graph {
            lexicon,
            edges: edges.into_iter().collect(),
        }))
    }
    fn parse_core(&self, words: &[&str]) -> Result<Option<Graph>, Failure> {
        let mut shape = Vec::with_capacity(words.len());
        let mut lexicon = BTreeMap::new();
        let mut ids = Vec::new();
        for (i, w) in words.iter().enumerate() {
            if let Some((k, v)) = self.lexicon.get(*w) {
                shape.push(format!("@{k}"));
                ids.push(i);
                lexicon.insert(i, (k.clone(), v.clone()));
            } else if self.literals.contains(*w) {
                shape.push((*w).to_owned());
            } else {
                return Ok(None);
            }
        }
        if ids.is_empty() {
            return Ok(None);
        }
        let mut edges = BTreeSet::new();
        for (at, &i) in ids.iter().enumerate() {
            if shape[i] == "@P" {
                continue;
            }
            let mut found = None;
            for r in (1..=6).rev() {
                let key = (
                    shape[i.saturating_sub(r)..i].to_vec(),
                    shape[i].clone(),
                    shape[i + 1..(i + 1 + r).min(shape.len())].to_vec(),
                    i < r,
                    shape.len() - i - 1 < r,
                );
                if let Some(v) = self.rules[r].get(&key) {
                    found = Some(v);
                    break;
                }
            }
            let Some(fragment) = found else {
                return Ok(None);
            };
            for (role, offset) in fragment {
                let dst = if *offset == -999 {
                    -1
                } else {
                    let Some(j) = at
                        .checked_add_signed(isize::from(*offset))
                        .and_then(|j| ids.get(j))
                    else {
                        return Ok(None);
                    };
                    if *j == i {
                        return Ok(None);
                    }
                    *j as i16
                };
                edges.insert((i, role.clone(), dst));
            }
        }
        Ok(Some(Graph {
            lexicon,
            edges: edges.into_iter().collect(),
        }))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn binds_new_words_without_copying_old_entities() {
        let b=br#"{"version":1,"lexicon":{"Alice":["P","Alice"],"Bob":["P","Bob"],"sees":["V","see"]},"literals":["."],"rules":[[1,[["@P"],"@V",["@P"],false,false],[["agent",-1],["theme",1]]]]}"#;
        let bank = GraphBank::restore(b).unwrap();
        let g = bank.parse("Bob sees Alice .").unwrap().unwrap();
        assert_eq!(
            g.edges,
            vec![(1, "agent".into(), 0), (1, "theme".into(), 2)]
        );
        assert_eq!(g.lexicon[&0].1, "Bob");
        assert!(bank.parse("Bob sees Unknown .").unwrap().is_none());
        assert!(GraphBank::restore(&b[..b.len() - 1]).is_err());
    }
}
