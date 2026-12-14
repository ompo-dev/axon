//! Acquired local graph fragments, not a general-purpose truth engine.
//! Logical forms are supplied during offline acquisition; inference sees text.
use crate::cognitive_hierarchy::Failure;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
const MAX_TOKENS: usize = 128;
const MAX_BYTES: usize = 2 * 1024 * 1024;
type Context = (Vec<String>, String, Vec<String>, bool, bool);
type Fragment = Vec<(String, i16)>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u8,
    lexicon: BTreeMap<String, (String, String)>,
    literals: Vec<String>,
    rules: Vec<(usize, Context, Fragment)>,
}
pub struct GraphBank {
    lexicon: BTreeMap<String, (String, String)>,
    literals: BTreeSet<String>,
    rules: [BTreeMap<Context, Fragment>; 7],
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
        if s.version != 1
            || s.lexicon.is_empty()
            || s.lexicon.len() > 4096
            || s.literals.len() > 1024
            || s.rules.len() > 16384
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
        Ok(Self {
            lexicon: s.lexicon,
            literals,
            rules,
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
