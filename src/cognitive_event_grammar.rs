//! Bounded interpreter of acquired episodic frames.
//! No predefined entity names, verbs, locations or pronouns.
use crate::cognitive_hierarchy::Failure;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};

const ENTITY: &str = "@entity";
const VALUE: &str = "@value";
const MAX_STATE: usize = 4096;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Grammar {
    question: Vec<String>,
    explicit: Vec<Vec<String>>,
    implicit: Vec<Vec<String>>,
    entities: Vec<String>,
    values: Vec<String>,
    policy: String,
}
fn valid(s: &str) -> bool {
    !s.is_empty() && s.len() <= 160 && !s.chars().any(|c| c.is_control() || c.is_whitespace())
}
fn parse<'a>(p: &[String], words: &[&'a str]) -> Option<(Option<&'a str>, Option<&'a str>)> {
    if p.len() != words.len() {
        return None;
    }
    let (mut e, mut v) = (None, None);
    for (a, &b) in p.iter().zip(words) {
        match a.as_str() {
            ENTITY => e = Some(b),
            VALUE => v = Some(b),
            other if other == b => (),
            _ => return None,
        }
    }
    Some((e, v))
}
fn sentence(text: &str) -> Result<Vec<&str>, Failure> {
    if text.is_empty() || text.len() > 4096 {
        return Err(Failure::Budget);
    }
    let words: Vec<_> = text
        .trim()
        .trim_end_matches(['.', '?'])
        .split_whitespace()
        .collect();
    if words.is_empty()
        || words.len() > 128
        || words
            .iter()
            .any(|s| !valid(s) || matches!(*s, ENTITY | VALUE))
    {
        return Err(Failure::Invalid);
    }
    Ok(words)
}
impl Grammar {
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > 65536 {
            return Err(Failure::Budget);
        }
        let g: Self = serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        let check = |p: &[String], e: usize, v: usize| {
            !p.is_empty()
                && p.len() <= 128
                && p.iter().all(|s| valid(s))
                && p.iter().filter(|s| s.as_str() == ENTITY).count() == e
                && p.iter().filter(|s| s.as_str() == VALUE).count() == v
        };
        if !check(&g.question, 1, 0)
            || g.explicit.is_empty()
            || g.explicit.len() + g.implicit.len() > 512
            || g.explicit.iter().any(|p| !check(p, 1, 1))
            || g.implicit.iter().any(|p| !check(p, 0, 1))
            || !matches!(
                g.policy.as_str(),
                "last-write" | "first-write" | "explicit-only"
            )
            || g.entities.len() + g.values.len() > 4096
            || g.entities.iter().chain(&g.values).any(|s| !valid(s))
        {
            return Err(Failure::Invalid);
        }
        Ok(g)
    }
    pub fn session(&self) -> Session<'_> {
        Session {
            grammar: self,
            focus: None,
            state: BTreeMap::new(),
        }
    }
}
pub struct Session<'a> {
    grammar: &'a Grammar,
    focus: Option<String>,
    state: BTreeMap<String, String>,
}
impl Session<'_> {
    pub fn reset(&mut self) {
        self.state.clear();
        self.focus = None;
    }
    pub fn observe(&mut self, text: &str) -> Result<bool, Failure> {
        let words = sentence(text)?;
        let mut matches = BTreeSet::new();
        for p in &self.grammar.explicit {
            if let Some((Some(e), Some(v))) = parse(p, &words) {
                matches.insert((e, v, true));
            }
        }
        if self.grammar.policy != "explicit-only"
            && let Some(f) = self.focus.as_deref()
        {
            for p in &self.grammar.implicit {
                if let Some((None, Some(v))) = parse(p, &words) {
                    matches.insert((f, v, false));
                }
            }
        }
        if matches.len() != 1 {
            self.focus = None;
            return Ok(false);
        }
        let (e, v, explicit) = matches.into_iter().next().unwrap();
        if self.state.len() >= MAX_STATE && !self.state.contains_key(e) {
            return Err(Failure::Budget);
        }
        let (e, v) = (e.to_owned(), v.to_owned());
        if explicit {
            self.focus = Some(e.clone());
        }
        if self.grammar.policy != "first-write" || !self.state.contains_key(&e) {
            self.state.insert(e, v);
        }
        Ok(true)
    }
    pub fn ask(&self, text: &str) -> Result<Option<&str>, Failure> {
        let words = sentence(text)?;
        Ok(parse(&self.grammar.question, &words)
            .and_then(|(e, _)| self.state.get(e?).map(String::as_str)))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn new_entities_revision_focus_and_reset() {
        let g=Grammar::restore(br#"{"question":["q","@entity"],"explicit":[["@entity","r","@value"]],"implicit":[["s","@value"]],"entities":[],"values":[],"policy":"last-write"}"#).unwrap();
        let mut s = g.session();
        assert!(s.observe("alpha r beta").unwrap());
        assert!(s.observe("s gamma").unwrap());
        assert_eq!(s.ask("q alpha").unwrap(), Some("gamma"));
        assert!(!s.observe("unrecognized").unwrap());
        assert!(!s.observe("s delta").unwrap());
        assert_eq!(s.ask("q alpha").unwrap(), Some("gamma"));
        s.reset();
        assert_eq!(s.ask("q alpha").unwrap(), None);
        assert!(Grammar::restore(b"{}").is_err());
    }
}
