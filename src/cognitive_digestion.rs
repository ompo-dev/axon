//! Discrete candidate associations digested from foreign weights.
//! Association is not a factual predicate. No teacher model is loaded.
use crate::cognitive_hierarchy::Failure;
use serde::Deserialize;
use std::collections::HashMap;
const MAX_WORDS: usize = 65535;
const DEGREE: usize = 12;

pub struct Digestion {
    source: [u8; 32],
    words: Vec<String>,
    ids: HashMap<String, u16>,
    edges: Vec<[u16; DEGREE]>,
}
impl Digestion {
    pub fn restore(mut data: &[u8]) -> Result<Self, Failure> {
        if data.len() > 4 * 1024 * 1024 {
            return Err(Failure::Budget);
        }
        fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], Failure> {
            if n > data.len() {
                return Err(Failure::Invalid);
            }
            let (a, b) = data.split_at(n);
            *data = b;
            Ok(a)
        }
        if take(&mut data, 8)? != b"AXDG0001" {
            return Err(Failure::Invalid);
        }
        let source = take(&mut data, 32)?
            .try_into()
            .map_err(|_| Failure::Invalid)?;
        let n = u16::from_le_bytes(take(&mut data, 2)?.try_into().unwrap()) as usize;
        if !(DEGREE + 1..=MAX_WORDS).contains(&n) {
            return Err(Failure::Invalid);
        }
        let mut words = Vec::with_capacity(n);
        let mut ids = HashMap::with_capacity(n);
        let mut edges = Vec::with_capacity(n);
        for i in 0..n {
            let len = take(&mut data, 1)?[0] as usize;
            if len == 0 || len > 160 {
                return Err(Failure::Invalid);
            }
            let word = std::str::from_utf8(take(&mut data, len)?)
                .map_err(|_| Failure::Invalid)?
                .to_owned();
            if !word.chars().all(char::is_alphabetic)
                || ids.insert(word.clone(), i as u16).is_some()
            {
                return Err(Failure::Invalid);
            }
            words.push(word);
            let mut row = [0u16; DEGREE];
            for j in 0..DEGREE {
                let v = u16::from_le_bytes(take(&mut data, 2)?.try_into().unwrap());
                if v as usize >= n || v as usize == i || row[..j].contains(&v) {
                    return Err(Failure::Invalid);
                }
                row[j] = v;
            }
            edges.push(row);
        }
        if !data.is_empty() {
            return Err(Failure::Invalid);
        }
        Ok(Self {
            source,
            words,
            ids,
            edges,
        })
    }
    pub fn source(&self) -> &[u8; 32] {
        &self.source
    }
    pub fn len(&self) -> usize {
        self.words.len()
    }
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
    pub fn related(&self, word: &str) -> Option<impl Iterator<Item = &str>> {
        let i = *self.ids.get(word)? as usize;
        Some(
            self.edges[i]
                .iter()
                .map(|&j| self.words[j as usize].as_str()),
        )
    }
    pub fn association(&self, a: &str, b: &str) -> Option<f64> {
        let i = *self.ids.get(a)?;
        let j = *self.ids.get(b)?;
        let x = &self.edges[i as usize];
        let y = &self.edges[j as usize];
        let shared = x.iter().filter(|v| y.contains(v)).count();
        Some(
            shared as f64 / (2 * DEGREE - shared) as f64
                + f64::from(x.contains(&j))
                + f64::from(y.contains(&i)),
        )
    }
}
/// Directional associations extracted offline; candidate lists are not
/// validated facts. The session retains only the explicitly chosen relation.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RelationSnapshot {
    source_sha: String,
    edges: Vec<(String, String, Vec<String>)>,
}
pub struct Relations {
    source: String,
    edges: HashMap<(String, String), Vec<String>>,
}
impl Relations {
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > 4 * 1024 * 1024 {
            return Err(Failure::Budget);
        }
        let snapshot: RelationSnapshot =
            serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        if snapshot.source_sha.len() != 64
            || !snapshot.source_sha.bytes().all(|x| x.is_ascii_hexdigit())
            || snapshot.edges.len() > 65535
        {
            return Err(Failure::Invalid);
        }
        let mut edges = HashMap::new();
        let valid = |s: &str| !s.is_empty() && s.len() <= 160 && !s.chars().any(char::is_control);
        for (r, w, v) in snapshot.edges {
            if !valid(&r)
                || !valid(&w)
                || v.is_empty()
                || v.len() > 5
                || v.iter().any(|s| !valid(s))
                || v.iter().enumerate().any(|(i, s)| v[..i].contains(s))
                || edges.insert((r, w), v).is_some()
            {
                return Err(Failure::Invalid);
            }
        }
        Ok(Self {
            source: snapshot.source_sha,
            edges,
        })
    }
    pub fn source(&self) -> &str {
        &self.source
    }
    pub fn candidates(&self, relation: &str, word: &str) -> Option<&[String]> {
        self.edges
            .get(&(relation.to_owned(), word.to_owned()))
            .map(Vec::as_slice)
    }
    pub fn session(&self) -> RelationSession<'_> {
        RelationSession {
            graph: self,
            focus: None,
        }
    }
}
pub struct RelationSession<'a> {
    graph: &'a Relations,
    focus: Option<String>,
}
impl<'a> RelationSession<'a> {
    pub fn query(&mut self, relation: Option<&str>, subject: &str) -> Option<&'a [String]> {
        if let Some(r) = relation {
            self.focus = None;
            let result = self.graph.candidates(r, subject)?;
            self.focus = Some(r.to_owned());
            Some(result)
        } else {
            self.graph.candidates(self.focus.as_deref()?, subject)
        }
    }
    pub fn reset(&mut self) {
        self.focus = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn relation_context_and_reset() {
        let bytes = format!(
            r#"{{"source_sha":"{}","edges":[["r","a",["b"]],["r","c",["d"]]]}}"#,
            "0".repeat(64)
        );
        let r = Relations::restore(bytes.as_bytes()).unwrap();
        let mut s = r.session();
        assert!(s.query(None, "a").is_none());
        assert_eq!(s.query(Some("r"), "a").unwrap(), ["b"]);
        assert_eq!(s.query(None, "c").unwrap(), ["d"]);
        s.reset();
        assert!(s.query(None, "c").is_none());
        assert!(s.query(Some("absent"), "a").is_none());
        assert!(s.query(None, "c").is_none());
    }
    #[test]
    fn bounded_restore_and_unknown() {
        let mut b = b"AXDG0001".to_vec();
        b.extend([0; 32]);
        b.extend(13u16.to_le_bytes());
        for i in 0..13u16 {
            b.extend([1, b'a' + i as u8]);
            for j in 0..13u16 {
                if i != j {
                    b.extend(j.to_le_bytes());
                }
            }
        }
        let d = Digestion::restore(&b).unwrap();
        assert_eq!(d.len(), 13);
        assert_eq!(d.related("a").unwrap().count(), 12);
        assert!(d.related("unknown").is_none());
        assert!(d.association("a", "b").unwrap() > 2.);
        b.pop();
        assert!(Digestion::restore(&b).is_err());
    }
}
