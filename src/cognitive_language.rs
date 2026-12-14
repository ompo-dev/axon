//! Bounded execution of acquired literal-to-action compositions. Learning
//! takes place in the separate induction lab; this is not a generative LLM.
use crate::cognitive_hierarchy::Failure;
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet, HashMap};

const MAX_COMMAND: usize = 512;
const MAX_STEPS: usize = 256;
const MAX_RULES: usize = 256;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    atoms: BTreeMap<String, Vec<String>>,
    unary: Vec<(String, String, Vec<Option<String>>)>,
    binary: BTreeMap<String, String>,
    scoped: bool,
}
struct Unary {
    prefix: bool,
    affix: String,
    template: Vec<Option<u8>>,
}
pub struct Language {
    atoms: BTreeMap<String, Vec<u8>>,
    unary: Vec<Unary>,
    binary: BTreeMap<String, bool>,
    symbols: Vec<String>,
}
impl Language {
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > 65536 {
            return Err(Failure::Budget);
        }
        let s: Snapshot = serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        if !s.scoped
            || s.atoms.len() + s.unary.len() + s.binary.len() > MAX_RULES
            || s.atoms.is_empty()
        {
            return Err(Failure::Invalid);
        }
        let valid =
            |s: &str| !s.is_empty() && s.len() <= MAX_COMMAND && !s.chars().any(char::is_control);
        if s.atoms
            .iter()
            .any(|(k, v)| !valid(k) || v.is_empty() || v.len() > MAX_STEPS)
            || s.unary.iter().any(|(side, key, v)| {
                !valid(key)
                    || !matches!(side.as_str(), "prefix" | "suffix")
                    || v.is_empty()
                    || v.len() > MAX_STEPS
                    || !v.contains(&None)
            })
            || s.binary
                .iter()
                .any(|(k, v)| !valid(k) || !matches!(v.as_str(), "forward" | "reverse"))
        {
            return Err(Failure::Invalid);
        }
        let symbols: Vec<_> = s
            .atoms
            .values()
            .flatten()
            .chain(s.unary.iter().flat_map(|(_, _, v)| v.iter().flatten()))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        if symbols.is_empty()
            || symbols.len() > 64
            || symbols.iter().any(|x| !valid(x) || x.len() > 64)
        {
            return Err(Failure::Invalid);
        }
        let id = |x: &String| symbols.binary_search(x).unwrap() as u8;
        let atoms = s
            .atoms
            .into_iter()
            .map(|(k, v)| (k, v.iter().map(id).collect()))
            .collect();
        let unary = s
            .unary
            .into_iter()
            .map(|(side, affix, template)| Unary {
                prefix: side == "prefix",
                affix,
                template: template.iter().map(|x| x.as_ref().map(id)).collect(),
            })
            .collect();
        let binary = s
            .binary
            .into_iter()
            .map(|(k, v)| (k, v == "reverse"))
            .collect();
        Ok(Self {
            atoms,
            unary,
            binary,
            symbols,
        })
    }
    pub fn symbols(&self) -> &[String] {
        &self.symbols
    }
    pub fn parse(&self, text: &str) -> Result<Option<Vec<u8>>, Failure> {
        if text.is_empty() || text.len() > MAX_COMMAND || text.chars().any(char::is_control) {
            return Err(Failure::Invalid);
        }
        self.inner(text, &mut HashMap::new(), &mut 4096, 0)
    }
    fn inner<'a>(
        &self,
        text: &'a str,
        memo: &mut HashMap<&'a str, Option<Vec<u8>>>,
        work: &mut usize,
        depth: usize,
    ) -> Result<Option<Vec<u8>>, Failure> {
        if text.is_empty() {
            return Ok(None);
        }
        if let Some(v) = memo.get(text) {
            return Ok(v.clone());
        }
        if depth >= 64 || *work == 0 {
            return Err(Failure::Budget);
        }
        *work -= 1;
        if let Some(v) = self.atoms.get(text) {
            return Ok(Some(v.clone()));
        }
        let mut result: Option<Vec<u8>> = None;
        let mut ambiguous = false;
        let mut admit = |v: Vec<u8>| -> Result<(), Failure> {
            if v.len() > MAX_STEPS {
                return Err(Failure::Budget);
            }
            if result.as_ref().is_some_and(|p| p != &v) {
                ambiguous = true;
            } else {
                result = Some(v);
            }
            Ok(())
        };
        if !self.binary.keys().any(|k| text.contains(k)) {
            for r in &self.unary {
                let child = if r.prefix {
                    text.strip_prefix(&r.affix)
                } else {
                    text.strip_suffix(&r.affix)
                };
                let Some(child) = child else { continue };
                if let Some(v) = self.inner(child, memo, work, depth + 1)? {
                    let mut out = Vec::new();
                    for a in &r.template {
                        if let Some(a) = a {
                            out.push(*a);
                        } else {
                            out.extend_from_slice(&v);
                        }
                        if out.len() > MAX_STEPS {
                            return Err(Failure::Budget);
                        }
                    }
                    admit(out)?;
                }
            }
        }
        for (sep, reverse) in &self.binary {
            for (i, _) in text.match_indices(sep) {
                let a = self.inner(&text[..i], memo, work, depth + 1)?;
                let b = self.inner(&text[i + sep.len()..], memo, work, depth + 1)?;
                if let (Some(mut a), Some(mut b)) = (a, b) {
                    if *reverse {
                        b.append(&mut a);
                        admit(b)?;
                    } else {
                        a.append(&mut b);
                        admit(a)?;
                    }
                }
            }
        }
        if ambiguous {
            result = None;
        }
        memo.insert(text, result.clone());
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn executes_learned_slots_and_refuses_unknown() {
        let s=br#"{"atoms":{"mip":["A"],"zog":["B"]},"unary":[["suffix"," du",[null,null]]],"binary":{" ve ":"reverse"},"scoped":true}"#;
        let l = Language::restore(s).unwrap();
        assert_eq!(l.parse("mip ve zog du"), Ok(Some(vec![1, 1, 0])));
        assert_eq!(l.parse("unseen"), Ok(None));
        assert!(l.parse(&"x".repeat(513)).is_err());
        assert!(Language::restore(b"{}").is_err());
    }
}
