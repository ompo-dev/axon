//! Acquired open-slot linguistic frames. Returns a proposed relation and
//! subject, not a fact. Current corpus supplies an explicit [mask] marker.
use crate::cognitive_hierarchy::Failure;
use std::collections::{BTreeMap, BTreeSet};

type Shape = (usize, usize);
type Rule = (Vec<String>, String, usize);
pub struct FrameBank {
    groups: BTreeMap<Shape, BTreeMap<Vec<String>, String>>,
    shapes: Vec<Shape>,
}
/// A relation query grounded in the caller's subject. Matching statements
/// are reported verbatim as evidence; no claim of external factual truth.
pub struct ReportQuery {
    patterns: Vec<(Vec<String>, Vec<String>)>,
}
impl ReportQuery {
    pub fn extract(&self, text: &str) -> Option<String> {
        if text.len() > 8192 {
            return None;
        }
        let q = words(text);
        if q.len() > 128 || q.iter().any(|v| v == "[mask]") {
            return None;
        }
        let mut hits = BTreeSet::new();
        let mut best = 0;
        for (a, b) in &self.patterns {
            let score = a.len() + b.len();
            if score < best || q.len() <= score || !q.starts_with(a) || !q.ends_with(b) {
                continue;
            }
            let v = &q[a.len()..q.len() - b.len()];
            // Do not let an arbitrarily long tail become an answer.
            if v.len() > 16 {
                continue;
            }
            if score > best {
                hits.clear();
                best = score;
            }
            hits.insert(v.join(" "));
        }
        (hits.len() == 1).then(|| hits.into_iter().next().unwrap())
    }
}
fn words(s: &str) -> Vec<String> {
    let lower = s.to_lowercase().replace('ß', "ss");
    let mut out = Vec::new();
    let mut word = String::new();
    let flush = |out: &mut Vec<String>, word: &mut String| {
        if !word.is_empty() {
            out.push(std::mem::take(word));
        }
    };
    // Split the marker before scanning alphanumeric spans.
    let mut parts = lower.split("[mask]").peekable();
    while let Some(part) = parts.next() {
        for c in part.chars() {
            if c.is_alphanumeric() {
                word.push(c);
            } else {
                flush(&mut out, &mut word);
            }
        }
        flush(&mut out, &mut word);
        if parts.peek().is_some() {
            out.push("[mask]".into());
        }
    }
    out
}
impl FrameBank {
    pub fn report_query(&self, text: &str) -> Result<Option<ReportQuery>, Failure> {
        let Some((relation, subject)) = self.parse(text)? else {
            return Ok(None);
        };
        let subject = words(&subject);
        let mut patterns = Vec::new();
        for (&(a, _), group) in &self.groups {
            for (key, rel) in group {
                if rel != &relation {
                    continue;
                }
                let filled: Vec<_> = key[..a]
                    .iter()
                    .chain(&subject)
                    .chain(&key[a..])
                    .cloned()
                    .collect();
                let i = filled.iter().position(|v| v == "[mask]").unwrap();
                patterns.push((filled[..i].to_vec(), filled[i + 1..].to_vec()));
            }
        }
        Ok(Some(ReportQuery { patterns }))
    }
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > 1024 * 1024 {
            return Err(Failure::Budget);
        }
        let rules: Vec<Rule> = serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        if rules.is_empty() || rules.len() > 16384 {
            return Err(Failure::Invalid);
        }
        let mut groups = BTreeMap::<Shape, BTreeMap<Vec<String>, String>>::new();
        for (p, rel, support) in rules {
            if p.len() < 3
                || p.len() > 128
                || support == 0
                || support > 1_000_000
                || rel.is_empty()
                || rel.len() > 128
                || !rel.chars().all(char::is_alphanumeric)
                || p.iter().any(|s| {
                    s.is_empty()
                        || s.len() > 160
                        || (!matches!(s.as_str(), "@" | "[mask]")
                            && !s.chars().all(char::is_alphanumeric))
                })
                || p.iter().filter(|s| s.as_str() == "@").count() != 1
                || p.iter().filter(|s| s.as_str() == "[mask]").count() != 1
            {
                return Err(Failure::Invalid);
            }
            let i = p.iter().position(|s| s == "@").unwrap();
            let shape = (i, p.len() - i - 1);
            let key = p.into_iter().filter(|s| s != "@").collect();
            if groups.entry(shape).or_default().insert(key, rel).is_some() {
                return Err(Failure::Invalid);
            }
        }
        let mut shapes: Vec<_> = groups.keys().copied().collect();
        shapes.sort_unstable_by_key(|&(a, b)| std::cmp::Reverse(a + b));
        Ok(Self { groups, shapes })
    }
    pub fn parse(&self, text: &str) -> Result<Option<(String, String)>, Failure> {
        if text.len() > 8192 {
            return Err(Failure::Budget);
        }
        let q = words(text);
        if q.len() > 128 || q.iter().filter(|s| s.as_str() == "[mask]").count() != 1 {
            return Ok(None);
        }
        let mut specificity = None;
        let mut hits = BTreeSet::new();
        for &(a, b) in &self.shapes {
            if specificity.is_some_and(|s| s > a + b) {
                break;
            }
            if q.len() <= a + b {
                continue;
            }
            let value = &q[a..q.len() - b];
            if value.iter().any(|s| s == "[mask]") {
                continue;
            }
            let key: Vec<_> = q[..a].iter().chain(&q[q.len() - b..]).cloned().collect();
            if let Some(rel) = self.groups[&(a, b)].get(&key) {
                specificity = Some(a + b);
                hits.insert((rel.clone(), value.join(" ")));
            }
        }
        Ok((hits.len() == 1).then(|| hits.into_iter().next().unwrap()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn acquired_slots_are_open_and_ambiguities_rejected() {
        let p = FrameBank::restore(
            br#"[[["a","@","has","[mask]"],"HasA",3],[["a","@","has","a","[mask]"],"HasA",3]]"#,
        )
        .unwrap();
        assert_eq!(
            p.parse("A blue animal has a [MASK].").unwrap(),
            Some(("HasA".into(), "blue animal".into()))
        );
        assert_eq!(p.parse("No marker").unwrap(), None);
        let p = FrameBank::restore(
            br#"[[["a","@","has","[mask]"],"HasA",3],[["a","blue","@","[mask]"],"Other",3]]"#,
        )
        .unwrap();
        assert_eq!(p.parse("A blue animal has [MASK]").unwrap(), None);
        assert!(FrameBank::restore(br#"[[["@","@","[mask]"],"x",1]]"#).is_err());
    }
    #[test]
    fn reports_cross_frame_and_respect_subject() {
        let p=FrameBank::restore(br#"[[["a","@","has","[mask]"],"HasA",3],[["[mask]","belongs","to","a","@"],"HasA",3]]"#).unwrap();
        let q = p
            .report_query("A blue animal has [MASK].")
            .unwrap()
            .unwrap();
        assert_eq!(q.extract("Two eyes belong to a blue animal."), None);
        assert_eq!(
            q.extract("Two eyes belongs to a blue animal."),
            Some("two eyes".into())
        );
        assert_eq!(q.extract("A red animal has horns."), None);
        assert_eq!(q.extract("A blue animal has [MASK]."), None);
    }
}
