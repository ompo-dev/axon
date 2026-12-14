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
// Compositional extension: reuse the acquired movement grammar and bind
// objects to entities or fixed locations. The operation family is supplied
// by the developer; its assignment to acquired frames is learned offline.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelationalProgram {
    patterns: Vec<Vec<String>>,
    ops: Vec<u8>,
    questions: BTreeMap<String, Vec<String>>,
    count: BTreeMap<usize, String>,
    empty: String,
}
const RECEIVER: &str = "@receiver";
const MAX_OBJECTS: usize = 256;
const MAX_HISTORY: usize = 65536;
type ProjectionRule = (Vec<String>, (Vec<usize>, usize, bool));
pub struct ProjectionProgram(Vec<ProjectionRule>);
impl ProjectionProgram {
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > 65536 {
            return Err(Failure::Budget);
        }
        let rules: Vec<ProjectionRule> =
            serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        if rules.is_empty() || rules.len() > 128 {
            return Err(Failure::Invalid);
        }
        let mut patterns = BTreeSet::new();
        for (p, (bound, out, _)) in &rules {
            if p.is_empty()
                || p.len() > 128
                || p.iter().any(|s| {
                    !valid(s) || (s.starts_with('@') && !matches!(s.as_str(), "@0" | "@1"))
                })
                || !patterns.insert(p)
                || bound.is_empty()
                || bound.len() > 2
                || bound.len() != p.iter().filter(|s| s.starts_with('@')).count()
                || *out >= 3
                || bound.contains(out)
                || bound.iter().any(|&v| v >= 3)
                || bound.iter().collect::<BTreeSet<_>>().len() != bound.len()
            {
                return Err(Failure::Invalid);
            }
        }
        Ok(Self(rules))
    }
}
struct ProjectionValue {
    value: String,
    ambiguous: bool,
}
type ProjectionIndex = BTreeMap<(usize, Vec<String>), ProjectionValue>;
fn slots<'a>(p: &[String], w: &[&'a str]) -> Option<[Option<&'a str>; 3]> {
    if p.len() != w.len() {
        return None;
    }
    let mut out = [None; 3];
    for (a, &b) in p.iter().zip(w) {
        let i = match a.as_str() {
            ENTITY => 0,
            VALUE => 1,
            RECEIVER => 2,
            v if v == b => continue,
            _ => return None,
        };
        if out[i].is_some_and(|v| v != b) {
            return None;
        }
        out[i] = Some(b);
    }
    Some(out)
}
impl RelationalProgram {
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() > 65536 {
            return Err(Failure::Budget);
        }
        let p: Self = serde_json::from_slice(bytes).map_err(|_| Failure::Invalid)?;
        let check = |v: &[String], e: usize, a: usize, r: usize| {
            !v.is_empty()
                && v.len() <= 128
                && v.iter().all(|s| valid(s))
                && v.iter().filter(|s| s.as_str() == ENTITY).count() == e
                && v.iter().filter(|s| s.as_str() == VALUE).count() == a
                && v.iter().filter(|s| s.as_str() == RECEIVER).count() == r
        };
        if p.patterns.is_empty()
            || p.patterns.len() > 512
            || p.patterns.len() != p.ops.len()
            || p.questions.len() != 4
            || p.count.len() > MAX_OBJECTS + 1
            || !valid(&p.empty)
            || p.count.iter().any(|(&n, s)| n > MAX_OBJECTS || !valid(s))
        {
            return Err(Failure::Invalid);
        }
        for (v, &op) in p.patterns.iter().zip(&p.ops) {
            if op > 3 || !check(v, 1, 1, usize::from(op == 3)) {
                return Err(Failure::Invalid);
            }
        }
        for k in ["object", "chain", "count", "list"] {
            if !p
                .questions
                .get(k)
                .is_some_and(|v| check(v, 1, usize::from(k == "chain"), 0))
            {
                return Err(Failure::Invalid);
            }
        }
        Ok(p)
    }
    pub fn session<'a>(&'a self, parent: &'a Grammar) -> RelationalSession<'a> {
        RelationalSession {
            p: self,
            parent: parent.session(),
            objects: BTreeMap::new(),
            last: BTreeMap::new(),
            previous: BTreeMap::new(),
            projections: None,
            projected: BTreeMap::new(),
            tainted: false,
        }
    }
}
#[derive(Clone)]
enum Binding {
    Held(String),
    Fixed(String),
}
pub struct RelationalSession<'a> {
    p: &'a RelationalProgram,
    parent: Session<'a>,
    objects: BTreeMap<String, Binding>,
    last: BTreeMap<String, String>,
    previous: BTreeMap<(String, String), String>,
    projections: Option<&'a ProjectionProgram>,
    projected: ProjectionIndex,
    tainted: bool,
}
impl<'a> RelationalSession<'a> {
    /// Recognizes the acquired query shape without claiming an answer.
    pub fn supports_question(&self, text: &str) -> bool {
        let Ok(w) = sentence(text) else {
            return false;
        };
        parse(&self.parent.grammar.question, &w).is_some()
            || self.p.questions.values().any(|p| slots(p, &w).is_some())
            || self.projections.is_some_and(|p| {
                p.0.iter().any(|(pat, _)| {
                    pat.len() == w.len()
                        && pat
                            .iter()
                            .zip(&w)
                            .all(|(a, b)| a.starts_with('@') || a == b)
                })
            })
    }
    pub fn with_projections(mut self, p: &'a ProjectionProgram) -> Self {
        self.projections = Some(p);
        self.projected.clear();
        self
    }
    pub fn reset(&mut self) {
        self.parent.reset();
        self.objects.clear();
        self.last.clear();
        self.previous.clear();
        self.projected.clear();
        self.tainted = false;
    }
    fn locate(&self, o: &str) -> Option<&str> {
        match self.objects.get(o)? {
            Binding::Held(e) => self.parent.state.get(e).map(String::as_str),
            Binding::Fixed(v) => Some(v),
        }
    }
    pub fn observe(&mut self, s: &str) -> Result<bool, Failure> {
        if self.tainted {
            return Ok(false);
        }
        let w = sentence(s)?;
        if w.contains(&RECEIVER) {
            return Err(Failure::Invalid);
        }
        let mut candidates = BTreeSet::new();
        for (p, &op) in self.p.patterns.iter().zip(&self.p.ops) {
            if let Some([Some(e), Some(v), r]) = slots(p, &w) {
                candidates.insert((op, e, v, r));
            }
        }
        // A single acquired operation or a movement; reject uncertain
        // observations instead of continuing to answer from stale state.
        let movement = self
            .parent
            .grammar
            .explicit
            .iter()
            .any(|p| parse(p, &w).is_some())
            || (self.parent.focus.is_some()
                && self
                    .parent
                    .grammar
                    .implicit
                    .iter()
                    .any(|p| parse(p, &w).is_some()));
        if candidates.len() + usize::from(movement) != 1 {
            self.tainted = true;
            return Ok(false);
        }
        if movement {
            if !self.parent.observe(s)? {
                self.tainted = true;
                return Ok(false);
            }
        } else {
            let (op, e, v, r) = candidates.into_iter().next().unwrap();
            if !self.objects.contains_key(v) && self.objects.len() >= MAX_OBJECTS {
                self.tainted = true;
                return Err(Failure::Budget);
            }
            match op {
                0 => (),
                1 => {
                    self.objects
                        .insert(v.to_owned(), Binding::Held(e.to_owned()));
                }
                2 => {
                    if let Some(loc) = self.parent.state.get(e) {
                        self.objects
                            .insert(v.to_owned(), Binding::Fixed(loc.clone()));
                    } else {
                        self.objects.remove(v);
                    }
                }
                3 => {
                    let receiver = r.ok_or(Failure::Invalid)?;
                    if let Some(p) = self.projections {
                        let event = [e, v, receiver];
                        for (i, (_, (bound, out, last))) in p.0.iter().enumerate() {
                            let key = (i, bound.iter().map(|&j| event[j].to_owned()).collect());
                            if self.projected.len() >= MAX_HISTORY
                                && !self.projected.contains_key(&key)
                            {
                                self.tainted = true;
                                return Err(Failure::Budget);
                            }
                            let answer = event[*out];
                            self.projected
                                .entry(key)
                                .and_modify(|x| {
                                    x.ambiguous |= x.value != answer;
                                    if *last {
                                        x.value = answer.to_owned();
                                    }
                                })
                                .or_insert_with(|| ProjectionValue {
                                    value: answer.to_owned(),
                                    ambiguous: false,
                                });
                        }
                    }
                    self.objects
                        .insert(v.to_owned(), Binding::Held(receiver.to_owned()));
                }
                _ => return Err(Failure::Invalid),
            }
        }
        let changed: Vec<_> = self
            .objects
            .keys()
            .filter_map(|o| {
                let loc = self.locate(o)?;
                if self.last.get(o).is_some_and(|x| x == loc) {
                    None
                } else {
                    Some((o.clone(), loc.to_owned()))
                }
            })
            .collect();
        for (o, loc) in changed {
            if let Some(old) = self.last.insert(o.clone(), loc.clone()) {
                let key = (o, loc);
                if self.previous.len() >= MAX_HISTORY && !self.previous.contains_key(&key) {
                    self.tainted = true;
                    return Err(Failure::Budget);
                }
                self.previous.insert(key, old);
            }
        }
        Ok(true)
    }
    pub fn ask(&self, s: &str) -> Result<Option<String>, Failure> {
        if self.tainted {
            return Ok(None);
        }
        let w = sentence(s)?;
        let mut result = BTreeSet::new();
        if let Some((v, ambiguous)) = self.projection(s)? {
            if ambiguous {
                return Ok(None);
            }
            result.insert(v);
        }
        if let Some(v) = self.parent.ask(s)? {
            result.insert(v.to_owned());
        }
        for (k, p) in &self.p.questions {
            let Some([Some(e), v, None]) = slots(p, &w) else {
                continue;
            };
            let value = match k.as_str() {
                "object" => self.locate(e).map(str::to_owned),
                "chain" => {
                    v.and_then(|loc| self.previous.get(&(e.to_owned(), loc.to_owned())).cloned())
                }
                "count" | "list" => {
                    let held: Vec<_> = self
                        .objects
                        .iter()
                        .filter_map(|(o, b)| {
                            matches!(b,Binding::Held(v) if v==e).then_some(o.as_str())
                        })
                        .collect();
                    if k == "count" {
                        self.p.count.get(&held.len()).cloned()
                    } else if held.is_empty() {
                        Some(self.p.empty.clone())
                    } else {
                        Some(held.join(","))
                    }
                }
                _ => None,
            };
            if let Some(v) = value {
                result.insert(v);
            }
        }
        Ok((result.len() == 1).then(|| result.into_iter().next().unwrap()))
    }
    /// The learned temporal convention is preserved, but ambiguity is
    /// reported separately: more than one distinct matching value existed.
    pub fn projection(&self, s: &str) -> Result<Option<(String, bool)>, Failure> {
        if self.tainted {
            return Ok(None);
        }
        let Some(p) = self.projections else {
            return Ok(None);
        };
        let w = sentence(s)?;
        let mut result = None;
        let mut ambiguous = false;
        for (i, (pattern, _)) in p.0.iter().enumerate() {
            if pattern.len() != w.len() {
                continue;
            }
            let mut key = Vec::new();
            let mut matches = true;
            for (a, &b) in pattern.iter().zip(&w) {
                if a.starts_with('@') {
                    key.push(b.to_owned());
                } else if a != b {
                    matches = false;
                    break;
                }
            }
            if !matches {
                continue;
            }
            if let Some(v) = self.projected.get(&(i, key)) {
                if result.as_ref().is_some_and(|x| x != &v.value) {
                    return Ok(None);
                }
                result = Some(v.value.clone());
                ambiguous |= v.ambiguous;
            }
        }
        Ok(result.map(|v| (v, ambiguous)))
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum JoinRule {
    Binary(String, usize, usize, bool),
    Pair(String, usize, usize),
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct JoinProgram {
    facts: Vec<Vec<String>>,
    questions: Vec<Vec<String>>,
    rules: Vec<JoinRule>,
    align: BTreeMap<String, String>,
    inverse: BTreeMap<String, String>,
}
fn join_slots(p: &[String], w: &[&str]) -> Option<Vec<String>> {
    if p.len() != w.len() {
        return None;
    }
    let mut out = Vec::new();
    for (a, &b) in p.iter().zip(w) {
        if a == "@" {
            out.push(b.to_owned());
        } else if a != b {
            return None;
        }
    }
    Some(out)
}
impl JoinProgram {
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() > 65536 {
            return Err(Failure::Budget);
        }
        let p: Self = serde_json::from_slice(b).map_err(|_| Failure::Invalid)?;
        let arity = |v: &[String]| v.iter().filter(|s| s.as_str() == "@").count();
        if p.facts.is_empty()
            || p.facts.len() > 32
            || p.questions.is_empty()
            || p.questions.len() > 32
            || p.questions.len() != p.rules.len()
            || p.align.len() + p.inverse.len() > 512
            || p.align
                .iter()
                .chain(&p.inverse)
                .any(|(a, b)| !valid(a) || !valid(b))
            || p.facts
                .iter()
                .chain(&p.questions)
                .any(|v| v.is_empty() || v.len() > 128 || v.iter().any(|s| !valid(s)))
        {
            return Err(Failure::Invalid);
        }
        for (q, r) in p.questions.iter().zip(&p.rules) {
            match r {
                JoinRule::Binary(k, s, d, _)
                    if k == "binary"
                        && *s < 2
                        && *d < 2
                        && s != d
                        && arity(q) == 2
                        && p.facts.len() == 1
                        && arity(&p.facts[0]) == 3 => {}
                JoinRule::Pair(k, a, b)
                    if matches!(k.as_str(), "class" | "shared")
                        && a != b
                        && arity(q) == 1
                        && p.facts.get(*a).is_some_and(|v| arity(v) == 2)
                        && p.facts.get(*b).is_some_and(|v| arity(v) == 2) => {}
                _ => return Err(Failure::Invalid),
            }
        }
        if p.inverse
            .iter()
            .any(|(a, b)| a == b || p.inverse.get(b) != Some(a))
        {
            return Err(Failure::Invalid);
        }
        Ok(p)
    }
    pub fn session(&self) -> JoinSession<'_> {
        JoinSession {
            program: self,
            facts: vec![BTreeSet::new(); self.facts.len()],
            size: 0,
            tainted: false,
        }
    }
}
pub struct JoinSession<'a> {
    program: &'a JoinProgram,
    facts: Vec<BTreeSet<Vec<String>>>,
    size: usize,
    tainted: bool,
}
impl JoinSession<'_> {
    pub fn reset(&mut self) {
        for f in &mut self.facts {
            f.clear();
        }
        self.size = 0;
        self.tainted = false;
    }
    pub fn observe(&mut self, s: &str) -> Result<bool, Failure> {
        if self.tainted {
            return Ok(false);
        }
        let lower = s.to_lowercase();
        let w = sentence(&lower)?;
        let mut found = self
            .program
            .facts
            .iter()
            .enumerate()
            .filter_map(|(i, p)| join_slots(p, &w).map(|v| (i, v)));
        let Some((i, v)) = found.next() else {
            self.tainted = true;
            return Ok(false);
        };
        if found.next().is_some() {
            self.tainted = true;
            return Ok(false);
        }
        if self.size >= 4096 && !self.facts[i].contains(&v) {
            self.tainted = true;
            return Err(Failure::Budget);
        }
        self.size += usize::from(self.facts[i].insert(v));
        Ok(true)
    }
    pub fn ask(&self, s: &str) -> Result<Vec<String>, Failure> {
        if self.tainted {
            return Ok(Vec::new());
        }
        let lower = s.to_lowercase();
        let w = sentence(&lower)?;
        let mut q = self
            .program
            .questions
            .iter()
            .enumerate()
            .filter_map(|(i, p)| join_slots(p, &w).map(|v| (i, v)));
        let Some((i, v)) = q.next() else {
            return Ok(Vec::new());
        };
        if q.next().is_some() {
            return Ok(Vec::new());
        }
        let mut result = BTreeSet::new();
        let p = self.program;
        match &p.rules[i] {
            JoinRule::Binary(_, sub, rel, reverse) => {
                for f in &self.facts[0] {
                    let d = if *reverse {
                        p.inverse.get(&f[1])
                    } else {
                        Some(&f[1])
                    };
                    if d == Some(&v[*rel]) && f[2] == v[*sub] {
                        result.insert(f[0].clone());
                    }
                    if d.and_then(|d| p.inverse.get(d)) == Some(&v[*rel]) && f[0] == v[*sub] {
                        result.insert(f[2].clone());
                    }
                }
            }
            JoinRule::Pair(k, a, b) => {
                let classes: BTreeSet<_> = self.facts[*a]
                    .iter()
                    .filter(|f| f[0] == v[0])
                    .map(|f| &f[1])
                    .collect();
                if k == "class" {
                    for f in &self.facts[*b] {
                        if classes.contains(p.align.get(&f[0]).unwrap_or(&f[0])) {
                            result.insert(p.align.get(&f[1]).unwrap_or(&f[1]).clone());
                        }
                    }
                } else {
                    let peers: BTreeSet<_> = self.facts[*a]
                        .iter()
                        .filter(|f| classes.contains(&f[1]))
                        .map(|f| &f[0])
                        .collect();
                    for f in &self.facts[*b] {
                        if peers.contains(&f[0]) {
                            result.insert(f[1].clone());
                        }
                    }
                }
            }
        }
        Ok(result.into_iter().collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn join_shared_class_retains_conflicting_evidence() {
        let p=JoinProgram::restore(br#"{"facts":[["@","r","@"],["@","s","@"]],"questions":[["q","@"]],"rules":[["shared",0,1]],"align":{},"inverse":{}}"#).unwrap();
        let mut s = p.session();
        for x in [
            "a r class",
            "b r class",
            "c r class",
            "b s red",
            "c s green",
        ] {
            assert!(s.observe(x).unwrap());
        }
        assert_eq!(s.ask("q a").unwrap(), ["green", "red"]);
        assert!(s.ask("q unknown").unwrap().is_empty());
        assert!(!s.observe("unknown").unwrap());
        assert!(s.ask("q a").unwrap().is_empty());
        s.reset();
        assert!(s.ask("q a").unwrap().is_empty());
    }
    #[test]
    fn projection_index_reports_ambiguity_and_retains_latest() {
        let g=Grammar::restore(br#"{"question":["q","@entity"],"explicit":[["@entity","r","@value"]],"implicit":[["s","@value"]],"entities":[],"values":[],"policy":"last-write"}"#).unwrap();
        let p=RelationalProgram::restore(br#"{"patterns":[["@entity","b","@value","@receiver"]],"ops":[3],"questions":{"object":["o","@entity"],"chain":["t","@entity","@value"],"count":["c","@entity"],"list":["l","@entity"]},"count":{"0":"none","1":"one"},"empty":"empty"}"#).unwrap();
        let project =
            ProjectionProgram::restore(br#"[[["from","@0","to","@0"],[[0,2],1,true]]]"#).unwrap();
        let mut s = p.session(&g).with_projections(&project);
        assert!(s.observe("n b alpha m").unwrap());
        assert_eq!(s.ask("from n to m").unwrap().as_deref(), Some("alpha"));
        assert!(s.observe("n b beta m").unwrap());
        assert_eq!(
            s.projection("from n to m").unwrap(),
            Some(("beta".into(), true))
        );
        assert_eq!(s.ask("from n to m").unwrap(), None);
        s.reset();
        assert_eq!(s.projection("from n to m").unwrap(), None);
        assert!(ProjectionProgram::restore(br#"[[["@0"],[[3],0,true]]]"#).is_err());
    }
    #[test]
    fn relational_transfer_preserves_parent_and_rejects_unknown() {
        let g=Grammar::restore(br#"{"question":["q","@entity"],"explicit":[["@entity","r","@value"]],"implicit":[["s","@value"]],"entities":[],"values":[],"policy":"last-write"}"#).unwrap();
        let p=RelationalProgram::restore(br#"{"patterns":[["@entity","a","@value"],["@entity","b","@value","@receiver"]],"ops":[1,3],"questions":{"object":["o","@entity"],"chain":["t","@entity","@value"],"count":["c","@entity"],"list":["l","@entity"]},"count":{"0":"none","1":"one"},"empty":"empty"}"#).unwrap();
        let mut s = p.session(&g);
        for e in ["n r x", "m r y", "n a item", "n b item m", "m r z"] {
            assert!(s.observe(e).unwrap());
        }
        assert_eq!(s.ask("q m").unwrap().as_deref(), Some("z"));
        assert_eq!(s.ask("o item").unwrap().as_deref(), Some("z"));
        assert_eq!(s.ask("t item z").unwrap().as_deref(), Some("y"));
        assert_eq!(s.ask("c n").unwrap().as_deref(), Some("none"));
        assert_eq!(s.ask("l m").unwrap().as_deref(), Some("item"));
        assert!(!s.observe("unknown event").unwrap());
        assert_eq!(s.ask("q m").unwrap(), None);
        s.reset();
        assert_eq!(s.ask("o item").unwrap(), None);
    }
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
