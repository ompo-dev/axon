//! Acquired local graph fragments, not a general-purpose truth engine.
//! Logical forms are supplied during offline acquisition; inference sees text.
use crate::cognitive_hierarchy::Failure;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
const MAX_TOKENS: usize = 128;
pub const MAX_BYTES: usize = 4 * 1024 * 1024;
const RADIUS: usize = 6;
const NOUN: u16 = 1;
const VERB: u16 = 2;
const PROPER: u16 = 3;
type Context = (Vec<String>, String, Vec<String>, bool, bool);
type ContextKey = [u16; RADIUS * 2 + 1];
type Fragment = Vec<(String, i16)>;
type Edge = (usize, String, i16);
type Contractions = BTreeMap<Vec<u16>, (String, String)>;
type Subgraph = Vec<(usize, String, i16)>;
type Subgraphs = BTreeMap<Vec<u16>, Subgraph>;
type GapFrames = BTreeMap<String, Vec<Vec<String>>>;
#[derive(Clone, Copy, PartialEq, Eq)]
enum RelativeGap {
    Recipient,
    Object,
    Subject,
}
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
    #[serde(default)]
    gap_frames: GapFrames,
    #[serde(default)]
    gap_carrier: Option<String>,
}
pub struct GraphBank {
    lexicon: BTreeMap<String, (String, String)>,
    literals: BTreeMap<String, u16>,
    rules: [BTreeMap<ContextKey, Fragment>; RADIUS + 1],
    contractions: Contractions,
    subgraphs: Subgraphs,
    gap_frames: GapFrames,
    gap_carrier: Option<String>,
}
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Graph {
    pub lexicon: BTreeMap<usize, (String, String)>,
    pub edges: Vec<Edge>,
}
#[derive(Clone, Debug, Serialize, PartialEq, Eq)]
pub struct GraphBinding {
    pub source_position: usize,
    pub lemma: String,
}
#[derive(Clone)]
pub enum BindingResult {
    Absent,
    Unique(GraphBinding),
    Ambiguous,
}
impl Graph {
    /// Exact whole-evidence binding, modulo node IDs and the unary noun
    /// predicate on the requested entity. Never flatten embedded reports,
    /// join unrelated observations, or silently choose an ambiguous answer.
    pub fn bind_unique(&self, query: &Graph) -> Result<Option<GraphBinding>, Failure> {
        Ok(match self.bind(query)? {
            BindingResult::Unique(v) => Some(v),
            _ => None,
        })
    }
    pub fn bind(&self, query: &Graph) -> Result<BindingResult, Failure> {
        fn valid(g: &Graph) -> bool {
            !g.lexicon.is_empty()
                && g.lexicon.len() <= MAX_TOKENS
                && g.edges.len() <= 2048
                && g.lexicon.iter().all(|(i, (k, w))| {
                    *i < MAX_TOKENS && matches!(k.as_str(), "P" | "N" | "V") && word(w)
                })
                && g.edges.iter().all(|(x, r, y)| {
                    g.lexicon.contains_key(x)
                        && role(r)
                        && (*y == -1
                            || (*y >= 0
                                && *x != *y as usize
                                && g.lexicon.contains_key(&(*y as usize))))
                })
                && g.edges.windows(2).all(|p| p[0] < p[1])
        }
        if !valid(self) || !valid(query) {
            return Err(Failure::Invalid);
        }
        if self.lexicon.len() != query.lexicon.len() || self.lexicon.values().any(|(_, w)| w == "?")
        {
            return Ok(BindingResult::Absent);
        }
        let vars: Vec<_> = query
            .lexicon
            .iter()
            .filter(|(_, (_, w))| w == "?")
            .collect();
        if vars.len() != 1 || vars[0].1.0 != "P" {
            return Ok(BindingResult::Absent);
        }
        let gap = *vars[0].0;
        if query.edges.iter().any(|(x, _, y)| *x == gap && *y < 0)
            || !query.edges.iter().any(|(_, _, y)| *y == gap as i16)
        {
            return Ok(BindingResult::Absent);
        }
        let mut result = None;
        let mut budget = 16384usize;
        for (&target, (kind, lemma)) in &self.lexicon {
            if kind == "V" {
                continue;
            }
            let ignored = self
                .edges
                .iter()
                .filter(|(x, r, y)| *x == target && *y < 0 && matches!(r.as_str(), "noun" | "def"))
                .count();
            if ignored != usize::from(kind == "N")
                || self.edges.len() != query.edges.len() + ignored
            {
                continue;
            }
            let evidence: BTreeSet<_> = self
                .edges
                .iter()
                .filter(|(x, r, y)| {
                    !(*x == target && *y < 0 && matches!(r.as_str(), "noun" | "def"))
                })
                .map(|(x, r, y)| (*x, r.as_str(), *y))
                .collect();
            let mut choices = Vec::new();
            for (&id, value) in &query.lexicon {
                if id == gap {
                    continue;
                }
                let candidates: Vec<_> = self
                    .lexicon
                    .iter()
                    .filter(|(i, v)| **i != target && *v == value)
                    .map(|(&i, _)| i)
                    .collect();
                choices.push((id, candidates));
            }
            choices.sort_by_key(|(id, v)| (v.len(), *id));
            let mut mapping = BTreeMap::from([(gap, target)]);
            let mut used = BTreeSet::from([target]);
            struct Search<'a> {
                choices: &'a [(usize, Vec<usize>)],
                query: &'a Graph,
                evidence: &'a BTreeSet<(usize, &'a str, i16)>,
            }
            impl Search<'_> {
                fn visit(
                    &self,
                    at: usize,
                    mapping: &mut BTreeMap<usize, usize>,
                    used: &mut BTreeSet<usize>,
                    budget: &mut usize,
                ) -> Result<bool, Failure> {
                    if *budget == 0 {
                        return Err(Failure::Budget);
                    }
                    *budget -= 1;
                    for (x, r, y) in &self.query.edges {
                        let Some(&src) = mapping.get(x) else {
                            continue;
                        };
                        let dst = if *y < 0 {
                            -1
                        } else if let Some(&v) = mapping.get(&(*y as usize)) {
                            v as i16
                        } else {
                            continue;
                        };
                        if !self.evidence.contains(&(src, r.as_str(), dst)) {
                            return Ok(false);
                        }
                    }
                    if at == self.choices.len() {
                        return Ok(true);
                    }
                    let (id, candidates) = &self.choices[at];
                    for &i in candidates {
                        if !used.insert(i) {
                            continue;
                        }
                        mapping.insert(*id, i);
                        let found = self.visit(at + 1, mapping, used, budget)?;
                        mapping.remove(id);
                        used.remove(&i);
                        if found {
                            return Ok(true);
                        }
                    }
                    Ok(false)
                }
            }
            let search = Search {
                choices: &choices,
                query,
                evidence: &evidence,
            };
            if search.visit(0, &mut mapping, &mut used, &mut budget)? {
                if result.is_some() {
                    return Ok(BindingResult::Ambiguous);
                }
                result = Some(GraphBinding {
                    source_position: target,
                    lemma: lemma.clone(),
                });
            }
        }
        Ok(result.map_or(BindingResult::Absent, BindingResult::Unique))
    }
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
fn context_key(left: &[u16], center: u16, right: &[u16]) -> ContextKey {
    // Zero pads only the sentence boundaries. Real symbols start at one.
    let mut key = [0; RADIUS * 2 + 1];
    key[RADIUS - left.len()..RADIUS].copy_from_slice(left);
    key[RADIUS] = center;
    key[RADIUS + 1..RADIUS + 1 + right.len()].copy_from_slice(right);
    key
}
impl GraphBank {
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() > MAX_BYTES {
            return Err(Failure::Budget);
        }
        let s: Snapshot = serde_json::from_slice(b).map_err(|_| Failure::Invalid)?;
        if !matches!(s.version, 1..=4)
            || s.lexicon.is_empty()
            || s.lexicon.len() > 4096
            || s.literals.len() > 1024
            || s.rules.len() > if s.version >= 3 { 32768 } else { 16384 }
            || s.contractions.len() > 256
            || s.subgraphs.len() > 512
            || s.version == 1 && !s.contractions.is_empty()
            || s.version < 3 && !s.subgraphs.is_empty()
            || s.version < 3 && b.len() > 2 * 1024 * 1024
            || s.version < 4 && (!s.gap_frames.is_empty() || s.gap_carrier.is_some())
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
        if s.version == 4
            && (s.gap_frames.is_empty()
                || s.gap_frames.len() > 4096
                || s.gap_carrier
                    .as_ref()
                    .and_then(|w| s.lexicon.get(w))
                    .is_none_or(|(k, _)| k != "N")
                || s.gap_frames.iter().any(|(lemma, frames)| {
                    !word(lemma)
                        || frames.is_empty()
                        || frames.len() > 64
                        || frames.windows(2).any(|p| p[0] >= p[1])
                        || frames.iter().any(|rs| {
                            rs.len() > 16
                                || rs.iter().any(|r| !role(r))
                                || rs.windows(2).any(|p| p[0] >= p[1])
                        })
                }))
        {
            return Err(Failure::Invalid);
        }
        let mut literals = BTreeMap::new();
        for w in s.literals {
            let id = PROPER + 1 + literals.len() as u16;
            literals.entry(w).or_insert(id);
        }
        let encode = |w: &str| match w {
            "@N" => Some(NOUN),
            "@V" => Some(VERB),
            "@P" => Some(PROPER),
            _ => literals.get(w).copied(),
        };
        let encode_pattern =
            |words: &[String]| -> Option<Vec<u16>> { words.iter().map(|w| encode(w)).collect() };
        let mut rules: [BTreeMap<ContextKey, Fragment>; RADIUS + 1] =
            std::array::from_fn(|_| BTreeMap::new());
        for (r, key, frag) in s.rules {
            if !(1..=RADIUS).contains(&r)
                || key.0.len() > r
                || key.2.len() > r
                || !matches!(key.1.as_str(), "@N" | "@V")
                || key.3 != (key.0.len() < r)
                || key.4 != (key.2.len() < r)
                || frag.is_empty()
                || frag.len() > 16
                || frag.iter().any(|(k, n)| {
                    !role(k) || (*n != -999 && (*n == 0 || !(-127..=127).contains(n)))
                })
                || frag.windows(2).any(|p| p[0] >= p[1])
            {
                return Err(Failure::Invalid);
            }
            let left = encode_pattern(&key.0).ok_or(Failure::Invalid)?;
            let right = encode_pattern(&key.2).ok_or(Failure::Invalid)?;
            let center = if key.1 == "@N" { NOUN } else { VERB };
            if rules[r]
                .insert(context_key(&left, center, &right), frag)
                .is_some()
            {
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
                    .any(|w| !literals.contains_key(w))
                || !pair.0.starts_with("nmod.")
                || !role(&pair.0)
                || !matches!(pair.1.as_str(), "noun" | "def")
            {
                return Err(Failure::Invalid);
            }
            let pattern = encode_pattern(&pattern).ok_or(Failure::Invalid)?;
            if contractions.insert(pattern, pair).is_some() {
                return Err(Failure::Invalid);
            }
        }
        let mut subgraphs = Subgraphs::new();
        for (pattern, fragment) in s.subgraphs {
            if !(3..=12).contains(&pattern.len())
                || pattern[0] != "@N"
                || fragment.is_empty()
                || fragment.len() > 32
                || fragment.windows(2).any(|p| p[0] >= p[1])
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
            let pattern = encode_pattern(&pattern).ok_or(Failure::Invalid)?;
            if linked != nodes
                || contractions.contains_key(&pattern)
                || subgraphs.insert(pattern, fragment).is_some()
            {
                return Err(Failure::Invalid);
            }
        }
        Ok(Self {
            lexicon: s.lexicon,
            literals,
            rules,
            contractions,
            subgraphs,
            gap_frames: s.gap_frames,
            gap_carrier: s.gap_carrier,
        })
    }
    pub fn parse(&self, text: &str) -> Result<Option<Graph>, Failure> {
        if text.len() > 8192 {
            return Err(Failure::Budget);
        }
        let mut words: Vec<_> = text.split_whitespace().collect();
        if let Some(&last) = words.last()
            && let Some((stem, mark)) = last.split_at_checked(last.len().saturating_sub(1))
            && !stem.is_empty()
            && matches!(mark, "." | "?")
            && !self.lexicon.contains_key(last)
            && !self.literals.contains_key(last)
            && self.literals.contains_key(mark)
        {
            *words.last_mut().unwrap() = stem;
            words.push(mark);
        }
        if words.len() > MAX_TOKENS {
            return Err(Failure::Budget);
        }
        if !self.gap_frames.is_empty()
            && let Some(g) = self
                .parse_relative_gap(&words)
                .or_else(|| self.parse_gap(&words))
        {
            return Ok(Some(g));
        }
        let base = self.parse_base(&words);
        if !self.gap_frames.is_empty()
            && words.contains(&"that")
            && let Some(g) = self.parse_ditransitive_relative(&words, base.as_ref())
        {
            return Ok(Some(g));
        }
        Ok(base)
    }
    fn lexical_nodes(&self, words: &[&str]) -> BTreeMap<usize, (String, String)> {
        words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| self.lexicon.get(*w).map(|v| (i, v.clone())))
            .collect()
    }
    fn parse_base(&self, words: &[&str]) -> Option<Graph> {
        let shape: Vec<_> = words
            .iter()
            .map(
                |w| match self.lexicon.get(*w).map(|(kind, _)| kind.as_str()) {
                    Some("N") => Some(NOUN),
                    Some("V") => Some(VERB),
                    Some(_) => Some(PROPER),
                    None => self.literals.get(*w).copied(),
                },
            )
            .collect::<Option<_>>()?;
        let edges = self
            .parse_contracted(&shape, !self.subgraphs.is_empty())
            .or_else(|| {
                if self.subgraphs.is_empty() || self.contractions.is_empty() {
                    None
                } else {
                    self.parse_contracted(&shape, false)
                }
            })
            .or_else(|| self.core_edges(&shape))?;
        Some(Graph {
            lexicon: self.lexical_nodes(words),
            edges: edges.into_iter().collect(),
        })
    }
    fn initial_determiner(&self, word: &str) -> Option<String> {
        let mut chars = word.chars();
        let cap = chars
            .next()?
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect::<String>();
        self.literals.contains_key(&cap).then_some(cap)
    }
    fn licensed_root(&self, g: &Graph) -> Option<usize> {
        let targets: BTreeSet<_> = g
            .edges
            .iter()
            .filter(|(_, _, y)| *y >= 0)
            .map(|(_, _, y)| *y as usize)
            .collect();
        let mut roots = g.lexicon.iter().filter(|(i, _)| !targets.contains(i));
        let (&root, (kind, _)) = roots.next()?;
        if kind != "V" || roots.next().is_some() {
            return None;
        }
        g.lexicon
            .iter()
            .all(|(i, (k, lemma))| {
                if k == "V" {
                    let mut roles: Vec<_> = g
                        .edges
                        .iter()
                        .filter(|(x, _, y)| x == i && *y >= 0)
                        .map(|(_, r, _)| r.as_str())
                        .collect();
                    roles.sort();
                    roles.windows(2).all(|p| p[0] != p[1])
                        && self.gap_frames.get(lemma).is_some_and(|frames| {
                            frames
                                .binary_search_by(|f| {
                                    f.iter().map(String::as_str).cmp(roles.iter().copied())
                                })
                                .is_ok()
                        })
                } else {
                    k != "N" || g.edges.iter().filter(|(x, _, y)| x == i && *y < 0).count() == 1
                }
            })
            .then_some(root)
    }
    /// Bounded reconstruction of English do-support questions. Only an
    /// unambiguous supported graph is accepted. This is a supplied syntactic
    /// operation over learned graph fragments and verb frames, not a proof.
    fn parse_gap(&self, words: &[&str]) -> Option<Graph> {
        if words.len() < 5
            || !matches!(words[0], "Who" | "What")
            || words[1] != "did"
            || words.last() != Some(&"?")
        {
            return None;
        }
        let body = &words[2..words.len() - 1];
        if body
            .iter()
            .any(|w| !self.lexicon.contains_key(*w) && !self.literals.contains_key(*w))
        {
            return None;
        }
        let first = body
            .iter()
            .position(|w| self.lexicon.get(*w).is_some_and(|(k, _)| k == "V"))?;
        let carrier = if words[0] == "What" {
            self.gap_carrier.as_deref()
        } else {
            None
        };
        let mut chosen: Option<Graph> = None;
        let original_lexicon = self.lexical_nodes(words);
        // Match the original sentence-initial determiner convention without
        // changing the identity of any semantic node.
        let cap = self.initial_determiner(body[0]);
        for pos in first + 1..=body.len() {
            let mut surface = body[..pos].to_vec();
            let mut mapping: Vec<Option<usize>> = (2..2 + pos).map(Some).collect();
            if let Some(noun) = carrier {
                surface.extend(["a", noun]);
                mapping.extend([None, Some(0)]);
            } else {
                surface.push(words[0]);
                mapping.push(Some(0));
            }
            let gap = surface.len() - 1;
            surface.extend_from_slice(&body[pos..]);
            surface.push(".");
            mapping.extend((2 + pos..words.len()).map(Some));
            if surface.len() > MAX_TOKENS {
                continue;
            }
            if let Some(cap) = &cap {
                surface[0] = cap;
            }
            let Some(g) = self.parse_base(&surface) else {
                continue;
            };
            if g.edges.iter().filter(|(_, _, y)| *y == gap as i16).count() != 1
                || g.edges.iter().any(|(x, _, y)| *x == gap && *y >= 0)
            {
                continue;
            }
            if self.licensed_root(&g).is_none() {
                continue;
            }
            let mut edges = BTreeSet::new();
            let mut valid = true;
            for (x, r, y) in g.edges {
                if carrier.is_some() && x == gap && y < 0 {
                    continue;
                }
                let Some(src) = mapping[x] else {
                    valid = false;
                    break;
                };
                let dst = if y < 0 {
                    -1
                } else if let Some(i) = mapping[y as usize] {
                    i as i16
                } else {
                    valid = false;
                    break;
                };
                edges.insert((src, r, dst));
            }
            if !valid {
                continue;
            }
            let proposal = Graph {
                lexicon: original_lexicon.clone(),
                edges: edges.into_iter().collect(),
            };
            if let Some(previous) = &chosen {
                if previous != &proposal {
                    return None;
                }
            } else {
                chosen = Some(proposal);
            }
        }
        chosen
    }
    // A stranded recipient can close a relative clause before a matrix
    // predicate or sentence boundary. Reuse the parser on both clauses.
    fn parse_relative_gap(&self, words: &[&str]) -> Option<Graph> {
        if !words.contains(&"to")
            || !words.contains(&"that")
            || ["a", ".", "to", "that"]
                .iter()
                .any(|w| self.lexicon.contains_key(*w))
        {
            return None;
        }
        let ends: Vec<_> = words
            .windows(2)
            .enumerate()
            .filter_map(|(i, pair)| {
                (pair[0] == "to"
                    && (i + 2 == words.len() && matches!(pair[1], "." | "?")
                        || self.lexicon.get(pair[1]).is_some_and(|(k, _)| k == "V")))
                .then_some(i)
            })
            .collect();
        let mut chosen = None;
        for (head, pair) in words.windows(2).enumerate() {
            if pair[1] != "that" || self.lexicon.get(pair[0]).is_none_or(|(k, _)| k != "N") {
                continue;
            }
            for &end in ends.iter().filter(|&&end| end >= head + 5) {
                let Some(proposal) =
                    self.compose_relative(words, head, end, RelativeGap::Recipient)
                else {
                    continue;
                };
                if chosen
                    .as_ref()
                    .is_some_and(|previous| previous != &proposal)
                {
                    return None;
                }
                chosen = Some(proposal);
            }
        }
        chosen
    }
    // An indirect object can carry a relative before the remaining direct
    // object. Reconstruct only when the ordinary parser lacks a licensed graph.
    fn parse_ditransitive_relative(&self, words: &[&str], base: Option<&Graph>) -> Option<Graph> {
        if let Some(graph) = base
            && self.licensed_root(graph).is_some()
        {
            return None;
        }
        let mut chosen = None;
        let mut attempts = 0;
        for (head, pair) in words.windows(2).enumerate() {
            if pair[1] != "that" || self.lexicon.get(pair[0]).is_none_or(|(k, _)| k != "N") {
                continue;
            }
            let Some(first) = words.get(head + 2) else {
                continue;
            };
            let subject = self.lexicon.get(*first).is_some_and(|(k, _)| k == "V")
                || matches!(*first, "was" | "were");
            let (gap, after) = if subject {
                (RelativeGap::Subject, head + 3)
            } else {
                (RelativeGap::Object, head + 4)
            };
            for split in after..words.len().saturating_sub(1) {
                let word = words[split];
                if !matches!(word, "a" | "an" | "the")
                    && !self.lexicon.get(word).is_some_and(|(k, _)| k == "P")
                {
                    continue;
                }
                attempts += 1;
                if attempts > 32 {
                    return None;
                }
                let Some(proposal) = self.compose_relative(words, head, split - 1, gap) else {
                    continue;
                };
                if chosen
                    .as_ref()
                    .is_some_and(|previous| previous != &proposal)
                {
                    return None;
                }
                chosen = Some(proposal);
            }
        }
        chosen
    }
    fn compose_relative(
        &self,
        words: &[&str],
        head: usize,
        end: usize,
        gap: RelativeGap,
    ) -> Option<Graph> {
        let start = head + 2;
        let body = &words[start..=end];
        let article = if gap == RelativeGap::Subject && self.literals.contains_key("A") {
            "A"
        } else {
            "a"
        };
        if body.len() + 3 > MAX_TOKENS
            || [article, ".", "that"]
                .iter()
                .any(|w| self.lexicon.contains_key(*w))
        {
            return None;
        }
        let mut outer = words[..=head].to_vec();
        outer.extend_from_slice(&words[end + 1..]);
        let mut main = self.parse_gap(&outer).or_else(|| self.parse_base(&outer))?;
        self.licensed_root(&main)?;
        if gap != RelativeGap::Recipient
            && !main.edges.iter().any(|(x, r, y)| {
                r == "recipient"
                    && *y == head as i16
                    && main.lexicon.get(x).is_some_and(|(k, _)| k == "V")
            })
        {
            return None;
        }
        let cap = self.initial_determiner(body[0]);
        let mut clause = Vec::with_capacity(body.len() + 3);
        let (carrier, offset) = if gap == RelativeGap::Subject {
            clause.extend([article, words[head]]);
            clause.extend_from_slice(body);
            clause.push(".");
            (1, start - 2)
        } else {
            clause.extend_from_slice(body);
            clause.extend([article, words[head], "."]);
            if let Some(cap) = &cap {
                clause[0] = cap;
            }
            (body.len() + 1, start)
        };
        let relative = self.parse_base(&clause)?;
        let root = self.licensed_root(&relative)?;
        let mut incoming = relative
            .edges
            .iter()
            .filter(|(_, _, y)| *y == carrier as i16);
        let (owner, role, _) = incoming.next()?;
        let supported = match gap {
            RelativeGap::Recipient => role == "recipient",
            RelativeGap::Object => role == "theme",
            RelativeGap::Subject => matches!(role.as_str(), "agent" | "theme"),
        };
        if !supported
            || relative.lexicon.get(owner)?.0 != "V"
            || incoming.next().is_some()
            || relative
                .edges
                .iter()
                .any(|(x, _, y)| *x == carrier && *y >= 0)
        {
            return None;
        }
        let outer_id = |i| if i <= head { i } else { i + end - head };
        for (src, _, dst) in &mut main.edges {
            *src = outer_id(*src);
            if *dst >= 0 {
                *dst = outer_id(*dst as usize) as i16;
            }
        }
        main.edges
            .push((head, "nmod".to_owned(), (offset + root) as i16));
        for (x, role, y) in relative.edges {
            if x != carrier {
                let target = match y {
                    -1 => -1,
                    y if y == carrier as i16 => head as i16,
                    y => offset as i16 + y,
                };
                main.edges.push((offset + x, role, target));
            }
        }
        main.lexicon = self.lexical_nodes(words);
        main.edges.sort_unstable();
        Some(main)
    }
    fn parse_contracted(&self, shape: &[u16], include_subgraphs: bool) -> Option<BTreeSet<Edge>> {
        if !include_subgraphs && self.contractions.is_empty() {
            return None;
        }
        let mut ids: Vec<_> = (0..shape.len()).collect();
        let mut edges = BTreeSet::new();
        // Each contraction strictly shrinks the sequence. Rightmost first
        // preserves nested attachment; stable original indices survive.
        loop {
            let mut found = None;
            'scan: for start in (0..ids.len()).rev() {
                if shape[ids[start]] != NOUN {
                    continue;
                }
                let width_limit = (ids.len() - start).min(if include_subgraphs { 12 } else { 7 });
                let mut pattern = [0; 12];
                for (slot, &i) in pattern.iter_mut().zip(&ids[start..start + width_limit]) {
                    *slot = shape[i];
                }
                for width in (3..=width_limit).rev() {
                    let pattern = &pattern[..width];
                    let subgraph = if include_subgraphs {
                        self.subgraphs.get(pattern)
                    } else {
                        None
                    };
                    let pair = self.contractions.get(pattern);
                    if subgraph.is_some() || pair.is_some() {
                        found = Some((start, start + width, subgraph, pair));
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
            return None;
        }
        let reduced: Vec<_> = ids.iter().map(|&i| shape[i]).collect();
        for (x, r, y) in self.core_edges(&reduced)? {
            edges.insert((ids[x], r, if y < 0 { -1 } else { ids[y as usize] as i16 }));
        }
        let lost_node = shape.iter().enumerate().any(|(i, &s)| {
            s <= PROPER
                && !ids.contains(&i)
                && !edges.iter().any(|(x, _, y)| *x == i || *y == i as i16)
        });
        (!lost_node).then_some(edges)
    }
    fn core_edges(&self, shape: &[u16]) -> Option<BTreeSet<Edge>> {
        let ids: Vec<_> = shape
            .iter()
            .enumerate()
            .filter_map(|(i, &s)| (s <= PROPER).then_some(i))
            .collect();
        if ids.is_empty() {
            return None;
        }
        let mut edges = BTreeSet::new();
        for (at, &i) in ids.iter().enumerate() {
            if shape[i] == PROPER {
                continue;
            }
            let fragment = (1..=RADIUS).rev().find_map(|r| {
                let key = context_key(
                    &shape[i.saturating_sub(r)..i],
                    shape[i],
                    &shape[i + 1..(i + 1 + r).min(shape.len())],
                );
                self.rules[r].get(&key)
            })?;
            for (role, offset) in fragment {
                let dst = if *offset == -999 {
                    -1
                } else {
                    let &j = at
                        .checked_add_signed(isize::from(*offset))
                        .and_then(|j| ids.get(j))?;
                    if j == i {
                        return None;
                    }
                    j as i16
                };
                edges.insert((i, role.clone(), dst));
            }
        }
        Some(edges)
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn binds_a_stranded_recipient_to_its_relative_head() {
        let mut model = serde_json::json!({
            "version": 4,
            "lexicon": {"Alice":["P","Alice"], "Bob":["P","Bob"], "Who":["P","?"], "servant":["N","servant"],
                        "clock":["N","clock"], "liked":["V","like"], "gave":["V","give"]},
            "literals": [".","?","The","the","a","that","to"],
            "rules": [
                [1,[["@P"],"@V",["the"],false,false],[["agent",-1],["theme",1]]],
                [1,[["@N"],"@V",["@P"],false,false],[["agent",-1],["theme",1]]],
                [1,[["The"],"@N",["@V"],false,false],[["def",-999]]],
                [1,[["the"],"@N",["."],false,false],[["def",-999]]],
                [1,[["the"],"@N",["?"],false,false],[["def",-999]]],
                [1,[["the"],"@N",["a"],false,false],[["def",-999]]],
                [1,[["@P"],"@V",["a"],false,false],[["agent",-1],["recipient",2],["theme",1]]],
                [1,[["a"],"@N",["to"],false,false],[["noun",-999]]],
                [1,[["a"],"@N",["."],false,false],[["noun",-999]]],
                [3,[["@P"],"@V",["the","@N","a"],true,false],[["agent",-1],["recipient",1],["theme",2]]],
                [3,[["@P"],"@V",["a","@N","."],true,false],[["agent",-1],["theme",1]]]
            ],
            "gap_frames": {"like":[["agent","theme"]],"give":[["agent","recipient","theme"]]},
            "gap_carrier": "servant"
        });
        let bank = GraphBank::restore(&serde_json::to_vec(&model).unwrap()).unwrap();
        let text = "Alice liked the servant that Bob gave a clock to.";
        let g = bank.parse(text).unwrap().unwrap();
        assert_eq!(
            g,
            bank.parse("Alice liked the servant that Bob gave a clock to .")
                .unwrap()
                .unwrap()
        );
        assert_eq!(
            g.lexicon.keys().copied().collect::<Vec<_>>(),
            [0, 1, 3, 5, 6, 8]
        );
        assert!(g.edges.contains(&(3, "nmod".into(), 6)));
        assert!(g.edges.contains(&(6, "recipient".into(), 3)));
        assert!(g.edges.contains(&(6, "theme".into(), 8)));
        assert!(!g.edges.contains(&(3, "noun".into(), -1)));
        let query = bank
            .parse("Who liked the servant that Bob gave a clock to?")
            .unwrap()
            .unwrap();
        let bound = g.bind_unique(&query).unwrap().unwrap();
        assert_eq!(bound.lemma, "Alice");
        let subject = bank
            .parse("The servant that Bob gave a clock to liked Alice.")
            .unwrap()
            .unwrap();
        assert!(subject.edges.contains(&(1, "nmod".into(), 4)));
        assert!(subject.edges.contains(&(4, "recipient".into(), 1)));
        assert!(subject.edges.contains(&(8, "agent".into(), 1)));
        assert!(subject.edges.contains(&(8, "theme".into(), 9)));
        let middle = bank
            .parse("Alice gave the servant that Bob liked a clock.")
            .unwrap()
            .unwrap();
        assert!(middle.edges.contains(&(1, "recipient".into(), 3)));
        assert!(middle.edges.contains(&(3, "nmod".into(), 6)));
        assert!(middle.edges.contains(&(6, "theme".into(), 3)));
        assert!(middle.edges.contains(&(1, "theme".into(), 8)));
        model["gap_frames"]["give"] = serde_json::json!([["agent", "theme"]]);
        let bank = GraphBank::restore(&serde_json::to_vec(&model).unwrap()).unwrap();
        assert!(bank.parse(text).unwrap().is_none());
    }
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
    #[test]
    fn whole_graph_binding_preserves_roles_and_embedded_scope() {
        let source = Graph {
            lexicon: BTreeMap::from([
                (0, ("P".into(), "Alice".into())),
                (1, ("V".into(), "see".into())),
                (2, ("N".into(), "dog".into())),
            ]),
            edges: vec![
                (1, "agent".into(), 0),
                (1, "theme".into(), 2),
                (2, "noun".into(), -1),
            ],
        };
        let mut query = Graph {
            lexicon: BTreeMap::from([
                (4, ("P".into(), "Alice".into())),
                (7, ("V".into(), "see".into())),
                (0, ("P".into(), "?".into())),
            ]),
            edges: vec![(7, "agent".into(), 4), (7, "theme".into(), 0)],
        };
        assert_eq!(
            source.bind_unique(&query).unwrap(),
            Some(GraphBinding {
                source_position: 2,
                lemma: "dog".into()
            })
        );
        query.edges = vec![(7, "agent".into(), 0), (7, "theme".into(), 4)];
        assert_eq!(source.bind_unique(&query).unwrap(), None);
        query.edges = vec![(7, "agent".into(), 4), (7, "theme".into(), 0)];
        query.lexicon.insert(8, ("V".into(), "believe".into()));
        query.edges.push((8, "ccomp".into(), 7));
        assert_eq!(source.bind_unique(&query).unwrap(), None);
    }
}
