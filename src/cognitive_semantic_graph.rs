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
type GapFrames = BTreeMap<String, Vec<Vec<String>>>;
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
    literals: BTreeSet<String>,
    rules: [BTreeMap<Context, Fragment>; 7],
    contractions: Contractions,
    subgraphs: Subgraphs,
    gap_frames: GapFrames,
    gap_carrier: Option<String>,
}
#[derive(Debug, Serialize, Deserialize, PartialEq, Eq, PartialOrd, Ord)]
pub struct Graph {
    pub lexicon: BTreeMap<usize, (String, String)>,
    pub edges: Vec<(usize, String, i16)>,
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
            gap_frames: s.gap_frames,
            gap_carrier: s.gap_carrier,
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
        if !self.gap_frames.is_empty()
            && let Some(g) = self.parse_gap(&words)?
        {
            return Ok(Some(g));
        }
        self.parse_base(&words)
    }
    fn parse_base(&self, words: &[&str]) -> Result<Option<Graph>, Failure> {
        if !self.subgraphs.is_empty()
            && let Some(g) = self.parse_contracted(words, true)?
        {
            return Ok(Some(g));
        }
        if !self.contractions.is_empty()
            && let Some(g) = self.parse_contracted(words, false)?
        {
            return Ok(Some(g));
        }
        self.parse_core(words)
    }
    /// Bounded reconstruction of English do-support questions. Only an
    /// unambiguous supported graph is accepted. This is a supplied syntactic
    /// operation over learned graph fragments and verb frames, not a proof.
    fn parse_gap(&self, words: &[&str]) -> Result<Option<Graph>, Failure> {
        if words.len() < 5
            || !matches!(words[0], "Who" | "What")
            || words[1] != "did"
            || words.last() != Some(&"?")
        {
            return Ok(None);
        }
        let body = &words[2..words.len() - 1];
        if body
            .iter()
            .any(|w| !self.lexicon.contains_key(*w) && !self.literals.contains(*w))
        {
            return Ok(None);
        }
        let Some(first) = body
            .iter()
            .position(|w| self.lexicon.get(*w).is_some_and(|(k, _)| k == "V"))
        else {
            return Ok(None);
        };
        let carrier = if words[0] == "What" {
            self.gap_carrier.as_deref()
        } else {
            None
        };
        let mut chosen: Option<Graph> = None;
        let original_lexicon: BTreeMap<_, _> = words
            .iter()
            .enumerate()
            .filter_map(|(i, w)| self.lexicon.get(*w).map(|v| (i, v.clone())))
            .collect();
        // Match the original sentence-initial determiner convention without
        // changing the identity of any semantic node.
        let mut chars = body[0].chars();
        let cap = chars
            .next()
            .unwrap()
            .to_uppercase()
            .chain(chars.flat_map(char::to_lowercase))
            .collect::<String>();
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
            if self.literals.contains(&cap) {
                surface[0] = &cap;
            }
            let Some(g) = self.parse_base(&surface)? else {
                continue;
            };
            if g.edges.iter().filter(|(_, _, y)| *y == gap as i16).count() != 1
                || g.edges.iter().any(|(x, _, y)| *x == gap && *y >= 0)
            {
                continue;
            }
            let targets: BTreeSet<_> = g
                .edges
                .iter()
                .filter(|(_, _, y)| *y >= 0)
                .map(|(_, _, y)| *y as usize)
                .collect();
            let roots: Vec<_> = g
                .lexicon
                .iter()
                .filter(|(i, _)| !targets.contains(i))
                .collect();
            if roots.len() != 1 || roots[0].1.0 != "V" {
                continue;
            }
            let supported = g.lexicon.iter().all(|(i, (k, lemma))| {
                if k == "V" {
                    let mut roles: Vec<_> = g
                        .edges
                        .iter()
                        .filter(|(x, _, y)| x == i && *y >= 0)
                        .map(|(_, r, _)| r.clone())
                        .collect();
                    roles.sort();
                    roles.windows(2).all(|p| p[0] != p[1])
                        && self
                            .gap_frames
                            .get(lemma)
                            .is_some_and(|f| f.binary_search(&roles).is_ok())
                } else {
                    k != "N" || g.edges.iter().filter(|(x, _, y)| x == i && *y < 0).count() == 1
                }
            });
            if !supported {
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
                    return Ok(None);
                }
            } else {
                chosen = Some(proposal);
            }
        }
        Ok(chosen)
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
