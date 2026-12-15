//! Incremental semantic view of authoritative dialogue observations. Graphs
//! are interpretations of reports, not certified world facts.
use crate::{
    cognitive_conversation_memory::Turn,
    cognitive_hierarchy::Failure,
    cognitive_semantic_graph::{BindingResult, Graph, GraphBank, GraphBinding},
};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    hash::{DefaultHasher, Hash, Hasher},
};

// Split only the sentence-final punctuation. This leaves the original
// whitespace positions of all semantic words unchanged.
pub(crate) fn terminal(text: &str, mark: char) -> Cow<'_, str> {
    let text = text.trim_end();
    if let Some(prefix) = text.strip_suffix(mark)
        && prefix.chars().last().is_some_and(|c| !c.is_whitespace())
    {
        return Cow::Owned(format!("{prefix} {mark}"));
    }
    Cow::Borrowed(text)
}

// A necessary condition for whole-graph binding: same multiset of retained
// lexical identities, same edge count after removing the target noun unary.
// The commutative fingerprint preserves multiplicity and makes each key
// constant-size. Collisions only enlarge the candidate set: binding always
// checks the actual graph. This index is derived, never persisted.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
struct Signature {
    lexical: u64,
    nodes: usize,
    edges: usize,
}
fn fingerprint(value: &(String, String)) -> u64 {
    let mut h = DefaultHasher::new();
    value.hash(&mut h);
    h.finish()
}
fn total(g: &Graph) -> u64 {
    g.lexicon
        .values()
        .fold(0u64, |s, v| s.wrapping_add(fingerprint(v)))
}
fn signature(g: &Graph, sum: u64, target: usize, edges: usize) -> Signature {
    Signature {
        lexical: sum.wrapping_sub(fingerprint(&g.lexicon[&target])),
        nodes: g.lexicon.len() - 1,
        edges,
    }
}
struct Entry {
    scope: u32,
    speaker: String,
    graph: Graph,
    keys: BTreeSet<Signature>,
}
#[derive(Default)]
pub struct GraphMemory {
    entries: BTreeMap<String, Entry>,
    postings: BTreeMap<Signature, BTreeSet<String>>,
    attempted: u64,
    checked: u64,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Matches {
    Unsupported,
    Absent,
    Conflict,
    Reports(Vec<(String, GraphBinding)>),
}
impl GraphMemory {
    pub fn from_turns(bank: &GraphBank, turns: &[Turn]) -> Self {
        let mut s = Self::default();
        for t in turns {
            s.upsert(bank, t);
        }
        s
    }
    pub fn remove(&mut self, id: &str) {
        if let Some(e) = self.entries.remove(id) {
            for key in e.keys {
                if let Some(p) = self.postings.get_mut(&key) {
                    p.remove(id);
                    if p.is_empty() {
                        self.postings.remove(&key);
                    }
                }
            }
        }
    }
    pub fn upsert(&mut self, bank: &GraphBank, t: &Turn) {
        self.remove(&t.id);
        self.attempted = self.attempted.saturating_add(1);
        // Never treat a question, non-declarative turn or failed parse as an
        // observation. The raw memory retains all of them independently.
        let text = terminal(&t.text, '.');
        if text.split_whitespace().last() != Some(".") {
            return;
        }
        let Ok(Some(graph)) = bank.parse(&text) else {
            return;
        };
        if graph.lexicon.values().any(|(_, w)| w == "?") {
            return;
        }
        let mut keys = BTreeSet::new();
        let sum = total(&graph);
        for (&i, (kind, _)) in &graph.lexicon {
            if kind == "V" {
                continue;
            }
            let ignored = graph
                .edges
                .iter()
                .filter(|(x, r, y)| *x == i && *y < 0 && matches!(r.as_str(), "noun" | "def"))
                .count();
            if ignored != usize::from(kind == "N") {
                continue;
            }
            keys.insert(signature(&graph, sum, i, graph.edges.len() - ignored));
        }
        if keys.is_empty() {
            return;
        }
        for key in &keys {
            self.postings.entry(*key).or_default().insert(t.id.clone());
        }
        self.entries.insert(
            t.id.clone(),
            Entry {
                scope: t.session,
                speaker: t.speaker.clone(),
                graph,
                keys,
            },
        );
    }
    pub fn ask(
        &mut self,
        bank: &GraphBank,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
    ) -> Result<Matches, Failure> {
        self.ask_with_witnesses(bank, scope, speaker, question, k, &mut Vec::new())
    }
    /// Preserve a minimal contradiction witness, even when it lies beyond k.
    /// None denotes an ambiguous binding within a single observation.
    pub(crate) fn ask_with_witnesses(
        &mut self,
        bank: &GraphBank,
        scope: u32,
        speaker: &str,
        question: &str,
        k: usize,
        witnesses: &mut Vec<(String, Option<GraphBinding>)>,
    ) -> Result<Matches, Failure> {
        let question = terminal(question, '?');
        let Some(q) = bank.parse(&question)? else {
            return Ok(Matches::Unsupported);
        };
        if question.split_whitespace().last() != Some("?") {
            return Ok(Matches::Unsupported);
        }
        let vars: Vec<_> = q.lexicon.iter().filter(|(_, (_, w))| w == "?").collect();
        if vars.len() != 1 || vars[0].1.0 != "P" {
            return Ok(Matches::Unsupported);
        }
        let key = signature(&q, total(&q), *vars[0].0, q.edges.len());
        let Some(ids) = self.postings.get(&key) else {
            return Ok(Matches::Absent);
        };
        let mut matches = Vec::new();
        let mut answer: Option<(String, GraphBinding)> = None;
        // Identical parsed graphs imply exactly the same binding, including
        // original token positions. Cache only during this query; revisions
        // cannot leave stale bindings and each provenance record is retained.
        let mut memo = BTreeMap::<&Graph, BindingResult>::new();
        // Check every candidate for conflicting reports before truncating.
        // Do not let top-k selection conceal disagreement.
        for id in ids {
            let e = &self.entries[id];
            if (scope != 0 && e.scope != scope) || (!speaker.is_empty() && e.speaker != speaker) {
                continue;
            }
            let binding = if let Some(v) = memo.get(&e.graph) {
                v.clone()
            } else {
                self.checked = self.checked.saturating_add(1);
                let v = e.graph.bind(&q)?;
                memo.insert(&e.graph, v.clone());
                v
            };
            let b = match binding {
                BindingResult::Unique(b) => b,
                BindingResult::Absent => continue,
                BindingResult::Ambiguous => {
                    witnesses.push((id.clone(), None));
                    return Ok(Matches::Conflict);
                }
            };
            {
                if let Some((first_id, first)) = &answer {
                    if first.lemma != b.lemma {
                        witnesses.push((first_id.clone(), Some(first.clone())));
                        witnesses.push((id.clone(), Some(b)));
                        return Ok(Matches::Conflict);
                    }
                } else {
                    answer = Some((id.clone(), b.clone()));
                }
                if matches.len() < k {
                    matches.push((id.clone(), b));
                }
            }
        }
        if matches.is_empty() {
            Ok(Matches::Absent)
        } else {
            Ok(Matches::Reports(matches))
        }
    }
    pub fn stats(&self) -> (usize, usize, u64, u64) {
        (
            self.entries.len(),
            self.postings.len(),
            self.attempted,
            self.checked,
        )
    }
}
