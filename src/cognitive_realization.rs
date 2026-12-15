//! Native realization of learned graph templates and recursive contractions.
//! No reference sentence, source token order or teacher at inference.
use crate::{
    cognitive_hierarchy::Failure,
    cognitive_semantic_graph::{Graph, GraphBank},
};
use serde::Deserialize;
use std::collections::{BTreeMap, BTreeSet};
pub const MAX_BYTES: usize = 4 * 1024 * 1024;
type Edge = (usize, String, i16);
type Lex = BTreeMap<usize, (String, String)>;
type Shape = (Vec<String>, Vec<Edge>);
#[derive(Clone, Deserialize)]
#[serde(untagged)]
enum Slot {
    Node(usize),
    Literal(String),
}
type Pattern = Vec<Slot>;
type Morph = BTreeMap<(String, String, String), String>;
type Fallback = BTreeMap<(String, String), String>;
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Snapshot {
    version: u8,
    templates: Vec<(Shape, Pattern)>,
    morph: Vec<((String, String, String), String)>,
    fallback: Vec<((String, String), String)>,
    reverse: Vec<(Shape, Pattern)>,
}
pub struct Realizer {
    templates: BTreeMap<Shape, Pattern>,
    morph: Morph,
    fallback: Fallback,
    reverse: BTreeMap<Shape, Pattern>,
}
fn word(w: &str) -> bool {
    !w.is_empty() && w.len() <= 128 && !w.chars().any(|c| c.is_whitespace() || c.is_control())
}
fn kind(k: &str) -> bool {
    matches!(k, "N" | "V" | "P")
}
fn role(r: &str) -> bool {
    !r.is_empty()
        && r.len() <= 64
        && r.chars()
            .all(|c| c.is_ascii_alphabetic() || c == '_' || c == '.')
}
fn patterns(
    rows: Vec<(Shape, Pattern)>,
    limit: usize,
    inverse: bool,
) -> Result<BTreeMap<Shape, Pattern>, Failure> {
    if rows.len() > limit {
        return Err(Failure::Budget);
    }
    let mut out = BTreeMap::new();
    for (s, p) in rows {
        let n = s.0.len();
        if n == 0
            || n > 128
            || s.0.iter().any(|k| !kind(k))
            || s.1.len() > 2048
            || s.1.windows(2).any(|w| w[0] >= w[1])
            || s.1
                .iter()
                .any(|(x, r, y)| *x >= n || !role(r) || *y < -1 || *y >= n as i16)
            || p.is_empty()
            || p.len() > 128
        {
            return Err(Failure::Invalid);
        }
        let mut ids = BTreeSet::new();
        for slot in &p {
            match slot {
                Slot::Node(i) if *i < n && ids.insert(*i) => {}
                Slot::Literal(w) if word(w) => {}
                _ => return Err(Failure::Invalid),
            }
        }
        if ids.len() != n
            || inverse && !matches!(p.first(), Some(Slot::Node(0)))
            || out.insert(s, p).is_some()
        {
            return Err(Failure::Invalid);
        }
    }
    Ok(out)
}
struct Canonical {
    shape: Shape,
    order: Vec<usize>,
    ids: BTreeMap<usize, usize>,
}
fn rooted(
    root: usize,
    kinds: &BTreeMap<usize, String>,
    edges: &BTreeSet<Edge>,
) -> Option<Canonical> {
    fn visit(
        i: usize,
        adj: &BTreeMap<usize, Vec<(&str, usize)>>,
        ids: &mut BTreeMap<usize, usize>,
        order: &mut Vec<usize>,
    ) -> Option<()> {
        if ids.contains_key(&i) {
            return Some(());
        }
        ids.insert(i, order.len());
        order.push(i);
        if let Some(children) = adj.get(&i) {
            if children.windows(2).any(|p| p[0].0 == p[1].0) {
                return None;
            }
            for &(_, j) in children {
                visit(j, adj, ids, order)?;
            }
        }
        Some(())
    }
    let mut adj = BTreeMap::<usize, Vec<(&str, usize)>>::new();
    for (x, r, y) in edges {
        if *y >= 0 {
            adj.entry(*x).or_default().push((r, *y as usize));
        }
    }
    for v in adj.values_mut() {
        v.sort_unstable();
    }
    let mut order = Vec::new();
    let mut ids = BTreeMap::new();
    visit(root, &adj, &mut ids, &mut order)?;
    if ids.len() != kinds.len() || ids.keys().any(|i| !kinds.contains_key(i)) {
        return None;
    }
    let mut e: Vec<_> = edges
        .iter()
        .map(|(x, r, y)| {
            (
                ids[x],
                r.clone(),
                if *y < 0 {
                    -1
                } else {
                    ids[&(*y as usize)] as i16
                },
            )
        })
        .collect();
    e.sort_unstable();
    Some(Canonical {
        shape: (order.iter().map(|i| kinds[i].clone()).collect(), e),
        order,
        ids,
    })
}
fn canonical(lex: &Lex, edges: &BTreeSet<Edge>) -> Option<Canonical> {
    let incoming: BTreeSet<_> = edges
        .iter()
        .filter(|e| e.2 >= 0)
        .map(|e| e.2 as usize)
        .collect();
    let roots: Vec<_> = lex
        .keys()
        .filter(|i| !incoming.contains(i))
        .copied()
        .collect();
    if roots.len() != 1 {
        return None;
    }
    rooted(
        roots[0],
        &lex.iter().map(|(&i, (k, _))| (i, k.clone())).collect(),
        edges,
    )
}
fn remap(p: &Pattern, order: &[usize]) -> Pattern {
    p.iter()
        .map(|s| match s {
            Slot::Node(i) => Slot::Node(order[*i]),
            Slot::Literal(w) => Slot::Literal(w.clone()),
        })
        .collect()
}
impl Realizer {
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() > MAX_BYTES {
            return Err(Failure::Budget);
        }
        let s: Snapshot = serde_json::from_slice(b).map_err(|_| Failure::Invalid)?;
        if s.version != 1 || s.morph.len() > 16384 || s.fallback.len() > 4096 {
            return Err(Failure::Invalid);
        }
        let templates = patterns(s.templates, 8192, false)?;
        let reverse = patterns(s.reverse, 512, true)?;
        let mut morph = Morph::new();
        let mut fallback = Fallback::new();
        for ((k, l, p), w) in s.morph {
            if !kind(&k)
                || !word(&l)
                || !word(&p)
                || !word(&w)
                || morph.insert((k, l, p), w).is_some()
            {
                return Err(Failure::Invalid);
            }
        }
        for ((k, l), w) in s.fallback {
            if !kind(&k) || !word(&l) || !word(&w) || fallback.insert((k, l), w).is_some() {
                return Err(Failure::Invalid);
            }
        }
        Ok(Self {
            templates,
            morph,
            fallback,
            reverse,
        })
    }
    pub fn realize(&self, g: &Graph) -> Result<Option<String>, Failure> {
        if g.lexicon.len() > 128 || g.edges.len() > 2048 {
            return Err(Failure::Budget);
        }
        if g.lexicon
            .iter()
            .any(|(&i, (k, l))| i >= 128 || !kind(k) || !word(l))
            || g.edges.windows(2).any(|w| w[0] >= w[1])
            || g.edges.iter().any(|(x, r, y)| {
                !g.lexicon.contains_key(x)
                    || !role(r)
                    || *y < -1
                    || *y >= 0 && !g.lexicon.contains_key(&(*y as usize))
            })
        {
            return Err(Failure::Invalid);
        }
        Ok(self.compose(g))
    }
    /// Refuse a generated surface form if the acquired parser does not
    /// recover the same canonical graph and lexical identities. This is
    /// an internal consistency check, not a certificate of natural meaning.
    pub fn realize_checked(
        &self,
        g: &Graph,
        parser: &GraphBank,
    ) -> Result<Option<String>, Failure> {
        let Some(text) = self.realize(g)? else {
            return Ok(None);
        };
        let Some(parsed) = parser.parse(&text)? else {
            return Ok(None);
        };
        let Some(original) = canonical(&g.lexicon, &g.edges.iter().cloned().collect()) else {
            return Ok(None);
        };
        let Some(after) = canonical(&parsed.lexicon, &parsed.edges.iter().cloned().collect())
        else {
            return Ok(None);
        };
        Ok((original.shape == after.shape
            && original
                .order
                .iter()
                .zip(&after.order)
                .all(|(x, y)| g.lexicon[x] == parsed.lexicon[y]))
        .then_some(text))
    }
    pub fn paraphrase(&self, text: &str, parser: &GraphBank) -> Result<Option<String>, Failure> {
        let Some(g) = parser.parse(text)? else {
            return Ok(None);
        };
        self.realize_checked(&g, parser)
    }
    // Invert a recipient relative by reusing a learned declarative template.
    // The relative head is spoken once and the preposition stays in its clause.
    fn recipient_expansion(
        &self,
        head: usize,
        root: usize,
        kinds: &BTreeMap<usize, String>,
        edges: &BTreeSet<Edge>,
    ) -> Option<Pattern> {
        let mut returns = edges.iter().filter(|(_, _, y)| *y == head as i16);
        let (source, role, _) = returns.next()?;
        if role != "recipient" || kinds.get(source)?.as_str() != "V" || returns.next().is_some() {
            return None;
        }
        let mut clause = edges.clone();
        if !clause.remove(&(head, "nmod".to_owned(), root as i16)) {
            return None;
        }
        clause.insert((head, "noun".to_owned(), -1));
        let c = rooted(root, kinds, &clause)?;
        let mut pattern = remap(self.templates.get(&c.shape)?, &c.order);
        match pattern.as_slice() {
            [
                ..,
                Slot::Literal(prep),
                Slot::Literal(det),
                Slot::Node(noun),
                Slot::Literal(stop),
            ] if prep == "to"
                && matches!(det.as_str(), "a" | "an")
                && *noun == head
                && stop == "." => {}
            _ => return None,
        }
        pattern.truncate(pattern.len() - 3);
        if let Some(Slot::Literal(word)) = pattern.first_mut()
            && matches!(word.as_str(), "A" | "An" | "The")
        {
            word.make_ascii_lowercase();
        }
        let mut result = vec![Slot::Node(head), Slot::Literal("that".to_owned())];
        result.append(&mut pattern);
        Some(result)
    }
    fn compose(&self, g: &Graph) -> Option<String> {
        let mut lex = g.lexicon.clone();
        let mut edges: BTreeSet<_> = g.edges.iter().cloned().collect();
        let original = canonical(&lex, &edges)?;
        let mut expansion = BTreeMap::<usize, Pattern>::new();
        loop {
            let mut adj = BTreeMap::<usize, BTreeSet<usize>>::new();
            for (x, _, y) in &edges {
                if *y >= 0 {
                    adj.entry(*x).or_default().insert(*y as usize);
                }
            }
            type Candidate = (
                usize,
                usize,
                usize,
                BTreeSet<usize>,
                BTreeSet<Edge>,
                Pattern,
            );
            let mut best: Option<Candidate> = None;
            for (x, r, y) in &edges {
                if *y < 0 || !(r == "nmod" || r.starts_with("nmod.")) || expansion.contains_key(x) {
                    continue;
                }
                let mut nodes = BTreeSet::from([*x]);
                let mut todo = vec![*y as usize];
                while let Some(i) = todo.pop() {
                    if nodes.insert(i)
                        && let Some(v) = adj.get(&i)
                    {
                        todo.extend(v.iter().copied());
                    }
                }
                if nodes.len() > 5 || nodes.len() < 2 {
                    continue;
                }
                let removed: BTreeSet<_> = nodes.iter().filter(|i| *i != x).copied().collect();
                let touch: BTreeSet<_> = edges
                    .iter()
                    .filter(|(i, _, j)| {
                        removed.contains(i) || *j >= 0 && removed.contains(&(*j as usize))
                    })
                    .cloned()
                    .collect();
                if touch.iter().any(|(i, _, j)| {
                    !nodes.contains(i) || *j >= 0 && !nodes.contains(&(*j as usize))
                }) {
                    continue;
                }
                let kinds = nodes.iter().map(|i| (*i, lex[i].0.clone())).collect();
                let Some(c) = rooted(*x, &kinds, &touch) else {
                    continue;
                };
                let pattern = self.reverse.get(&c.shape).map(|p| remap(p, &c.order));
                let Some(pattern) = pattern.or_else(|| {
                    (r == "nmod")
                        .then(|| self.recipient_expansion(*x, *y as usize, &kinds, &touch))
                        .flatten()
                }) else {
                    continue;
                };
                let rank = original.ids[x];
                if best
                    .as_ref()
                    .is_none_or(|b| (nodes.len(), rank) < (b.0, b.1))
                {
                    best = Some((nodes.len(), rank, *x, removed, touch, pattern));
                }
            }
            let Some((_, _, x, removed, touch, p)) = best else {
                break;
            };
            expansion.insert(x, p);
            for i in removed {
                lex.remove(&i);
            }
            for e in touch {
                edges.remove(&e);
            }
        }
        let c = canonical(&lex, &edges)?;
        let p = remap(self.templates.get(&c.shape)?, &c.order);
        let mut words = Vec::new();
        let mut emitted = BTreeSet::new();
        self.emit(&p, 0, &g.lexicon, &expansion, &mut words, &mut emitted)?;
        if emitted.len() != g.lexicon.len() {
            return None;
        }
        let text = words.join(" ");
        (text.len() <= 8192).then_some(text)
    }
    fn emit(
        &self,
        p: &Pattern,
        skip: usize,
        lex: &Lex,
        expansion: &BTreeMap<usize, Pattern>,
        out: &mut Vec<String>,
        emitted: &mut BTreeSet<usize>,
    ) -> Option<()> {
        for (i, s) in p.iter().enumerate().skip(skip) {
            if out.len() >= 128 {
                return None;
            }
            match s {
                Slot::Literal(w) => out.push(w.clone()),
                Slot::Node(v) => {
                    if !emitted.insert(*v) {
                        return None;
                    }
                    let (k, l) = lex.get(v)?;
                    let prev = if i == 0 {
                        "<start>"
                    } else {
                        match &p[i - 1] {
                            Slot::Literal(w) => w,
                            Slot::Node(j) => &lex.get(j)?.0,
                        }
                    };
                    let w = self
                        .morph
                        .get(&(k.clone(), l.clone(), prev.to_owned()))
                        .or_else(|| self.fallback.get(&(k.clone(), l.clone())))?;
                    out.push(w.clone());
                    if let Some(e) = expansion.get(v) {
                        self.emit(e, 1, lex, expansion, out, emitted)?;
                    }
                }
            }
        }
        Some(())
    }
}
