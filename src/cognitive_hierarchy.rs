//! Experimental causal concept hierarchy. Indexed sensory concepts are the
//! boundary: no language tokens, external effects, or assertion of generality.
//! Interventions discover dependency supports; finite local truth tables
//! represent learned mechanisms. Planning factors only disjoint footprints.
use std::collections::{HashMap, VecDeque};

pub const MAX_CONCEPTS: usize = 32;
pub const MAX_ACTIONS: usize = 64;
const MAX_ARITY: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Rule {
    target: u8,
    inputs: Vec<u8>,
    table: u16,
}
impl Rule {
    fn eval(&self, state: u32) -> bool {
        let k = self.inputs.iter().enumerate().fold(0usize, |v, (i, &j)| {
            v | ((((state >> j) & 1) as usize) << i)
        });
        self.table & (1 << k) != 0
    }
    fn footprint(&self) -> u32 {
        self.inputs
            .iter()
            .fold(1u32 << self.target, |v, &j| v | (1 << j))
    }
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Action {
    rules: Vec<Rule>,
}
impl Action {
    pub fn apply(&self, x: u32) -> u32 {
        self.rules.iter().fold(x, |v, r| {
            (v & !(1 << r.target)) | (u32::from(r.eval(x)) << r.target)
        })
    }
    pub fn footprint(&self) -> u32 {
        self.rules.iter().fold(0, |v, r| v | r.footprint())
    }
    pub fn rule_count(&self) -> usize {
        self.rules.len()
    }
    pub fn logical_bytes(&self) -> usize {
        self.rules.iter().map(|r| 4 + r.inputs.len()).sum()
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Failure {
    Invalid,
    Budget,
    UnsupportedArity,
    Inconsistent,
    Unreachable,
}
fn mask(n: usize) -> u32 {
    if n == 32 { u32::MAX } else { (1u32 << n) - 1 }
}

/// Discover a deterministic action through interventions. No access to its
/// hidden rule. Completeness is empirical: missed dependencies can survive
/// finite validation. No oracle result is obtained after the budget expires.
pub fn discover_action(
    n: usize,
    anchors: &[u32],
    validation: &[u32],
    budget: usize,
    mut observe: impl FnMut(u32) -> u32,
) -> Result<(Action, usize), Failure> {
    discover_action_checked(n, anchors, validation, budget, |x| Ok(observe(x)))
}

pub fn discover_action_checked(
    n: usize,
    anchors: &[u32],
    validation: &[u32],
    budget: usize,
    mut observe: impl FnMut(u32) -> Result<u32, Failure>,
) -> Result<(Action, usize), Failure> {
    if n == 0
        || n > MAX_CONCEPTS
        || anchors.is_empty()
        || validation.is_empty()
        || anchors.iter().chain(validation).any(|&x| x & !mask(n) != 0)
    {
        return Err(Failure::Invalid);
    }
    let mut calls = 0;
    let mut query = |x| {
        if calls >= budget {
            return Err(Failure::Budget);
        }
        calls += 1;
        let y = observe(x)?;
        if y & !mask(n) != 0 {
            Err(Failure::Invalid)
        } else {
            Ok(y)
        }
    };
    let mut dependencies = [0u32; MAX_CONCEPTS];
    let mut changed = 0u32;
    for &x in anchors {
        let y = query(x)?;
        changed |= x ^ y;
        for j in 0..n {
            let z = query(x ^ (1 << j))?;
            changed |= (x ^ (1 << j)) ^ z;
            let diff = y ^ z;
            for (k, d) in dependencies[..n].iter_mut().enumerate() {
                if diff & (1 << k) != 0 {
                    *d |= 1 << j;
                }
            }
        }
    }
    let mut rules = Vec::new();
    for (target, &deps) in dependencies[..n].iter().enumerate() {
        if changed & (1 << target) == 0 {
            continue;
        }
        let inputs: Vec<_> = (0..n)
            .filter(|&j| deps & (1 << j) != 0)
            .map(|j| j as u8)
            .collect();
        if inputs.len() > MAX_ARITY {
            return Err(Failure::UnsupportedArity);
        }
        let mut table = 0u16;
        for k in 0..1usize << inputs.len() {
            let x = inputs
                .iter()
                .enumerate()
                .fold(0, |v, (i, &j)| v | ((((k >> i) & 1) as u32) << j));
            let y = query(x)?;
            table |= (((y >> target) & 1) as u16) << k;
        }
        rules.push(Rule {
            target: target as u8,
            inputs,
            table,
        });
    }
    let action = Action { rules };
    for &x in validation {
        if action.apply(x) != query(x)? {
            return Err(Failure::Inconsistent);
        }
    }
    Ok((action, calls))
}

/// Learn sparse deterministic mechanisms from counterexamples. Instead of
/// perturbing every variable at every anchor, compare a proposed local truth
/// table with observed anchor outcomes. A disagreement gives a witness pair;
/// bisect the differing coordinates until a new relevant input is isolated.
/// Separate validation is never used to repair the candidate. Completeness
/// remains conditional on the sampled anchors and validation, not a theorem
/// for arbitrary hidden functions. All physical queries are budgeted.
pub fn discover_action_adaptive(
    n: usize,
    anchors: &[u32],
    validation: &[u32],
    budget: usize,
    mut observe: impl FnMut(u32) -> Result<u32, Failure>,
) -> Result<(Action, usize), Failure> {
    if n == 0
        || n > MAX_CONCEPTS
        || anchors.is_empty()
        || validation.is_empty()
        || budget > 1_000_000
        || anchors.iter().chain(validation).any(|&x| x & !mask(n) != 0)
    {
        return Err(Failure::Invalid);
    }
    let mut cache = HashMap::<u32, u32>::new();
    let mut calls = 0usize;
    let mut query = |x: u32| -> Result<u32, Failure> {
        if let Some(&y) = cache.get(&x) {
            return Ok(y);
        }
        if calls >= budget {
            return Err(Failure::Budget);
        }
        calls += 1;
        let y = observe(x)?;
        if y & !mask(n) != 0 {
            return Err(Failure::Invalid);
        }
        cache.insert(x, y);
        Ok(y)
    };
    let mut samples = Vec::with_capacity(anchors.len().min(budget));
    let mut changed = 0u32;
    for &x in anchors {
        let y = query(x)?;
        changed |= x ^ y;
        samples.push((x, y));
    }
    let mut rules = Vec::new();
    while changed != 0 {
        let target = changed.trailing_zeros() as u8;
        changed &= !(1 << target);
        let mut deps = 0u32;
        loop {
            let inputs: Vec<u8> = (0..n)
                .filter(|&j| deps & (1 << j) != 0)
                .map(|j| j as u8)
                .collect();
            if inputs.len() > MAX_ARITY {
                return Err(Failure::UnsupportedArity);
            }
            let mut table = 0u16;
            for k in 0..1usize << inputs.len() {
                let x = inputs
                    .iter()
                    .enumerate()
                    .fold(0u32, |v, (i, &j)| v | ((((k >> i) & 1) as u32) << j));
                table |= (((query(x)? >> target) & 1) as u16) << k;
            }
            let rule = Rule {
                target,
                inputs,
                table,
            };
            let Some(&(x, y)) = samples
                .iter()
                .find(|&&(x, y)| rule.eval(x) != (y & (1 << target) != 0))
            else {
                rules.push(rule);
                break;
            };
            let mut lo = x & deps;
            let mut hi = x;
            let bit = 1u32 << target;
            let low = query(lo)? & bit;
            let high = y & bit;
            if low == high {
                return Err(Failure::Inconsistent);
            }
            while (lo ^ hi).count_ones() > 1 {
                let mut differing = lo ^ hi;
                let mut half = 0u32;
                for _ in 0..differing.count_ones() / 2 {
                    let b = 1u32 << differing.trailing_zeros();
                    half |= b;
                    differing &= !b;
                }
                let mid = lo ^ half;
                if query(mid)? & bit == low {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            let new = lo ^ hi;
            if new == 0 || new & deps != 0 {
                return Err(Failure::Inconsistent);
            }
            deps |= new;
        }
    }
    let action = Action { rules };
    for &x in validation {
        if action.apply(x) != query(x)? {
            return Err(Failure::Inconsistent);
        }
    }
    Ok((action, calls))
}

/// Immutable model. Each component is a higher-order concept (causal closure)
/// automatically derived from overlapping action supports. Independent
/// components commute, so their plans can be composed without a Cartesian
/// product search. No independence is assumed when footprints overlap.
#[derive(Clone, Debug)]
pub struct Hierarchy {
    n: usize,
    actions: Vec<Action>,
    components: Vec<u32>,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub skills: Vec<Vec<u8>>,
    pub expansions: usize,
}
impl Plan {
    pub fn steps(&self) -> impl Iterator<Item = u8> + '_ {
        self.skills.iter().flatten().copied()
    }
}
impl Hierarchy {
    pub fn new(n: usize, actions: Vec<Action>) -> Result<Self, Failure> {
        if n == 0
            || n > MAX_CONCEPTS
            || actions.is_empty()
            || actions.len() > MAX_ACTIONS
            || actions.iter().any(|a| a.footprint() & !mask(n) != 0)
        {
            return Err(Failure::Invalid);
        }
        let mut components: Vec<u32> = (0..n).map(|j| 1 << j).collect();
        for action in &actions {
            let footprint = action.footprint();
            if footprint == 0 {
                continue;
            }
            let mut union = footprint;
            components.retain(|&v| {
                if v & footprint != 0 {
                    union |= v;
                    false
                } else {
                    true
                }
            });
            components.push(union);
        }
        components.sort_by_key(|v| v.trailing_zeros());
        Ok(Self {
            n,
            actions,
            components,
        })
    }
    pub fn components(&self) -> &[u32] {
        &self.components
    }
    pub fn concept_count(&self) -> usize {
        self.n
    }
    pub fn logical_bytes(&self) -> usize {
        self.components.len() * 4
            + self
                .actions
                .iter()
                .map(|a| 1 + a.logical_bytes())
                .sum::<usize>()
    }
    /// New immutable lineage: existing skill books cannot outlive the model
    /// they borrow, and the causal partition is recalculated on replacement.
    pub fn revise(&self, idx: u8, action: Action) -> Result<Self, Failure> {
        let mut actions = self.actions.clone();
        *actions.get_mut(idx as usize).ok_or(Failure::Invalid)? = action;
        Self::new(self.n, actions)
    }
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut b = b"AXCH0001".to_vec();
        b.extend([self.n as u8, self.actions.len() as u8]);
        for a in &self.actions {
            b.push(a.rules.len() as u8);
            for r in &a.rules {
                b.extend([r.target, r.inputs.len() as u8]);
                b.extend(&r.inputs);
                b.extend(r.table.to_le_bytes());
            }
        }
        b.extend(crate::live_store::checksum(&b).to_le_bytes());
        b
    }
    pub fn restore(bytes: &[u8]) -> Result<Self, Failure> {
        if bytes.len() < 18 || bytes.len() > MAX_ACTIONS * MAX_CONCEPTS * 9 + 128 {
            return Err(Failure::Invalid);
        }
        let (data, digest) = bytes.split_at(bytes.len() - 8);
        if crate::live_store::checksum(data).to_le_bytes() != digest {
            return Err(Failure::Invalid);
        }
        let mut data = data.strip_prefix(b"AXCH0001").ok_or(Failure::Invalid)?;
        fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], Failure> {
            if n > data.len() {
                return Err(Failure::Invalid);
            }
            let (a, b) = data.split_at(n);
            *data = b;
            Ok(a)
        }
        let header = take(&mut data, 2)?;
        let (n, count) = (header[0] as usize, header[1] as usize);
        if n == 0 || n > MAX_CONCEPTS || count == 0 || count > MAX_ACTIONS {
            return Err(Failure::Invalid);
        }
        let mut actions = Vec::new();
        for _ in 0..count {
            let size = take(&mut data, 1)?[0] as usize;
            if size > n {
                return Err(Failure::Invalid);
            }
            let mut targets = 0u32;
            let mut rules = Vec::new();
            for _ in 0..size {
                let h = take(&mut data, 2)?;
                let (t, k) = (h[0], h[1] as usize);
                if t as usize >= n || k > MAX_ARITY || targets & (1 << t) != 0 {
                    return Err(Failure::Invalid);
                }
                targets |= 1 << t;
                let inputs = take(&mut data, k)?.to_vec();
                if inputs.iter().any(|&i| i as usize >= n)
                    || inputs.windows(2).any(|p| p[0] >= p[1])
                {
                    return Err(Failure::Invalid);
                }
                let table = u16::from_le_bytes(
                    take(&mut data, 2)?
                        .try_into()
                        .map_err(|_| Failure::Invalid)?,
                );
                if k < 4 && u32::from(table) >= (1u32 << (1 << k)) {
                    return Err(Failure::Invalid);
                }
                rules.push(Rule {
                    target: t,
                    inputs,
                    table,
                });
            }
            actions.push(Action { rules });
        }
        if !data.is_empty() {
            return Err(Failure::Invalid);
        }
        Self::new(n, actions)
    }
    pub fn predict(&self, x: u32, a: u8) -> Result<u32, Failure> {
        if x & !mask(self.n) != 0 {
            return Err(Failure::Invalid);
        }
        Ok(self
            .actions
            .get(a as usize)
            .ok_or(Failure::Invalid)?
            .apply(x))
    }
    fn search(
        &self,
        start: u32,
        goal: u32,
        component: u32,
        limit: usize,
        used: &mut usize,
    ) -> Result<Vec<u8>, Failure> {
        let start = start & component;
        let goal = goal & component;
        if start == goal {
            return Ok(Vec::new());
        }
        let candidates: Vec<_> = self
            .actions
            .iter()
            .enumerate()
            .filter(|(_, a)| a.footprint() != 0 && a.footprint() & !component == 0)
            .collect();
        let mut parents: HashMap<u32, (u32, u8)> = HashMap::from([(start, (start, 0))]);
        let mut queue = VecDeque::from([start]);
        while let Some(x) = queue.pop_front() {
            for &(j, a) in &candidates {
                if *used >= limit {
                    return Err(Failure::Budget);
                }
                *used += 1;
                let y = a.apply(x) & component;
                if parents.contains_key(&y) {
                    continue;
                }
                parents.insert(y, (x, j as u8));
                if y == goal {
                    let mut path = Vec::new();
                    let mut v = y;
                    while v != start {
                        let (p, action) = parents[&v];
                        path.push(action);
                        v = p;
                    }
                    path.reverse();
                    return Ok(path);
                }
                queue.push_back(y);
            }
        }
        Err(Failure::Unreachable)
    }
    pub fn plan(
        &self,
        start: u32,
        goal: u32,
        budget: usize,
        factored: bool,
    ) -> Result<Plan, Failure> {
        if (start | goal) & !mask(self.n) != 0 || budget > 1_000_000 {
            return Err(Failure::Invalid);
        }
        let mut expansions = 0;
        let mut skills = Vec::new();
        if factored {
            for &c in &self.components {
                let path = self.search(start, goal, c, budget, &mut expansions)?;
                if !path.is_empty() {
                    skills.push(path);
                }
            }
        } else {
            skills.push(self.search(start, goal, mask(self.n), budget, &mut expansions)?);
        }
        let plan = Plan { skills, expansions };
        let end = plan
            .steps()
            .fold(start, |x, a| self.actions[a as usize].apply(x));
        if end != goal {
            return Err(Failure::Inconsistent);
        }
        Ok(plan)
    }
}

/// Acquired local skills are reusable across unseen combinations of goals.
/// Lifetime ties skills to their exact immutable causal model. Fixed payload
/// and entry budgets; an exhausted book still plans without remembering.
pub struct SkillBook<'a> {
    model: &'a Hierarchy,
    skills: HashMap<(u32, u32, u32), Vec<u8>>,
    bytes: usize,
    limit: usize,
    hits: usize,
}
impl<'a> SkillBook<'a> {
    pub fn new(model: &'a Hierarchy, limit: usize) -> Result<Self, Failure> {
        if limit > 1024 * 1024 {
            return Err(Failure::Invalid);
        }
        Ok(Self {
            model,
            skills: HashMap::new(),
            bytes: 0,
            limit,
            hits: 0,
        })
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn hits(&self) -> usize {
        self.hits
    }
    pub fn len(&self) -> usize {
        self.skills.len()
    }
    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }
    pub fn plan(&mut self, start: u32, goal: u32, budget: usize) -> Result<Plan, Failure> {
        if (start | goal) & !mask(self.model.n) != 0 || budget > 1_000_000 {
            return Err(Failure::Invalid);
        }
        let mut used = 0;
        let mut skills = Vec::new();
        for &c in &self.model.components {
            let key = (c, start & c, goal & c);
            if key.1 == key.2 {
                continue;
            }
            let path = if let Some(p) = self.skills.get(&key) {
                self.hits += 1;
                p.clone()
            } else {
                let p = self.model.search(start, goal, c, budget, &mut used)?;
                let cost = 12 + p.len();
                if self.skills.len() < 4096 && self.bytes + cost <= self.limit {
                    self.bytes += cost;
                    self.skills.insert(key, p.clone());
                }
                p
            };
            skills.push(path);
        }
        let plan = Plan {
            skills,
            expansions: used,
        };
        let end = plan
            .steps()
            .fold(start, |x, a| self.model.actions[a as usize].apply(x));
        if end != goal {
            return Err(Failure::Inconsistent);
        }
        Ok(plan)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn adaptive_counterexamples_budget_and_validation() {
        let law = |x: u32| (x & !8) | (u32::from(x & 7 == 7) << 3);
        let inputs: Vec<_> = (0..16).collect();
        let mut observed = std::collections::HashSet::new();
        let (a, n) = discover_action_adaptive(4, &inputs, &inputs, 64, |x| {
            assert!(observed.insert(x));
            Ok(law(x))
        })
        .unwrap();
        assert_eq!(n, 16);
        assert!(inputs.iter().all(|&x| a.apply(x) == law(x)));
        assert_eq!(
            discover_action_adaptive(4, &[0], &[7], 64, |x| Ok(law(x))),
            Err(Failure::Inconsistent)
        );
        assert_eq!(
            discover_action_adaptive(4, &[0, 1], &[7], 1, |x| Ok(law(x))),
            Err(Failure::Budget)
        );
    }
    #[test]
    fn discovers_three_way_dependency_and_independent_goals() {
        let a = |x: u32| x ^ (u32::from(x & 7 == 7) << 3);
        let b = |x: u32| x ^ 16;
        let anchors: Vec<_> = (0..32).collect();
        let (a, _) = discover_action(5, &anchors, &anchors, 1000, a).unwrap();
        let (b, _) = discover_action(5, &anchors, &anchors, 1000, b).unwrap();
        let h = Hierarchy::new(5, vec![a, b]).unwrap();
        assert_eq!(h.components(), &[15, 16]);
        let p = h.plan(7, 31, 100, true).unwrap();
        assert_eq!(p.steps().count(), 2);
        assert_eq!(h.plan(0, 1, 100, true), Err(Failure::Unreachable));
    }
    #[test]
    fn bounds_and_false_independence() {
        let a = |x: u32| x ^ 3;
        assert_eq!(discover_action(2, &[0], &[0], 1, a), Err(Failure::Budget));
        let (a, _) = discover_action(2, &[0, 3], &[0, 1, 2, 3], 32, a).unwrap();
        let h = Hierarchy::new(2, vec![a]).unwrap();
        assert_eq!(h.components(), &[3]);
        assert_eq!(h.plan(0, 3, 0, true), Err(Failure::Budget));
        assert_eq!(h.plan(4, 3, 10, true), Err(Failure::Invalid));
    }
    #[test]
    fn checkpoint_reuse_and_revision() {
        let a = [0, 1, 2, 3];
        let (t, _) = discover_action(2, &a, &a, 64, |x| x ^ 1).unwrap();
        let (u, _) = discover_action(2, &a, &a, 64, |x| x ^ 2).unwrap();
        let h = Hierarchy::new(2, vec![t, u]).unwrap();
        let bytes = h.checkpoint();
        let restored = Hierarchy::restore(&bytes).unwrap();
        assert_eq!(restored.components(), &[1, 2]);
        let mut book = SkillBook::new(&restored, 64).unwrap();
        assert_eq!(book.plan(0, 3, 10).unwrap().steps().count(), 2);
        assert_eq!(book.plan(0, 3, 0).unwrap().expansions, 0);
        assert_eq!(book.hits(), 2);
        let mut bad = bytes;
        bad[5] ^= 1;
        assert!(Hierarchy::restore(&bad).is_err());
        let (v, _) = discover_action(2, &a, &a, 64, |x| x ^ 3).unwrap();
        let changed = restored.revise(0, v).unwrap();
        assert_eq!(changed.components(), &[3]);
    }
}
