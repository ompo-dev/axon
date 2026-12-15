//! Experimental grounding boundary: raw sensory events -> acquired concepts ->
//! cross-modal associations -> causal plans. Finite, closed-world contracts.
use crate::cognitive_hierarchy::{
    Failure, Hierarchy, MAX_ACTIONS, Plan, discover_action_adaptive, discover_action_checked,
};
use crate::cognitive_sensory::{Bits, Tissue, and, decode_limit, or};

#[derive(Clone, Debug)]
pub struct Concepts {
    patterns: Vec<Bits>,
}
impl Concepts {
    pub fn learn(events: impl IntoIterator<Item = (Bits, Bits)>) -> Result<Self, Failure> {
        let mut t = Tissue::default();
        let mut n = 0;
        for (a, b) in events {
            n += 1;
            if n > 8192 {
                return Err(Failure::Budget);
            }
            t.observe(a, b);
        }
        let patterns = t.consolidate();
        if patterns.is_empty() || patterns.len() > 32 {
            return Err(Failure::Inconsistent);
        }
        Ok(Self { patterns })
    }
    pub fn len(&self) -> usize {
        self.patterns.len()
    }
    pub fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }
    pub fn perceive(&self, raw: Bits) -> u32 {
        decode_limit(raw, &self.patterns, self.patterns.len()) as u32
    }
    pub fn render(&self, state: u32) -> Bits {
        self.patterns
            .iter()
            .enumerate()
            .filter(|(i, _)| state & (1 << i) != 0)
            .fold([0; 3], |x, (_, p)| or(x, *p))
    }
    pub fn logical_bytes(&self) -> usize {
        self.patterns.len() * 24
    }
}

#[derive(Clone, Debug)]
pub struct Grounding {
    first: Concepts,
    second: Concepts,
    links: Vec<u8>,
}
impl Grounding {
    /// Mutual best associations with a nonzero margin. No world entity IDs.
    /// Refuses a non-bijective or weak mapping rather than guessing.
    pub fn learn(
        first: Concepts,
        second: Concepts,
        paired: impl IntoIterator<Item = (Bits, Bits)>,
    ) -> Result<Self, Failure> {
        let n = first.len();
        if n != second.len() {
            return Err(Failure::Inconsistent);
        }
        let mut a = [0u32; 32];
        let mut b = a;
        let mut joint = [[0u32; 32]; 32];
        let mut count = 0;
        for (x, y) in paired {
            count += 1;
            if count > 8192 {
                return Err(Failure::Budget);
            }
            let x = first.perceive(x);
            let y = second.perceive(y);
            for i in 0..n {
                a[i] += u32::from(x & (1 << i) != 0);
                b[i] += u32::from(y & (1 << i) != 0);
                for (j, cell) in joint[i][..n].iter_mut().enumerate() {
                    *cell += u32::from(x & (1 << i) != 0 && y & (1 << j) != 0);
                }
            }
        }
        if count < 8 {
            return Err(Failure::Inconsistent);
        }
        let sim = |i: usize, j: usize| {
            f64::from(joint[i][j]) / (f64::from(a[i]) * f64::from(b[j])).sqrt().max(1.)
        };
        let mut links = Vec::new();
        let mut used = 0u32;
        for i in 0..n {
            let mut row: Vec<_> = (0..n).map(|j| (sim(i, j), j)).collect();
            row.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
            let (v, j) = row[0];
            if v < 0.55
                || row.get(1).is_some_and(|x| v - x.0 < 0.08)
                || used & (1 << j) != 0
                || (0..n).any(|k| k != i && sim(k, j) >= v)
            {
                return Err(Failure::Inconsistent);
            }
            used |= 1 << j;
            links.push(j as u8);
        }
        Ok(Self {
            first,
            second,
            links,
        })
    }
    pub fn first(&self) -> &Concepts {
        &self.first
    }
    pub fn second(&self) -> &Concepts {
        &self.second
    }
    pub fn goal(&self, raw: Bits) -> u32 {
        let y = self.second.perceive(raw);
        self.links
            .iter()
            .enumerate()
            .fold(0, |x, (i, &j)| x | (((y >> j) & 1) << i))
    }
    pub fn express(&self, x: u32) -> Bits {
        let y = self
            .links
            .iter()
            .enumerate()
            .fold(0, |y, (i, &j)| y | (((x >> i) & 1) << j));
        self.second.render(y)
    }
    /// Exact two-view decoding in the learned OR model. A concept is possible
    /// only if all its channels are present in both views. If the maximal
    /// compatible set explains the signal, it is unique iff removing any
    /// member destroys that explanation. Reject ambiguous observations.
    pub fn perceive_pair(&self, first: Bits, second: Bits) -> Result<u32, Failure> {
        let mut possible = 0u32;
        for (i, &j) in self.links.iter().enumerate() {
            let a = self.first.patterns[i];
            let b = self.second.patterns[j as usize];
            if and(a, first) == a && and(b, second) == b {
                possible |= 1 << i;
            }
        }
        let explains = |x| self.first.render(x) == first && self.express(x) == second;
        if !explains(possible) {
            return Err(Failure::Inconsistent);
        }
        let mut remaining = possible;
        while remaining != 0 {
            let j = remaining.trailing_zeros();
            let bit = 1u32 << j;
            remaining &= !bit;
            if explains(possible & !bit) {
                return Err(Failure::Inconsistent);
            }
        }
        Ok(possible)
    }
    pub fn logical_bytes(&self) -> usize {
        self.first.logical_bytes() + self.second.logical_bytes() + self.links.len()
    }
    fn plan(
        &self,
        model: &Hierarchy,
        initial: Bits,
        goal: Bits,
        budget: usize,
    ) -> Result<Plan, Failure> {
        if model.concept_count() != self.first.len() {
            return Err(Failure::Invalid);
        }
        let start = self.first.perceive(initial);
        let target = self.goal(goal);
        if self.first.render(start) != initial || self.express(target) != goal {
            return Err(Failure::Inconsistent);
        }
        model.plan(start, target, budget, true)
    }
}

/// Owns both the learned sensory vocabulary and the corresponding causal
/// model; a model from another sensory coordinate system cannot be substituted.
/// The host must provide an explicitly resettable, side-effect-free simulator.
pub struct GroundedPlanner {
    grounding: Grounding,
    model: Hierarchy,
}
impl GroundedPlanner {
    /// Complementary simultaneous observations can disambiguate overlapping
    /// signals. The callback remains a resettable, deterministic simulator.
    pub fn learn_paired(
        grounding: Grounding,
        actions: usize,
        anchors: &[u32],
        validation: &[u32],
        per_action_budget: usize,
        mut observe: impl FnMut(u8, (Bits, Bits)) -> Result<(Bits, Bits), Failure>,
    ) -> Result<(Self, usize), Failure> {
        if actions == 0 || actions > MAX_ACTIONS {
            return Err(Failure::Invalid);
        }
        let mut learned = Vec::new();
        let mut calls = 0;
        for j in 0..actions {
            let (a, n) = discover_action_adaptive(
                grounding.first.len(),
                anchors,
                validation,
                per_action_budget,
                |x| {
                    let raw = (grounding.first.render(x), grounding.express(x));
                    if grounding.perceive_pair(raw.0, raw.1)? != x {
                        return Err(Failure::Inconsistent);
                    }
                    let (a, b) = observe(j as u8, raw)?;
                    grounding.perceive_pair(a, b)
                },
            )?;
            learned.push(a);
            calls += n;
        }
        let model = Hierarchy::new(grounding.first.len(), learned)?;
        Ok((Self { grounding, model }, calls))
    }
    pub fn plan_paired(
        &self,
        initial: (Bits, Bits),
        goal: (Bits, Bits),
        budget: usize,
    ) -> Result<Plan, Failure> {
        let x = self.grounding.perceive_pair(initial.0, initial.1)?;
        let y = self.grounding.perceive_pair(goal.0, goal.1)?;
        self.model.plan(x, y, budget, true)
    }
    pub fn learn(
        grounding: Grounding,
        actions: usize,
        anchors: &[u32],
        validation: &[u32],
        per_action_budget: usize,
        mut observe: impl FnMut(u8, Bits) -> Result<Bits, Failure>,
    ) -> Result<(Self, usize), Failure> {
        if actions == 0 || actions > MAX_ACTIONS {
            return Err(Failure::Invalid);
        }
        let mut learned = Vec::new();
        let mut calls = 0;
        for j in 0..actions {
            let (a, n) = discover_action_checked(
                grounding.first.len(),
                anchors,
                validation,
                per_action_budget,
                |x| {
                    let raw = grounding.first.render(x);
                    if grounding.first.perceive(raw) != x {
                        return Err(Failure::Inconsistent);
                    }
                    let y = observe(j as u8, raw)?;
                    let z = grounding.first.perceive(y);
                    if grounding.first.render(z) != y {
                        return Err(Failure::Inconsistent);
                    }
                    Ok(z)
                },
            )?;
            learned.push(a);
            calls += n;
        }
        let model = Hierarchy::new(grounding.first.len(), learned)?;
        Ok((Self { grounding, model }, calls))
    }
    pub fn grounding(&self) -> &Grounding {
        &self.grounding
    }
    pub fn model(&self) -> &Hierarchy {
        &self.model
    }
    pub fn plan(&self, initial: Bits, goal: Bits, budget: usize) -> Result<Plan, Failure> {
        self.grounding.plan(&self.model, initial, goal, budget)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn complementary_signals_resolve_overlap_but_refuse_ambiguity() {
        let ground = Grounding {
            first: Concepts {
                patterns: vec![[3, 0, 0], [6, 0, 0], [7, 0, 0]],
            },
            second: Concepts {
                patterns: vec![[0, 1, 0], [0, 2, 0], [0, 4, 0]],
            },
            links: vec![0, 1, 2],
        };
        for state in 0..8 {
            assert_eq!(
                ground.perceive_pair(ground.first.render(state), ground.express(state)),
                Ok(state)
            );
        }
        let ambiguous = Grounding {
            first: ground.first.clone(),
            second: ground.first.clone(),
            links: vec![0, 1, 2],
        };
        assert_eq!(
            ambiguous.perceive_pair([7, 0, 0], [7, 0, 0]),
            Err(Failure::Inconsistent)
        );
        assert_eq!(
            ground.perceive_pair([0, 0, 1], [0, 0, 0]),
            Err(Failure::Inconsistent)
        );
    }
    #[test]
    fn discovers_grounding_without_ids() {
        let a = [[7, 0, 0], [56, 0, 0]];
        let b = [[0, 7, 0], [0, 56, 0]];
        let learn = |p: [Bits; 2]| Concepts::learn((0..16).map(|i| ([0; 3], p[i % 2]))).unwrap();
        let ground = Grounding::learn(
            learn(a),
            learn(b),
            (0..32).map(|i| (a[i % 2], b[1 - i % 2])),
        )
        .unwrap();
        assert_eq!(ground.express(ground.first().perceive(a[0])), b[1]);
        assert!(
            Grounding::learn(
                learn(a),
                learn(b),
                (0..32).map(|_| (or(a[0], a[1]), or(b[0], b[1])))
            )
            .is_err()
        );
    }
}
