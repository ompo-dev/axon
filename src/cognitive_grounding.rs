//! Experimental grounding boundary: raw sensory events -> acquired concepts ->
//! cross-modal associations -> causal plans. Finite, closed-world contracts.
use crate::cognitive_hierarchy::{Failure, Hierarchy, MAX_ACTIONS, Plan, discover_action_checked};
use crate::cognitive_sensory::{Bits, Tissue, decode_limit, or};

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
