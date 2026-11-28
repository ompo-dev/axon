//! Counterfactual evaluation using an acquired model only. The host
//! supplies admissible actions and an objective, not the transition law.
use super::{Error, Graph, vector};
use serde::Serialize;

#[derive(Debug, Clone, Copy)]
pub struct ActionBudget {
    pub horizon: usize,
    pub max_queries: usize,
    pub max_work: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActionPlan {
    pub index: usize,
    pub predicted_loss: f64,
    pub queries: usize,
    pub work_bound: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct ExperimentChoice {
    pub index: usize,
    /// Squared norm in the acquired orthogonal coordinates.
    /// A leverage heuristic, not a calibrated error probability.
    pub leverage: f64,
    pub candidates: usize,
    pub work_bound: usize,
}

fn loss(a: &[f32], b: &[f32]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum()
}

impl Graph {
    /// Choose an intervention by novelty in the learned basis, without
    /// an objective value, target label, or access to the environment law.
    /// The caller executes it and supplies the resulting observation.
    pub fn experiment(
        &self,
        candidates: &[&[f32]],
        max_work: usize,
    ) -> Result<ExperimentChoice, Error> {
        if self.basis.is_empty() || candidates.is_empty() || candidates.len() > 64 {
            return Err(Error::Invalid("experiment candidates"));
        }
        let width = self.genes.dimensions + 1 + self.links.len();
        let work = candidates.len() * (8 * width * width + 16 * width + 64);
        if work > max_work {
            return Err(Error::Budget);
        }
        let mut best = None;
        for (index, x) in candidates.iter().enumerate() {
            let q = self.coordinates(x, true)?;
            let value = q.iter().map(|v| v * v).sum::<f64>();
            if !value.is_finite() {
                return Err(Error::Invalid("experiment leverage"));
            }
            if best.is_none_or(|(_, v)| value > v) {
                best = Some((index, value));
            }
        }
        let (index, leverage) = best.ok_or(Error::Unsupported)?;
        Ok(ExperimentChoice {
            index,
            leverage,
            candidates: candidates.len(),
            work_bound: work,
        })
    }

    /// Search over action sequences for an external goal. Uses no
    /// environment calls, labels or mutations. Replan after actual feedback.
    /// Charged conservative scalar-work bound, not physical FLOPs.
    pub fn plan(
        &self,
        state: &[f32],
        goal: &[f32],
        actions: &[&[f32]],
        budget: ActionBudget,
    ) -> Result<ActionPlan, Error> {
        if self.basis.is_empty()
            || state.is_empty()
            || state.len() >= self.genes.dimensions
            || actions.is_empty()
            || actions.len() > 16
            || !(1..=3).contains(&budget.horizon)
        {
            return Err(Error::Invalid("action plan shape"));
        }
        vector(state, state.len())?;
        vector(goal, state.len())?;
        for a in actions {
            vector(a, self.genes.dimensions - state.len())?;
        }
        let mut queries = 0;
        let mut level = 1;
        for _ in 0..budget.horizon {
            level *= actions.len();
            queries += level;
        }
        let width = self.genes.dimensions + 1 + self.links.len();
        let work = queries * (8 * width * width + 8 * width * self.genes.dimensions + 64);
        if queries > budget.max_queries || work > budget.max_work {
            return Err(Error::Budget);
        }
        struct Search<'a> {
            model: &'a Graph,
            goal: &'a [f32],
            actions: &'a [&'a [f32]],
            visited: usize,
        }
        impl Search<'_> {
            fn walk(&mut self, state: &[f32], action: &[f32], depth: usize) -> Result<f64, Error> {
                let mut key = Vec::with_capacity(self.model.genes.dimensions);
                key.extend_from_slice(state);
                key.extend_from_slice(action);
                let y = self.model.predict_regulated(&key)?;
                self.visited += 1;
                let next = y[..state.len()]
                    .iter()
                    .map(|&v| v as f32)
                    .collect::<Vec<_>>();
                vector(&next, state.len())?;
                let mut best = loss(&next, self.goal);
                if depth > 1 {
                    for &a in self.actions {
                        best = best.min(self.walk(&next, a, depth - 1)?);
                    }
                }
                Ok(best)
            }
        }
        let mut search = Search {
            model: self,
            goal,
            actions,
            visited: 0,
        };
        let mut best = None;
        for (i, &action) in actions.iter().enumerate() {
            let value = search.walk(state, action, budget.horizon)?;
            if best.is_none_or(|(_, v)| value < v) {
                best = Some((i, value));
            }
        }
        let (index, predicted_loss) = best.ok_or(Error::Unsupported)?;
        debug_assert_eq!(search.visited, queries);
        Ok(ActionPlan {
            index,
            predicted_loss,
            queries,
            work_bound: work,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structural::sequence::lexical_encoder::synaptic::growth::{
        GrowthGenes, GrowthPolicy,
    };
    #[test]
    fn planning_uses_acquired_dynamics_and_respects_budget() {
        let mut g = Graph::birth(GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 4,
            proposals: 32,
        })
        .unwrap();
        let rows: Vec<_> = [-1.0_f32, 0.0, 1.0]
            .into_iter()
            .flat_map(|s| {
                [-1.0_f32, 0.0, 1.0]
                    .into_iter()
                    .map(move |a| ([s, a], [s + 0.5 * a, 0.0]))
            })
            .collect();
        let data: Vec<_> = rows
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        g.develop(&data, 0, GrowthPolicy::Frozen, 1_000_000, 1_000_000)
            .unwrap();
        let before = g.checkpoint();
        let actions = [&[-1.0][..], &[0.0][..], &[1.0][..]];
        let budget = ActionBudget {
            horizon: 2,
            max_queries: 12,
            max_work: 1_000_000,
        };
        let p = g.plan(&[0.0], &[1.0], &actions, budget).unwrap();
        assert_eq!(p.index, 2);
        assert_eq!(p.queries, 12);
        assert!(p.predicted_loss < 1e-10);
        assert!(
            g.plan(
                &[0.0],
                &[1.0],
                &actions,
                ActionBudget {
                    max_queries: 11,
                    ..budget
                }
            )
            .is_err()
        );
        assert!(
            g.plan(
                &[0.0],
                &[1.0],
                &actions,
                ActionBudget {
                    max_work: p.work_bound - 1,
                    ..budget
                }
            )
            .is_err()
        );
        assert_eq!(before, g.checkpoint());
        let novel = [&[0.0, 0.0][..], &[1.0, 1.0][..]];
        let e = g.experiment(&novel, 100_000).unwrap();
        assert_eq!(e.index, 1);
        assert!(g.experiment(&novel, e.work_bound - 1).is_err());
        assert_eq!(before, g.checkpoint());
    }
}
