//! Bounded, serial representation selection. The caller supplies verified
//! pilot training and separate validation examples; no test set is accepted.
use super::{Error, Genes, Mode, Model, State, vector};
use serde::Serialize;
use std::mem::size_of;

#[derive(Debug, Clone, Copy)]
pub struct PilotBudget {
    pub writes_per_candidate: usize,
    pub max_work: usize,
    pub max_live: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct PilotCandidate {
    pub genes: Genes,
    pub validation_mse: f64,
    pub work: usize,
    pub writes: usize,
    pub local_live: usize,
}

pub struct PilotSelection {
    pub model: Model,
    pub state: State,
    pub candidates: Vec<PilotCandidate>,
    pub selected: usize,
    /// Includes ALL pilot transitions and validation scoring, not just winner.
    pub work: usize,
    /// Accounted model/state/scratch payload, not process RSS.
    pub local_live: usize,
}

/// Serial pilot: keep the best learned candidate, discard the others.
/// Minimize validation MSE; ties keep the earlier candidate.
/// Caller owns provenance, split disjointness and subsequent training.
/// Candidate construction and allocator/IO costs are not in work units.
pub fn select_representation(
    candidates: &[Genes],
    scope: &str,
    training: &[(&[f32], &[f32])],
    validation: &[(&[f32], &[f32])],
    budget: PilotBudget,
) -> Result<PilotSelection, Error> {
    if candidates.is_empty()
        || candidates.len() > 8
        || !(1..=512).contains(&training.len())
        || !(1..=128).contains(&validation.len())
        || !(1..=512).contains(&budget.writes_per_candidate)
        || !(1..=2_000_000).contains(&budget.max_work)
    {
        return Err(Error::Invalid("selection budget/data"));
    }
    let d = candidates[0].dimensions;
    for g in candidates {
        g.validate()?;
        if g.dimensions != d || g.position != super::Position::None {
            return Err(Error::Invalid("selection candidate shape"));
        }
    }
    for &(x, y) in training.iter().chain(validation) {
        vector(x, d)?;
        vector(y, d)?;
    }
    let overhead = size_of::<PilotSelection>() + candidates.len() * size_of::<PilotCandidate>();
    let mut receipts = Vec::with_capacity(candidates.len());
    let mut best: Option<(Model, State, usize, f64)> = None;
    let mut work = 0usize;
    let mut live = overhead;
    for &genes in candidates {
        let model = Model::new(genes)?;
        let mut state = model.begin(scope, Mode::Association)?;
        let retained = best
            .as_ref()
            .map_or(0, |(m, s, _, _)| m.retained_bytes() + s.retained_bytes());
        let outer = overhead + retained + model.retained_bytes();
        let inner_live = budget.max_live.checked_sub(outer).ok_or(Error::Budget)?;
        let mut local_work = 0;
        let mut local_live = 0;
        for i in 0..budget.writes_per_candidate {
            let (x, y) = training[i % training.len()];
            let remaining = budget.max_work.checked_sub(work).ok_or(Error::Budget)?;
            let r = model.associate(&mut state, x, y, remaining, inner_live)?;
            work += r.work;
            local_work += r.work;
            local_live = local_live.max(outer + r.live_bytes);
        }
        let mut loss = 0.0;
        for &(x, y) in validation {
            let remaining = budget.max_work.checked_sub(work).ok_or(Error::Budget)?;
            let r = model.query(&state, x, remaining, inner_live)?;
            let cost = r.work + 4 * d + 1;
            work += cost;
            local_work += cost;
            if work > budget.max_work {
                return Err(Error::Budget);
            }
            local_live = local_live.max(outer + r.live_bytes);
            loss += r
                .output
                .iter()
                .zip(y)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
                .sum::<f64>()
                / d as f64;
        }
        loss /= validation.len() as f64;
        live = live.max(local_live);
        let index = receipts.len();
        receipts.push(PilotCandidate {
            genes,
            validation_mse: loss,
            work: local_work,
            writes: budget.writes_per_candidate,
            local_live,
        });
        if best.as_ref().is_none_or(|(_, _, _, mse)| loss < *mse) {
            best = Some((model, state, index, loss));
        }
    }
    let (model, state, selected, _) = best.ok_or(Error::Unsupported)?;
    Ok(PilotSelection {
        model,
        state,
        candidates: receipts,
        selected,
        work,
        local_live: live,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn selection_charges_losers_and_returns_the_trained_winner() {
        let g = Genes {
            seed: 907,
            dimensions: 4,
            neurons: 40,
            layers: 1,
            position: super::super::Position::None,
            rule: super::super::Rule::AffineDelta,
            decay: 1.0,
            learning_rate: 0.5,
        };
        let mut h = g;
        h.rule = super::super::Rule::LegendreDelta;
        let train = [([0.0; 4], [0.1; 4]), ([0.5; 4], [0.2; 4])];
        let valid = [([0.25; 4], [0.15; 4])];
        let training = train.each_ref().map(|(x, y)| (x.as_slice(), y.as_slice()));
        let validation = valid.each_ref().map(|(x, y)| (x.as_slice(), y.as_slice()));
        let mut budget = PilotBudget {
            writes_per_candidate: 48,
            max_work: 200_000,
            max_live: 262_144,
        };
        let result =
            select_representation(&[g, h], "pilot", &training, &validation, budget).unwrap();
        assert_eq!(result.state.position(), 48);
        assert_eq!(
            result.model.genes(),
            result.candidates[result.selected].genes
        );
        assert_eq!(
            result.work,
            result.candidates.iter().map(|r| r.work).sum::<usize>()
        );
        assert!(result.work > result.candidates[result.selected].work);
        budget.max_work = result.work - 1;
        assert!(select_representation(&[g, h], "pilot", &training, &validation, budget).is_err());
        budget.max_work = 200_000;
        budget.max_live = 1;
        assert!(select_representation(&[g, h], "pilot", &training, &validation, budget).is_err());
    }
}
