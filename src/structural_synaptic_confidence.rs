//! Read-only split-calibration over a frozen individual. No training,
//! no assertion of coverage under distribution shift.
use super::{Error, Model, State, Transition, vector};
use serde::Serialize;
use std::mem::size_of;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "kebab-case")]
pub enum ConfidenceDecision {
    Accepted,
    OutsideObservedRange,
    IntervalTooWide,
}

#[derive(Serialize)]
pub struct Confidence {
    pub prediction: Transition,
    /// Simultaneous per-coordinate absolute-error radius, not a probability.
    pub radius: f64,
    pub decision: ConfidenceDecision,
    pub work: usize,
    pub live_bytes: usize,
}

/// Sticky alarm over non-overlapping blocks of independently verified
/// predictions. Requires actual feedback; cannot detect unobserved drift.
#[derive(Debug, Clone)]
pub struct DriftMonitor {
    block: usize,
    threshold: usize,
    seen: usize,
    breaches: usize,
    verified: usize,
    alarm_at: Option<usize>,
}

impl DriftMonitor {
    pub fn new(block: usize, threshold: usize) -> Result<Self, Error> {
        if !(4..=64).contains(&block) || !(1..=block).contains(&threshold) {
            return Err(Error::Invalid("drift monitor"));
        }
        Ok(Self {
            block,
            threshold,
            seen: 0,
            breaches: 0,
            verified: 0,
            alarm_at: None,
        })
    }

    /// Returns the number of verified observations at the first alarm.
    /// No mutation on invalid feedback; reset requires an explicit new monitor.
    pub fn verify(
        &mut self,
        prediction: &Confidence,
        actual: &[f32],
    ) -> Result<Option<usize>, Error> {
        vector(actual, prediction.prediction.output.len())?;
        if !prediction.radius.is_finite()
            || prediction.radius < 0.0
            || prediction.prediction.output.is_empty()
            || prediction.prediction.output.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("drift prediction"));
        }
        let breach = prediction
            .prediction
            .output
            .iter()
            .zip(actual)
            .any(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() > prediction.radius);
        self.verified = self.verified.checked_add(1).ok_or(Error::Budget)?;
        self.seen += 1;
        self.breaches += usize::from(breach);
        if self.seen == self.block {
            if self.breaches >= self.threshold && self.alarm_at.is_none() {
                self.alarm_at = Some(self.verified);
            }
            self.seen = 0;
            self.breaches = 0;
        }
        Ok(self.alarm_at)
    }
}

/// Finite-horizon mixture of likelihood ratios over possible change points.
/// For a fixed conditional null breach bound p0, the mixture is a
/// nonnegative supermartingale; a crossing of 1/alpha is anytime-valid.
/// Estimating p0 or using dependent/nonrepresentative feedback can invalidate
/// that assumption. The reference bound below assumes iid reference errors.
#[derive(Debug, Clone)]
pub struct SequentialDrift {
    horizon: usize,
    verified: usize,
    log_sum: f64,
    hit_log: f64,
    miss_log: f64,
    log_threshold: f64,
    alarm_at: Option<usize>,
    pub null_upper: f64,
}

impl SequentialDrift {
    /// Conservative one-sided Hoeffding bound from independent reference
    /// feedback. A separate reference risk must be added to alarm risk.
    pub fn from_reference(
        breaches: usize,
        count: usize,
        reference_risk: f64,
        alarm_risk: f64,
        horizon: usize,
    ) -> Result<Self, Error> {
        if !(32..=4096).contains(&count)
            || breaches > count
            || !reference_risk.is_finite()
            || !(0.0..1.0).contains(&reference_risk)
            || reference_risk == 0.0
        {
            return Err(Error::Invalid("drift reference"));
        }
        let n = count as f64;
        let upper = breaches as f64 / n + ((-reference_risk.ln()) / (2.0 * n)).sqrt();
        // If the reference already has almost universal errors, it provides
        // no useful distinction from a worse regime: explicitly refuse.
        if upper >= 0.95 {
            return Err(Error::Unsupported);
        }
        let alternative = upper + (1.0 - upper) * 0.7;
        Self::new(upper, alternative, alarm_risk, horizon)
    }

    pub fn new(p0: f64, p1: f64, alpha: f64, horizon: usize) -> Result<Self, Error> {
        if !(p0.is_finite()
            && p1.is_finite()
            && alpha.is_finite()
            && 0.0 < p0
            && p0 < p1
            && p1 < 1.0
            && 0.0 < alpha
            && alpha < 1.0)
            || !(1..=4096).contains(&horizon)
        {
            return Err(Error::Invalid("sequential drift"));
        }
        Ok(Self {
            horizon,
            verified: 0,
            log_sum: f64::NEG_INFINITY,
            hit_log: p1.ln() - p0.ln(),
            miss_log: (-p1).ln_1p() - (-p0).ln_1p(),
            log_threshold: -alpha.ln(),
            alarm_at: None,
            null_upper: p0,
        })
    }

    pub fn verified(&self) -> usize {
        self.verified
    }

    pub fn verify(
        &mut self,
        prediction: &Confidence,
        actual: &[f32],
    ) -> Result<Option<usize>, Error> {
        vector(actual, prediction.prediction.output.len())?;
        if !prediction.radius.is_finite()
            || prediction.radius < 0.0
            || prediction.prediction.output.is_empty()
            || prediction.prediction.output.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Invalid("drift prediction"));
        }
        let breach = prediction
            .prediction
            .output
            .iter()
            .zip(actual)
            .any(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() > prediction.radius);
        self.observe(breach)
    }

    /// Only verified labels count. Missing or delayed labels are not
    /// fabricated as successes. Caller owns order, uniqueness, provenance.
    pub fn observe(&mut self, breach: bool) -> Result<Option<usize>, Error> {
        if self.verified == self.horizon {
            return Err(Error::Budget);
        }
        self.verified += 1;
        if self.alarm_at.is_some() {
            return Ok(self.alarm_at);
        }
        self.log_sum =
            log_add(self.log_sum, 0.0) + if breach { self.hit_log } else { self.miss_log };
        let remaining = (self.horizon - self.verified) as f64;
        let log_e = log_add(self.log_sum, remaining.ln()) - (self.horizon as f64).ln();
        if log_e >= self.log_threshold {
            self.alarm_at = Some(self.verified);
        }
        Ok(self.alarm_at)
    }
}

fn log_add(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if b == f64::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// The immutable borrow prevents a learned state from changing after
/// calibration. Dropping the guard releases the state for learning.
pub struct Calibrated<'a> {
    model: &'a Model,
    state: &'a State,
    ranges: Vec<(f32, f32)>,
    radius: f64,
    pub calibration_work: usize,
    pub calibration_live_bytes: usize,
}

impl<'a> Calibrated<'a> {
    /// Observed input bounds and separate labelled calibration examples.
    /// alpha_bps=1000 is 90% marginal simultaneous vector coverage under
    /// exchangeability with the calibration set, not a guarantee per query.
    /// Provenance and split independence are the caller's responsibility.
    pub fn fit(
        model: &'a Model,
        state: &'a State,
        observed: &[&[f32]],
        calibration: &[(&[f32], &[f32])],
        alpha_bps: usize,
        max_work: usize,
        max_live: usize,
    ) -> Result<Self, Error> {
        let d = model.genes.dimensions;
        let n = calibration.len();
        if observed.is_empty()
            || observed.len() > 512
            || !(32..=512).contains(&n)
            || !(1..10_000).contains(&alpha_bps)
            || max_work > 2_000_000
        {
            return Err(Error::Invalid("confidence calibration"));
        }
        let rank = ((n + 1) * (10_000 - alpha_bps)).div_ceil(10_000);
        if rank == 0 || rank > n {
            return Err(Error::Invalid("confidence sample size"));
        }
        let overhead = size_of::<Self>() + d * size_of::<(f32, f32)>() + n * size_of::<f64>();
        let inner_live = max_live.checked_sub(overhead).ok_or(Error::Budget)?;
        let mut work = observed.len() * d * 3;
        if work >= max_work {
            return Err(Error::Budget);
        }
        let mut ranges = vec![(f32::INFINITY, f32::NEG_INFINITY); d];
        for x in observed {
            vector(x, d)?;
            for (range, &v) in ranges.iter_mut().zip(*x) {
                range.0 = range.0.min(v);
                range.1 = range.1.max(v);
            }
        }
        let mut residuals = Vec::with_capacity(n);
        let mut peak = overhead;
        for &(x, y) in calibration {
            vector(y, d)?;
            let prediction = model.query(
                state,
                x,
                max_work.checked_sub(work).ok_or(Error::Budget)?,
                inner_live,
            )?;
            peak = peak.max(prediction.live_bytes + overhead);
            work += prediction.work + 4 * d;
            if work > max_work {
                return Err(Error::Budget);
            }
            let e = prediction
                .output
                .iter()
                .zip(y)
                .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
                .fold(0.0_f64, f64::max);
            residuals.push(e);
        }
        // Charge actual comparison count; stable equal-value ordering is irrelevant.
        residuals.sort_unstable_by(|a, b| {
            work += 1;
            a.total_cmp(b)
        });
        if work > max_work {
            return Err(Error::Budget);
        }
        Ok(Self {
            model,
            state,
            ranges,
            radius: residuals[rank - 1],
            calibration_work: work,
            calibration_live_bytes: peak,
        })
    }

    pub fn radius(&self) -> f64 {
        self.radius
    }

    pub fn query(
        &self,
        key: &[f32],
        tolerance: f64,
        max_work: usize,
        max_live: usize,
    ) -> Result<Confidence, Error> {
        if !tolerance.is_finite() || tolerance < 0.0 || max_work > 2_000_000 {
            return Err(Error::Invalid("confidence tolerance"));
        }
        vector(key, self.ranges.len())?;
        let overhead = size_of::<Self>()
            + self.ranges.len() * size_of::<(f32, f32)>()
            + size_of::<Confidence>();
        let check_work = 2 * key.len() + 1;
        let outside = key
            .iter()
            .zip(&self.ranges)
            .any(|(&v, &(lo, hi))| v < lo || v > hi);
        let prediction = self.model.query(
            self.state,
            key,
            max_work.checked_sub(check_work).ok_or(Error::Budget)?,
            max_live.checked_sub(overhead).ok_or(Error::Budget)?,
        )?;
        let decision = if outside {
            ConfidenceDecision::OutsideObservedRange
        } else if self.radius > tolerance {
            ConfidenceDecision::IntervalTooWide
        } else {
            ConfidenceDecision::Accepted
        };
        let work = prediction.work + check_work;
        let live_bytes = prediction.live_bytes + overhead;
        Ok(Confidence {
            prediction,
            radius: self.radius,
            decision,
            work,
            live_bytes,
        })
    }
}

#[cfg(test)]
mod sequential_tests {
    use super::*;

    #[test]
    fn likelihood_mixture_matches_explicit_change_points() {
        let mut m = SequentialDrift::new(0.2, 0.8, 0.05, 32).unwrap();
        let mut explicit = Vec::<f64>::new();
        for (i, b) in [false, true, false, true, true, false, true, true]
            .into_iter()
            .enumerate()
        {
            explicit.push(1.0);
            for e in &mut explicit {
                *e *= if b { 4.0 } else { 0.25 };
            }
            m.observe(b).unwrap();
            assert!((m.log_sum.exp() - explicit.iter().sum::<f64>()).abs() < 1e-8);
            assert_eq!(m.verified(), i + 1);
        }
    }

    #[test]
    fn horizon_risk_and_sticky_alarm() {
        assert!(SequentialDrift::new(0.2, 0.1, 0.05, 32).is_err());
        assert!(SequentialDrift::from_reference(32, 32, 0.025, 0.025, 32).is_err());
        let mut m = SequentialDrift::from_reference(10, 128, 0.025, 0.025, 64).unwrap();
        assert!(m.null_upper > 10.0 / 128.0);
        for _ in 0..16 {
            assert_eq!(m.observe(false).unwrap(), None);
        }
        let first = (0..32).find_map(|_| m.observe(true).unwrap()).unwrap();
        assert!(first > 16 && first <= 32);
        while m.verified() < 64 {
            assert_eq!(m.observe(false).unwrap(), Some(first));
        }
        assert!(m.observe(false).is_err());
        assert_eq!(m.verified(), 64);
    }

    #[test]
    fn bernoulli_null_control() {
        let mut seed = 0x49a6_1f42_20d7_783b_u64;
        for p0 in [0.1, 0.2, 0.4] {
            let mut alarms = 0;
            for _ in 0..10_000 {
                let mut m = SequentialDrift::new(p0, p0 + (1.0 - p0) * 0.7, 0.025, 256).unwrap();
                for _ in 0..256 {
                    // Fixed, reproducible Monte Carlo under the known null,
                    // independent of the synthetic learning datasets.
                    let u =
                        (super::super::random(&mut seed) >> 11) as f64 / 9_007_199_254_740_992.0;
                    if m.observe(u < p0).unwrap().is_some() {
                        alarms += 1;
                        break;
                    }
                }
            }
            println!("AXON_BERNOULLI_NULL p0={p0} alarms={alarms}/10000");
            assert!(alarms <= 350, "unexpected null alarm inflation");
        }
    }
}
