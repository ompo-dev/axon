use axon_uic::{
    cognitive_rule_metabolism::{Metabolism, Policy},
    cognitive_structure_growth::Growth,
};
use std::time::Instant;
struct Random(u64);
impl Random {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
}
fn main() {
    if std::env::args().any(|a| a == "--quadratic16") {
        quadratic16(axon_uic::cognitive_quadratic_growth::Policy::Fixed, false);
        return;
    }
    if std::env::args().any(|a| a == "--quadratic16-fresh") {
        use axon_uic::cognitive_quadratic_growth::Policy as P;
        for policy in [P::Fixed, P::EarlyStop, P::Guarded] {
            quadratic16(policy, true);
        }
        return;
    }
    let fresh_parity = std::env::args().any(|a| a == "--parity16-fresh");
    if fresh_parity || std::env::args().any(|a| a == "--parity16") {
        parity16(fresh_parity);
        return;
    }
    if std::env::args().any(|a| a == "--frontier5") {
        frontier5();
        return;
    }
    if std::env::args().any(|a| a == "--continuation") {
        continuation();
        return;
    }
    let v2 = std::env::args().any(|a| a == "--active-v2");
    if v2 || std::env::args().any(|a| a == "--active") {
        active(v2);
        return;
    }
    if std::env::args().any(|a| a == "--batch") {
        batch();
        return;
    }
    let fresh = std::env::args().any(|a| a == "--fresh");
    for noise in [0, 2, 5] {
        for arity in [2, 3, 4, 5] {
            for mode in ["previous", "bounded2", "growth4"] {
                let mut correct = 0u64;
                let mut unknown = 0u64;
                let mut wrong = 0u64;
                let mut reserve = 0;
                let mut exact = 0;
                let mut false_admissions = 0;
                let mut reuse = 0;
                let mut bytes = 0;
                let mut elapsed = 0.;
                let mut fits = 0;
                let mut projections = 0;
                for seed in 0..32 {
                    let mut r = Random(if fresh {
                        7_972_019 + seed * 83_117 + arity * 2_009
                    } else {
                        793_489 + seed * 29_711 + arity * 1_003
                    });
                    let mut bits = [0u8, 1, 2, 3, 4, 5, 6, 7];
                    for i in (1..8).rev() {
                        bits.swap(i, (r.next() as usize) % (i + 1));
                    }
                    // Alternate arbitrary essential truth tables; outside
                    // the representable class use parity of five variables.
                    let mut table = 0;
                    if arity == 5 {
                        for i in 0..32u32 {
                            table |= u32::from(i.count_ones() % 2 != 0) << i;
                        }
                    } else {
                        let count = 1 << arity;
                        loop {
                            table = r.next() & ((1u32 << count) - 1);
                            if (0..arity).all(|j| {
                                (0..count)
                                    .any(|i| ((table >> i) ^ (table >> (i ^ (1 << j)))) & 1 != 0)
                            }) {
                                break;
                            }
                        }
                    }
                    let value = |x: u8, phase: usize| {
                        let i = bits[..arity as usize]
                            .iter()
                            .enumerate()
                            .fold(0, |a, (j, &k)| a | (usize::from(x & (1 << k) != 0) << j));
                        (table & (1 << i) != 0) ^ (phase == 1)
                    };
                    let mut prior = Metabolism::new(Policy::Guarded);
                    let mut g = Growth::new(if mode == "bounded2" { 2 } else { 4 }).unwrap();
                    let start = Instant::now();
                    for phase in 0..3 {
                        for _ in 0..1024 {
                            let x = r.next() as u8;
                            let truth = value(x, phase);
                            let y = truth ^ (r.next() % 100 < noise);
                            let predicted = if mode == "previous" {
                                prior.predict(0, x)
                            } else {
                                g.predict(0, x)
                            };
                            match predicted {
                                Some(v) if v == truth => correct += 1,
                                Some(_) => wrong += 1,
                                None => unknown += 1,
                            }
                            if mode == "previous" {
                                prior.observe(0, x, y).unwrap();
                            } else {
                                g.observe(0, x, y).unwrap();
                            }
                        }
                        let mut good = 0;
                        for x in 0..=255 {
                            let got = if mode == "previous" {
                                prior.predict(0, x)
                            } else {
                                g.predict(0, x)
                            };
                            good += usize::from(got == Some(value(x, phase)));
                        }
                        reserve += good;
                        exact += usize::from(good == 256);
                        if arity == 5
                            && (if mode == "previous" {
                                prior.consolidated(0)
                            } else {
                                g.rule(0).is_some()
                            })
                        {
                            false_admissions += 1;
                        }
                    }
                    elapsed += start.elapsed().as_secs_f64() * 1000.;
                    if mode != "previous" {
                        let s = g.stats();
                        reuse += s.reuses;
                        fits += s.fits;
                        projections += s.projections;
                        let b = g.checkpoint();
                        bytes += b.len();
                        let restored = Growth::restore(&b).unwrap();
                        for x in 0..=255 {
                            assert_eq!(restored.predict(0, x), g.predict(0, x));
                        }
                    }
                }
                println!(
                    "{{\"noise\":{noise},\"arity\":{arity},\"mode\":\"{mode}\",\"correct\":{correct},\"wrong\":{wrong},\"unknown\":{unknown},\"reserve\":{reserve},\"reserve_n\":24576,\"exact_phases\":{exact},\"phases\":96,\"false_admissions\":{false_admissions},\"reuse\":{reuse},\"mean_bytes\":{},\"fits\":{fits},\"projections\":{projections},\"ms\":{elapsed}}}",
                    bytes as f64 / 32.
                );
            }
        }
    }
}

fn quadratic16(policy: axon_uic::cognitive_quadratic_growth::Policy, fresh: bool) {
    use axon_uic::cognitive_parity_growth::ParityGrowth;
    use axon_uic::cognitive_quadratic_growth::QuadraticGrowth;
    for family in ["affine", "quadratic", "cubic"] {
        for noise in [0, 2, 5] {
            let start = Instant::now();
            let mut exact = 0;
            let mut refused = 0;
            let mut wrong = 0;
            let mut prior_exact = 0;
            let mut prior_refused = 0;
            let mut prior_wrong = 0;
            let mut restores = 0;
            let mut max_snapshot = 0;
            let mut interventions = 0;
            let mut reuses = 0;
            let mut pre = [0u64; 3];
            let mut baseline = [0u64; 3];
            let mut uniform = [0u64; 3];
            let mut passive_baseline = [0u64; 3];
            let mut passive_exact = 0;
            let mut acquire = [0u64; 3];
            for seed in 0..32u64 {
                let mut rng = Random(
                    if fresh { 216_889_357 } else { 8_127_139 } + seed * 92731 + noise * 1459,
                );
                let linear = rng.next() as u16;
                let mut pairs = Vec::new();
                if family != "affine" {
                    for i in 0..16 {
                        for j in i + 1..16 {
                            if rng.next().is_multiple_of(3) {
                                pairs.push((1u16 << i) | (1u16 << j));
                            }
                        }
                    }
                    if pairs.is_empty() {
                        pairs.push(3);
                    }
                }
                let constant = rng.next().is_multiple_of(2);
                let cubic = if family == "cubic" { 0x8421u16 ^ 1 } else { 0 };
                let truth = |x: u16, phase: usize| {
                    let mut y =
                        constant ^ (!(linear & x).count_ones().is_multiple_of(2)) ^ (phase == 1);
                    for &p in &pairs {
                        y ^= x & p == p;
                    }
                    if cubic != 0 {
                        y ^= x & cubic == cubic;
                    }
                    y
                };
                let mut g = QuadraticGrowth::new(policy);
                let mut resumed = QuadraticGrowth::new(policy);
                let mut prior = ParityGrowth::default();
                let mut passive_prior = ParityGrowth::default();
                for (phase, acquisition) in acquire.iter_mut().enumerate() {
                    let mut first = None;
                    for step in 0..2048 {
                        let passive = rng.next() as u16;
                        let flip = rng.next() % 100 < noise as u32;
                        let x = g.suggest().unwrap_or(passive);
                        assert_eq!(g.suggest(), resumed.suggest());
                        let y = truth(x, phase);
                        let clean = truth(passive, phase);
                        for (p, counts) in [
                            (g.predict(passive), &mut uniform),
                            (passive_prior.predict(passive), &mut passive_baseline),
                        ] {
                            counts[if p == Some(clean) {
                                0
                            } else if p.is_some() {
                                1
                            } else {
                                2
                            }] += 1;
                        }
                        let p = g.predict(x);
                        assert_eq!(p, resumed.predict(x));
                        pre[if p == Some(y) {
                            0
                        } else if p.is_some() {
                            1
                        } else {
                            2
                        }] += 1;
                        let q = prior.predict(x);
                        baseline[if q == Some(y) {
                            0
                        } else if q.is_some() {
                            1
                        } else {
                            2
                        }] += 1;
                        g.observe(x, y ^ flip).unwrap();
                        resumed.observe(x, y ^ flip).unwrap();
                        prior.observe(x, y ^ flip);
                        passive_prior.observe(passive, clean ^ flip);
                        if first.is_none()
                            && g.predict(passive) == Some(truth(passive, phase))
                            && (0..32).all(|i| {
                                let v = (i * 2017) as u16;
                                g.predict(v) == Some(truth(v, phase))
                            })
                        {
                            first = Some(step + 1);
                        }
                        if step % 127 == 0 {
                            let b = resumed.snapshot();
                            max_snapshot = max_snapshot.max(b.len());
                            assert_eq!(b, g.snapshot());
                            resumed = QuadraticGrowth::restore(&b).unwrap();
                            restores += 1;
                        }
                    }
                    *acquisition += first.unwrap_or(2048) as u64;
                    assert_eq!(g.snapshot(), resumed.snapshot());
                    if g.predict(0).is_none() {
                        refused += 1;
                    } else if (0..=u16::MAX).all(|x| g.predict(x) == Some(truth(x, phase))) {
                        exact += 1;
                    } else {
                        wrong += 1;
                    }
                    if prior.predict(0).is_none() {
                        prior_refused += 1;
                    } else if (0..=u16::MAX).all(|x| prior.predict(x) == Some(truth(x, phase))) {
                        prior_exact += 1;
                    } else {
                        prior_wrong += 1;
                    }
                    passive_exact += usize::from(
                        (0..=u16::MAX).all(|x| passive_prior.predict(x) == Some(truth(x, phase))),
                    );
                }
                interventions += g.stats().interventions;
                reuses += g.stats().reused;
            }
            println!(
                "{{\"policy\":\"{policy:?}\",\"fresh\":{fresh},\"family\":\"{family}\",\"noise\":{noise},\"phases\":96,\"exact\":{exact},\"refused\":{refused},\"wrong\":{wrong},\"prior_exact\":{prior_exact},\"prior_refused\":{prior_refused},\"prior_wrong\":{prior_wrong},\"prequential\":{pre:?},\"prior_prequential\":{baseline:?},\"uniform_prequential\":{uniform:?},\"passive_prior_prequential\":{passive_baseline:?},\"passive_prior_exact\":{passive_exact},\"first_sampled_exact_or_budget_sum\":{acquire:?},\"interventions\":{interventions},\"reuses\":{reuses},\"restores\":{restores},\"max_snapshot\":{max_snapshot},\"ms\":{}}}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
}
fn parity16(fresh: bool) {
    use axon_uic::cognitive_parity_growth::{Affine, ParityGrowth};
    let seed = if fresh { 4_079_511_067 } else { 813_679_127 };
    for arity in [6, 12, 16, 0] {
        for noise in [0, 2, 5] {
            let mut exact = 0;
            let mut wrong = 0;
            let mut refused = 0;
            let mut discoveries = 0;
            let mut reused = 0;
            let mut parity = 0;
            let mut max_bytes = 0;
            let mut prequential = [0u64; 3];
            let mut first_correct = [const { Vec::new() }; 3];
            let start = Instant::now();
            for world in 0..32u64 {
                let mut rng = Random(seed + world * 53177 + arity * 331);
                let mut mask = 0u16;
                while u64::from(mask.count_ones()) < arity {
                    mask |= 1 << (rng.next() % 16);
                }
                // Replay the original complement experiment unless the caller
                // requests new worlds with independently sampled middle masks.
                let mut middle = if fresh { 0u16 } else { mask };
                while u64::from(middle.count_ones()) < arity {
                    middle |= 1 << (rng.next() % 16);
                }
                let mut g = ParityGrowth::default();
                let mut restarted = ParityGrowth::default();
                for (phase, acquisition) in first_correct.iter_mut().enumerate() {
                    let law = Affine {
                        mask: if phase == 1 { middle } else { mask },
                        offset: phase == 1,
                    };
                    let truth = |x: u16| {
                        if arity == 0 {
                            ((x & 1 != 0) && (x & 2 != 0)) ^ (x & 4 != 0)
                        } else {
                            law.apply(x)
                        }
                    };
                    let mut first = 1025;
                    for step in 0..1024 {
                        let x = rng.next() as u16;
                        let y = truth(x) ^ (rng.next() % 100 < noise);
                        let prediction = g.predict(x);
                        assert_eq!(prediction, restarted.predict(x));
                        prequential[match prediction {
                            Some(v) if v == truth(x) => 0,
                            Some(_) => 1,
                            None => 2,
                        }] += 1;
                        g.observe(x, y);
                        restarted.observe(x, y);
                        if arity != 0 && g.active() == Some(law) {
                            first = first.min(step + 1);
                        }
                        if step % 127 == 0 {
                            let b = restarted.snapshot();
                            max_bytes = max_bytes.max(b.len());
                            restarted = ParityGrowth::restore(&b).unwrap();
                            assert_eq!(g.snapshot(), restarted.snapshot());
                            parity += 1;
                        }
                    }
                    acquisition.push(first);
                    let mut ok = true;
                    for x in 0..=u16::MAX {
                        match g.predict(x) {
                            Some(y) if y == truth(x) => {}
                            Some(_) => {
                                ok = false;
                                wrong += 1;
                            }
                            None => {
                                ok = false;
                                refused += 1;
                            }
                        }
                    }
                    exact += u64::from(ok);
                }
                discoveries += g.stats().admitted;
                reused += g.stats().reused;
            }
            let median_observations = first_correct.map(|mut times| {
                times.sort_unstable();
                (times[15] + times[16]) as f64 / 2.
            });
            println!(
                "{{\"seed\":{seed},\"arity\":{arity},\"noise\":{noise},\"worlds\":32,\"phases\":96,\"exact\":{exact},\"wrong\":{wrong},\"refused\":{refused},\"discoveries\":{discoveries},\"reused\":{reused},\"restores\":{parity},\"max_snapshot_bytes\":{max_bytes},\"prequential_correct_wrong_unknown\":{prequential:?},\"phase_median_observations\":{median_observations:?},\"ms\":{}}}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
}
fn frontier5() {
    // Frozen fresh worlds, arbitrary essential tables for 4/5 variables;
    // six-variable parity is deliberately outside both model classes.
    for arity in [4u32, 5, 6] {
        for noise in [0, 2, 5] {
            for capacity in [4u8, 5] {
                let (mut exact, mut correct, mut wrong, mut unknown, mut admitted, mut reuse) =
                    (0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
                let (mut pre_correct, mut pre_wrong, mut pre_unknown) = (0u64, 0u64, 0u64);
                let mut bytes = 0;
                let mut elapsed = 0.;
                for seed in 0..64u64 {
                    let mut rng = Random(817_394_213 + seed * 97_331 + u64::from(arity) * 12_113);
                    let mut mask = 0u8;
                    while mask.count_ones() < arity {
                        mask |= 1 << (rng.next() % 8);
                    }
                    let mut table = 0u32;
                    if arity < 6 {
                        let count = 1 << arity;
                        loop {
                            table = rng.next() & ((1u64 << count) - 1) as u32;
                            if (0..arity).all(|j| {
                                (0..count)
                                    .any(|i| ((table >> i) ^ (table >> (i ^ (1 << j)))) & 1 != 0)
                            }) {
                                break;
                            }
                        }
                    }
                    let law = |x: u8, phase: usize| {
                        let mut p = 0;
                        let mut bit = 0;
                        for j in 0..8 {
                            if mask & (1 << j) != 0 {
                                p |= usize::from(x & (1 << j) != 0) << bit;
                                bit += 1;
                            }
                        }
                        (if arity == 6 {
                            !p.count_ones().is_multiple_of(2)
                        } else {
                            (table >> p) & 1 != 0
                        }) ^ (phase == 1)
                    };
                    let mut g = Growth::new(capacity).unwrap();
                    let t = Instant::now();
                    for phase in 0..3 {
                        for _ in 0..2048 {
                            let x = rng.next() as u8;
                            let y = law(x, phase);
                            match g.predict(0, x) {
                                Some(v) if v == y => pre_correct += 1,
                                Some(_) => pre_wrong += 1,
                                None => pre_unknown += 1,
                            };
                            g.observe(0, x, y ^ (rng.next() % 100 < noise)).unwrap();
                        }
                        let mut good = 0;
                        for x in 0..=255 {
                            match g.predict(0, x) {
                                Some(v) if v == law(x, phase) => {
                                    correct += 1;
                                    good += 1
                                }
                                Some(_) => wrong += 1,
                                None => unknown += 1,
                            }
                        }
                        exact += u64::from(good == 256);
                        admitted += u64::from(g.rule(0).is_some());
                        let checkpoint = g.checkpoint();
                        let restored = Growth::restore(&checkpoint).unwrap();
                        for x in 0..=255 {
                            assert_eq!(g.predict(0, x), restored.predict(0, x));
                        }
                    }
                    elapsed += t.elapsed().as_secs_f64() * 1000.;
                    reuse += g.stats().reuses;
                    bytes += g.checkpoint().len();
                }
                println!(
                    "{{\"arity\":{arity},\"noise\":{noise},\"capacity\":{capacity},\"phases\":192,\"exact\":{exact},\"admitted\":{admitted},\"correct\":{correct},\"wrong\":{wrong},\"unknown\":{unknown},\"pre_correct\":{pre_correct},\"pre_wrong\":{pre_wrong},\"pre_unknown\":{pre_unknown},\"reuses\":{reuse},\"mean_bytes\":{},\"ms\":{elapsed}}}",
                    bytes as f64 / 64.
                );
            }
        }
    }
}
fn continuation() {
    // Same experience stream for uninterrupted, compact restart and exact
    // restart; no prospective outcome is used to choose restart times.
    for capacity in [4u8, 5] {
        for interval in [31usize, 127, 511] {
            let (
                mut restores,
                mut max_bytes,
                mut compact_diff,
                mut compact_correct,
                mut full_correct,
                mut full_wrong,
                mut full_unknown,
                mut compact_wrong,
                mut compact_unknown,
            ) = (0usize, 0usize, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64, 0u64);
            let start = Instant::now();
            for seed in 0..32u64 {
                let mut rng = Random(612_837_311 + seed * 13_117 + u64::from(capacity) * 997);
                let mut mask = 0u8;
                while mask.count_ones() < u32::from(capacity) {
                    mask |= 1 << (rng.next() % 8);
                }
                let mut baseline = Growth::new(capacity).unwrap();
                let mut full = Growth::new(capacity).unwrap();
                let mut compact = Growth::new(capacity).unwrap();
                for step in 0..6144 {
                    let x = rng.next() as u8;
                    let y = (!(x & mask).count_ones().is_multiple_of(2)) ^ (step / 2048 == 1);
                    let observed = y ^ (rng.next() % 100 < 2);
                    assert_eq!(baseline.predict(0, x), full.predict(0, x));
                    match full.predict(0, x) {
                        Some(v) if v == y => full_correct += 1,
                        Some(_) => full_wrong += 1,
                        None => full_unknown += 1,
                    };
                    match compact.predict(0, x) {
                        Some(v) if v == y => compact_correct += 1,
                        Some(_) => compact_wrong += 1,
                        None => compact_unknown += 1,
                    };
                    compact_diff += u64::from(compact.predict(0, x) != full.predict(0, x));
                    baseline.observe(0, x, observed).unwrap();
                    full.observe(0, x, observed).unwrap();
                    compact.observe(0, x, observed).unwrap();
                    if (step + 1) % interval == 0 {
                        let b = full.continuation();
                        max_bytes = max_bytes.max(b.len());
                        full = Growth::resume(&b).unwrap();
                        compact = Growth::restore(&compact.checkpoint()).unwrap();
                        assert_eq!(baseline.continuation(), full.continuation());
                        restores += 1;
                    }
                }
                assert_eq!(baseline.continuation(), full.continuation());
            }
            println!(
                "{{\"capacity\":{capacity},\"interval\":{interval},\"worlds\":32,\"observations\":196608,\"restores\":{restores},\"max_bytes\":{max_bytes},\"compact_diff\":{compact_diff},\"full_correct\":{full_correct},\"full_wrong\":{full_wrong},\"full_unknown\":{full_unknown},\"compact_correct\":{compact_correct},\"compact_wrong\":{compact_wrong},\"compact_unknown\":{compact_unknown},\"parity\":true,\"ms\":{}}}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
}
fn active(v2: bool) {
    // Same offered interventions and independent noise in each policy.
    // Every candidate is evaluated exhaustively against the hidden clean law.
    for arity in [2u32, 3, 4, 5] {
        for noise in [0, 2, 5] {
            for use_active in [false, true] {
                let mut exact = 0;
                let mut wrong = 0;
                let mut unknown = 0;
                let mut first = 0u64;
                let mut reused = 0;
                let mut choices = 0;
                let mut elapsed = 0.;
                for seed in 0..64u64 {
                    let mut rng = Random(
                        if v2 { 73_194_321 } else { 49_391_219 }
                            + seed * 71_311
                            + u64::from(arity) * 13_007,
                    );
                    let mut mask = 0u8;
                    while mask.count_ones() < arity {
                        mask |= 1 << (rng.next() % 8);
                    }
                    let law = |x: u8, phase: usize| {
                        (!(x & mask).count_ones().is_multiple_of(2)) ^ (phase == 1)
                    };
                    let mut g = Growth::new(4).unwrap();
                    let start = Instant::now();
                    for phase in 0..3 {
                        let mut admitted = None;
                        for step in 0..512 {
                            let offers: [u8; 16] = std::array::from_fn(|_| rng.next() as u8);
                            let x = if use_active {
                                if let Some(x) = if v2 {
                                    g.suggest_balanced(0, &offers)
                                } else {
                                    g.suggest(0, &offers)
                                }
                                .unwrap()
                                {
                                    choices += 1;
                                    x
                                } else {
                                    offers[0]
                                }
                            } else {
                                offers[0]
                            };
                            g.observe(0, x, law(x, phase) ^ (rng.next() % 100 < noise))
                                .unwrap();
                            if admitted.is_none()
                                && g.rule(0).is_some()
                                && (0..=255).all(|x| g.predict(0, x) == Some(law(x, phase)))
                            {
                                admitted = Some(step + 1);
                            }
                        }
                        first += admitted.unwrap_or(512);
                        let mut good = 0;
                        for x in 0..=255 {
                            match g.predict(0, x) {
                                Some(v) if v == law(x, phase) => good += 1,
                                Some(_) => wrong += 1,
                                None => unknown += 1,
                            }
                        }
                        exact += usize::from(good == 256);
                    }
                    elapsed += start.elapsed().as_secs_f64() * 1000.;
                    reused += g.stats().reuses;
                }
                println!(
                    "{{\"arity\":{arity},\"noise\":{noise},\"active\":{use_active},\"phases\":192,\"exact\":{exact},\"wrong\":{wrong},\"unknown\":{unknown},\"mean_first_exact_or_budget\":{},\"reuses\":{reused},\"choices\":{choices},\"ms\":{elapsed}}}",
                    first as f64 / 192.
                );
            }
        }
    }
}
fn batch() {
    // Independent fresh worlds, including non-representable five-bit parity.
    let mut rng = Random(18_106_723);
    let mut masks = [0u8; 32];
    for (i, m) in masks.iter_mut().enumerate() {
        let arity = 2 + i % 4;
        while m.count_ones() < arity as u32 {
            *m |= 1 << (rng.next() % 8);
        }
    }
    let phases: Vec<_> = (0..3)
        .map(|phase| {
            (0..1024)
                .flat_map(|_| (0..32u16).map(|id| (id, phase)))
                .map(|(id, phase)| {
                    let x = rng.next() as u8;
                    let truth =
                        (!(x & masks[id as usize]).count_ones().is_multiple_of(2)) ^ (phase == 1);
                    (id, x, truth ^ (rng.next() % 100 < 2))
                })
                .collect::<Vec<_>>()
        })
        .collect();
    let mut reference = None;
    for workers in [1, 2, 4, 8] {
        let mut samples = Vec::new();
        for _ in 0..5 {
            let mut g = Growth::new(4).unwrap();
            let start = Instant::now();
            for rows in &phases {
                g.observe_batch(rows, workers).unwrap();
            }
            samples.push(start.elapsed().as_secs_f64() * 1000.);
            let result = (g.checkpoint(), g.stats());
            if let Some(ref old) = reference {
                assert_eq!(old, &result);
            } else {
                reference = Some(result);
            }
        }
        samples.sort_unstable_by(f64::total_cmp);
        println!(
            "{{\"workers\":{workers},\"contexts\":32,\"observations\":98304,\"trials\":5,\"median_ms\":{},\"min_ms\":{},\"max_ms\":{},\"parity\":true}}",
            samples[2], samples[0], samples[4]
        );
    }
}
