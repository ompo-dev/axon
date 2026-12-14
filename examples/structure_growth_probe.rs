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
