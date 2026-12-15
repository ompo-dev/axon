use axon_uic::cognitive_rule_metabolism::{Experiment, Metabolism, Policy};
use std::{num::NonZeroU32, time::Instant};

// Independent environment: choose essential binary functions and vary their
// supports. The learner sees only context, input and noisy outcome.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn below(&mut self, n: u64) -> u64 {
        self.next() % n
    }
}
#[derive(Clone, Copy)]
struct WorldLaw(u8, u8, u8);
impl WorldLaw {
    fn draw(r: &mut Rng) -> Self {
        let a = r.below(8) as u8;
        let mut b = r.below(7) as u8;
        if b >= a {
            b += 1;
        }
        let table = [1, 2, 4, 6, 7, 8, 9, 11, 13, 14][r.below(10) as usize];
        Self(a, b, table)
    }
    fn value(self, x: u8) -> bool {
        let Self(a, b, t) = self;
        ((t >> ((u8::from(x & (1 << a) != 0) * 2) + u8::from(x & (1 << b) != 0))) & 1) != 0
    }
    fn differs(self, b: Self) -> bool {
        (0..=255).any(|x| self.value(x) != b.value(x))
    }
}
#[derive(Default)]
struct ResultRow {
    n: u64,
    correct: u64,
    wrong: u64,
    unknown: u64,
    reserve: u64,
    reserve_correct: u64,
    stable_reserve: u64,
    stable_correct: u64,
    checks: u64,
    word_updates: u64,
    drift: u64,
    discoveries: u64,
    reuses: u64,
    bytes: u64,
    ms: f64,
}
fn run(seed: u64, noise: u64, policy: Policy) -> ResultRow {
    let mut rng = Rng(seed);
    let mut old = Vec::new();
    let mut new = Vec::new();
    for _ in 0..16 {
        let a = WorldLaw::draw(&mut rng);
        let mut b = WorldLaw::draw(&mut rng);
        while !a.differs(b) {
            b = WorldLaw::draw(&mut rng);
        }
        old.push(a);
        new.push(b);
    }
    let mut m = Metabolism::new(policy);
    let mut out = ResultRow::default();
    let start = Instant::now();
    for phase in 0..4 {
        let mut schedule = Vec::new();
        for c in 0..16 {
            let n = if phase == 0 {
                256
            } else if c < 12 {
                192
            } else {
                8
            };
            schedule.extend(std::iter::repeat_n(c, n));
        }
        for i in (1..schedule.len()).rev() {
            let j = rng.below((i + 1) as u64) as usize;
            schedule.swap(i, j);
        }
        for c in schedule {
            let law = if c < 6 && phase % 2 == 1 {
                new[c]
            } else {
                old[c]
            };
            let x = rng.next() as u8;
            let clean = law.value(x);
            let y = clean ^ (rng.below(100) < noise);
            out.n += 1;
            match m.predict(c as u16, x) {
                Some(v) if v == clean => out.correct += 1,
                Some(_) => out.wrong += 1,
                None => out.unknown += 1,
            }
            m.observe(c as u16, x, y).unwrap();
        }
        // The oracle labels are never given to the learner.
        for c in 0..16 {
            let law = if c < 6 && phase % 2 == 1 {
                new[c]
            } else {
                old[c]
            };
            for x in 0..=255 {
                let ok = m.predict(c as u16, x) == Some(law.value(x));
                out.reserve += 1;
                out.reserve_correct += u64::from(ok);
                if c >= 12 {
                    out.stable_reserve += 1;
                    out.stable_correct += u64::from(ok);
                }
            }
        }
    }
    out.ms = start.elapsed().as_secs_f64() * 1000.;
    let s = m.stats();
    out.checks = s.candidate_checks;
    out.word_updates = s.word_updates;
    out.drift = s.drift;
    out.discoveries = s.discoveries;
    out.reuses = s.reuses;
    if matches!(
        policy,
        Policy::Local | Policy::Recall | Policy::Frontier | Policy::Guarded
    ) {
        let b = m.checkpoint();
        out.bytes = b.len() as u64;
        let restored = Metabolism::restore(&b, policy).unwrap();
        for c in 0..16 {
            for x in 0..=255 {
                if m.consolidated(c) {
                    assert_eq!(restored.predict(c, x), m.predict(c, x));
                }
            }
        }
    }
    out
}
fn main() {
    if std::env::args().any(|a| a == "--multi-context") {
        multi_context();
        return;
    }

    let fresh = std::env::args().any(|a| a == "--fresh");
    for noise in [0, 2, 5] {
        for policy in [
            Policy::Cumulative,
            Policy::Window,
            Policy::Local,
            Policy::Recall,
            Policy::Frontier,
            Policy::Guarded,
        ] {
            let mut total = ResultRow::default();
            for seed in 0..32 {
                let r = run(
                    if fresh {
                        991_747 + seed * 12_317
                    } else {
                        812_387 + seed * 9_973
                    },
                    noise,
                    policy,
                );
                total.n += r.n;
                total.correct += r.correct;
                total.wrong += r.wrong;
                total.unknown += r.unknown;
                total.reserve += r.reserve;
                total.reserve_correct += r.reserve_correct;
                total.stable_reserve += r.stable_reserve;
                total.stable_correct += r.stable_correct;
                total.checks += r.checks;
                total.word_updates += r.word_updates;
                total.drift += r.drift;
                total.discoveries += r.discoveries;
                total.reuses += r.reuses;
                total.bytes += r.bytes;
                total.ms += r.ms;
            }
            println!(
                "{{\"fresh\":{fresh},\"noise\":{noise},\"policy\":\"{policy:?}\",\"worlds\":32,\"observations\":{},\"correct\":{},\"wrong\":{},\"unknown\":{},\"reserve\":{},\"reserve_correct\":{},\"rare_reserve\":{},\"rare_correct\":{},\"checks\":{},\"word_updates\":{},\"drift\":{},\"discoveries\":{},\"reuses\":{},\"mean_checkpoint_bytes\":{},\"ms\":{}}}",
                total.n,
                total.correct,
                total.wrong,
                total.unknown,
                total.reserve,
                total.reserve_correct,
                total.stable_reserve,
                total.stable_correct,
                total.checks,
                total.word_updates,
                total.drift,
                total.discoveries,
                total.reuses,
                total.bytes as f64 / 32.,
                total.ms
            );
        }
    }
    active_test();
    unsupported_test();
}
fn multi_context() {
    const COSTS: [u32; 6] = [1, 1, 2, 3, 4, 6];
    const BUDGET: u32 = 192;
    for noise in [0, 2, 5] {
        for policy in ["round-robin", "cheapest", "information-per-cost"] {
            let mut exact = [0; 6];
            let mut coverage = 0usize;
            let mut correct = 0usize;
            let mut spent = 0u32;
            let mut observations = 0u32;
            let mut checks = 0u64;
            let start = Instant::now();
            for world in 0..128 {
                let mut rng = Rng(784_272_919 + world * 147_047);
                let laws = std::array::from_fn::<_, 6, _>(|_| WorldLaw::draw(&mut rng));
                let mut m = Metabolism::new(Policy::Frontier);
                let mut budget = BUDGET;
                for step in 0..BUDGET as usize {
                    let pool = std::array::from_fn::<_, 6, _>(|context| {
                        std::array::from_fn::<_, 12, _>(|_| Experiment {
                            context: context as u16,
                            input: rng.next() as u8,
                            cost: NonZeroU32::new(COSTS[context]).unwrap(),
                        })
                    });
                    let flipped = rng.below(100) < noise;
                    let offer = match policy {
                        "information-per-cost" => {
                            let offers: Vec<_> = pool
                                .into_iter()
                                .flatten()
                                .filter(|o| o.cost.get() <= budget)
                                .collect();
                            m.choose_experiment(&offers).unwrap()
                        }
                        "cheapest" => pool
                            .iter()
                            .map(|p| p[0])
                            .filter(|o| o.cost.get() <= budget && !m.consolidated(o.context))
                            .min_by_key(|o| {
                                (o.cost.get(), (o.context as usize + 6 - step % 6) % 6)
                            }),
                        _ => (0..6)
                            .map(|i| pool[(i + step) % 6][0])
                            .find(|o| o.cost.get() <= budget && !m.consolidated(o.context)),
                    };
                    if let Some(o) = offer {
                        budget -= o.cost.get();
                        m.observe(
                            o.context,
                            o.input,
                            laws[o.context as usize].value(o.input) ^ flipped,
                        )
                        .unwrap();
                        observations += 1;
                    }
                    // Every arm receives the same passive stream. This also
                    // gives a pending trial independent validation observations.
                    if step % 12 == 11 {
                        for (context, law) in laws.iter().enumerate() {
                            let x = rng.next() as u8;
                            m.observe(context as u16, x, law.value(x) ^ (rng.below(100) < noise))
                                .unwrap();
                        }
                    }
                }
                spent += BUDGET - budget;
                checks += m.stats().probe_word_checks;
                for (context, law) in laws.iter().enumerate() {
                    let mut n = 0;
                    for x in 0..=255 {
                        let prediction = m.predict(context as u16, x);
                        coverage += usize::from(prediction.is_some());
                        n += usize::from(prediction == Some(law.value(x)));
                    }
                    correct += n;
                    exact[context] += usize::from(n == 256);
                }
            }
            println!(
                "{{\"noise\":{noise},\"policy\":\"{policy}\",\"worlds\":128,\"budget_per_world\":{BUDGET},\"spent\":{spent},\"active_observations\":{observations},\"passive_observations\":12288,\"exact_by_context\":{exact:?},\"covered\":{coverage},\"correct\":{correct},\"probe_word_checks\":{checks},\"ms\":{}}}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
}

fn active_test() {
    // A separate pool of laws; active and random receive the same offers
    // and independent-of-choice noise draws. No hidden labels in selection.
    for noise in [0, 2, 5] {
        for active in [false, true] {
            let mut exact = [0usize; 4];
            let mut correct = [0usize; 4];
            let mut emitted = [0usize; 4];
            let mut words = 0u64;
            let start = Instant::now();
            for trial in 0..512 {
                let mut rng = Rng(6_827_971 + trial * 19_777);
                let law = WorldLaw::draw(&mut rng);
                let mut m = Metabolism::new(Policy::Frontier);
                for step in 1..=64 {
                    let offers: [u8; 16] = std::array::from_fn(|_| rng.next() as u8);
                    let x = if active {
                        m.suggest(0, &offers).unwrap_or(offers[0])
                    } else {
                        offers[0]
                    };
                    let y = law.value(x) ^ (rng.below(100) < noise);
                    m.observe(0, x, y).unwrap();
                    if let Some(i) = [8, 16, 32, 64].iter().position(|&n| n == step) {
                        let n = (0..=255)
                            .filter(|&z| m.predict(0, z) == Some(law.value(z)))
                            .count();
                        correct[i] += n;
                        exact[i] += usize::from(n == 256);
                        emitted[i] += (0..=255).filter(|&z| m.predict(0, z).is_some()).count();
                    }
                }
                words += m.stats().probe_word_checks;
            }
            println!(
                "{{\"event\":\"active\",\"noise\":{noise},\"active\":{active},\"trials\":512,\"budgets\":[8,16,32,64],\"exact_laws\":{exact:?},\"correct\":{correct:?},\"emitted\":{emitted:?},\"probe_word_checks\":{words},\"ms\":{}}}",
                start.elapsed().as_secs_f64() * 1000.
            );
        }
    }
}
fn unsupported_test() {
    // Three-input parity cannot be represented by any of the 298 laws.
    // Measure provisional emissions and incorrect confident consolidation.
    for (family, mask) in [(3, 7u8), (4, 15u8)] {
        for policy in [Policy::Frontier, Policy::Guarded] {
            let mut admitted = 0usize;
            let mut ever = 0usize;
            let mut emitted = 0usize;
            let mut correct = 0usize;
            for trial in 0..256 {
                let mut rng = Rng(8_135_471 + trial * 7_319 + family * 92_719);
                let mut m = Metabolism::new(policy);
                let law = |x: u8| !(x & mask).count_ones().is_multiple_of(2);
                let mut seen = false;
                for _ in 0..128 {
                    let x = rng.next() as u8;
                    m.observe(0, x, law(x)).unwrap();
                    seen |= m.consolidated(0);
                }
                ever += usize::from(seen);
                admitted += usize::from(m.consolidated(0));
                for x in 0..=255 {
                    if let Some(y) = m.predict(0, x) {
                        emitted += 1;
                        correct += usize::from(y == law(x));
                    }
                }
            }
            println!(
                "{{\"event\":\"unsupported\",\"family\":{family},\"policy\":\"{policy:?}\",\"trials\":256,\"ever_consolidated\":{ever},\"consolidated\":{admitted},\"emitted\":{emitted},\"correct\":{correct},\"total\":65536}}"
            );
        }
    }
}
