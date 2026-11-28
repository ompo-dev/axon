//! Fixed, reproducible stress protocol; never an M1 certification.
use super::*;
use std::time::Instant;

const FAMILIES: [&str; 8] = [
    "linear",
    "quadratic",
    "cubic",
    "quartic",
    "periodic",
    "rational",
    "piecewise",
    "composition",
];
const PHASES: usize = 4;
const TRAIN: usize = 96;
const VALID: usize = 24;
const TEST: usize = 32;
const WRITES: usize = 384;
const BUFFER: usize = 24;
type Pair = ([f32; 4], [f32; 4]);

fn draw(rng: &mut u64) -> f32 {
    ((random(rng) >> 40) as f32 / 8_388_608.0) - 1.0
}

fn target(family: usize, x: [f32; 4], coeff: &[[f32; 6]; 4]) -> [f32; 4] {
    let [a, b, c, t] = x;
    coeff.map(|p| {
        let base = p[0] * a + p[1] * b + p[2] * c + p[3] * t + p[4] * 0.2;
        let y = match family {
            0 => base,
            1 => base + p[4] * a * b + p[5] * c * t + 0.4 * b * b,
            2 => base + p[4] * a * b * c + p[5] * a * a * t - 0.3 * c * c * c,
            3 => base + p[4] * a * a * b * b + p[5] * a * b * c * t + 0.3 * c.powi(4),
            4 => p[0] * (3.0 * a + p[1] * b + t).sin() + p[2] * (4.0 * c - b).cos() + 0.3 * base,
            5 => base / (1.0 + a * a + b * b) + p[5] * c / (1.0 + t * t),
            6 => {
                if a + b + t > 0.0 {
                    base + p[5] * 0.7
                } else {
                    -base - p[5] * 0.4
                }
            }
            _ => {
                ((p[0] * a + p[1] * b) * c + p[2] * t).tanh()
                    + 0.5 * (p[3] * b * c + p[4] * a).sin()
                    + 0.2 * p[5] * t
            }
        };
        0.5 * y
    })
}

fn samples(
    family: usize,
    world: usize,
    phase: usize,
    split: usize,
    n: usize,
    coeff: &[[f32; 6]; 4],
) -> Vec<Pair> {
    let mut rng = 0x6d38_a4c3_1f29_713b_u64
        ^ ((family as u64 + 1) << 48)
        ^ ((world as u64 + 1) << 32)
        ^ ((phase as u64 + 1) << 16)
        ^ (split as u64 + 1);
    (0..n)
        .map(|i| {
            let mut x = [
                draw(&mut rng),
                draw(&mut rng),
                draw(&mut rng),
                [-1.0, -0.33333334, 0.33333334, 1.0][phase],
            ];
            if split == 3 {
                // Extrapolate all numeric axes beyond the training interval.
                for z in &mut x[..3] {
                    *z = z.signum() * (1.05 + 0.75 * z.abs());
                }
            }
            let mut y = target(family, x, coeff);
            if split == 0 {
                // Two clean pilot worlds, one clean evaluation world, plus
                // label-noise and outlier worlds. Evaluation targets stay clean.
                for v in &mut y {
                    if world == 3 || world == 6 {
                        *v += 0.03 * draw(&mut rng);
                    }
                    if (world == 4 || world == 7) && i % 11 == 0 {
                        *v += 0.5 * draw(&mut rng);
                    }
                }
            }
            (x, y)
        })
        .collect()
}

fn score(model: &Model, state: &State, data: &[Pair]) -> serde_json::Value {
    let mut mse = 0.0;
    let mut max = 0.0_f64;
    let mut exact = 0;
    let mut practical = 0;
    for (x, y) in data {
        let r = model.query(state, x, 200_000, 262_144).unwrap();
        let e = r
            .output
            .iter()
            .zip(y)
            .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
            .sum::<f64>()
            / 4.0;
        assert!(e.is_finite());
        mse += e;
        max = max.max(e);
        exact += usize::from(e <= 1e-4);
        practical += usize::from(e <= 1e-2);
    }
    serde_json::json!({"mse":mse/data.len() as f64,"max_mse":max,"exact":exact,"practical":practical,"cases":data.len()})
}

fn genes(rule: Rule, seed: u64) -> Genes {
    Genes {
        seed,
        dimensions: 4,
        neurons: 96,
        layers: 1,
        position: Position::None,
        rule,
        decay: 1.0,
        learning_rate: 0.5,
    }
}

#[test]
fn quartic_and_fourier_contracts() {
    for rule in [
        Rule::QuarticDelta,
        Rule::FourierDelta,
        Rule::BoundedQuarticDelta,
    ] {
        let mut g = genes(rule, 907);
        g.neurons = 32;
        assert!(Model::new(g).is_err());
        let model = Model::new(genes(rule, 907)).unwrap();
        let x = [0.25, -0.5, 0.75, 1.0];
        let key = model.key(&x, &mut 0).unwrap();
        let clone = Model::from_bytes(&model.to_bytes().unwrap()).unwrap();
        assert_eq!(key, clone.key(&x, &mut 0).unwrap());
        let other = Model::new(genes(rule, 908)).unwrap();
        if rule == Rule::FourierDelta {
            assert_ne!(key, other.key(&x, &mut 0).unwrap());
        } else {
            let p4 = (35.0_f32 * x[0].powi(4) - 30.0 * x[0] * x[0] + 3.0) / 8.0;
            assert!((key[35] - p4).abs() < 1e-6);
            assert!(key[70..].iter().all(|v| *v == 0.0));
        }
        let mut state = model.begin("stress", Mode::Association).unwrap();
        let before = model.snapshot(&state).unwrap();
        assert!(
            model
                .associate(&mut state, &x, &[1.0; 4], 1, 262_144)
                .is_err()
        );
        assert_eq!(before, model.snapshot(&state).unwrap());
        // Large cubic/quartic features must not silently commit a zero-rate
        // update after norm overflow; ordinary finite Fourier/Legendre
        // vectors remain covered by the normal query contract.
        if rule == Rule::QuarticDelta {
            assert!(
                model
                    .associate(&mut state, &[1e6; 4], &[1.0; 4], 200_000, 262_144)
                    .is_err()
            );
            assert_eq!(before, model.snapshot(&state).unwrap());
        }
    }
    let bounded = Model::new(genes(Rule::BoundedQuarticDelta, 907)).unwrap();
    let raw = Model::new(genes(Rule::QuarticDelta, 907)).unwrap();
    let x = [0.25, -0.5, 0.75, 1.0];
    assert_eq!(
        bounded.key(&x, &mut 0).unwrap(),
        raw.key(&x, &mut 0).unwrap()
    );
    let x = [1.5, -2.0, 0.25, 1.0];
    let clipped = [1.0, -1.0, 0.25, 1.0];
    let key = bounded.key(&x, &mut 0).unwrap();
    assert_eq!(&key[1..5], &x);
    assert_eq!(&key[5..], &raw.key(&clipped, &mut 0).unwrap()[5..]);
}

#[test]
#[ignore = "heavy reproducible research campaign; run explicitly with --ignored --nocapture"]
fn diverse_continual_stress() {
    stress_campaign(
        0..5,
        &[
            Rule::AffineDelta,
            Rule::QuadraticDelta,
            Rule::CubicDelta,
            Rule::LegendreDelta,
            Rule::QuarticDelta,
            Rule::FourierDelta,
        ],
        &["none", "cyclic", "priority4"],
    );
}

#[test]
#[ignore = "prospective extrapolation diagnostic; run explicitly"]
fn bounded_extrapolation_prospective() {
    stress_campaign(
        5..8,
        &[
            Rule::LegendreDelta,
            Rule::QuarticDelta,
            Rule::FourierDelta,
            Rule::BoundedQuarticDelta,
        ],
        &["cyclic"],
    );
}

fn stress_campaign(worlds: std::ops::Range<usize>, rules: &[Rule], policies: &[&str]) {
    let mut rows = Vec::new();
    for (family, name) in FAMILIES.iter().enumerate() {
        for world in worlds.clone() {
            let mut rng = 0xa3b7_48e1_019d_9031 ^ ((family as u64 + 1) << 32) ^ (world as u64 + 1);
            let coeff: [[f32; 6]; 4] =
                std::array::from_fn(|_| std::array::from_fn(|_| draw(&mut rng)));
            let training: Vec<_> = (0..PHASES)
                .map(|p| samples(family, world, p, 0, TRAIN, &coeff))
                .collect();
            let validation: Vec<_> = (0..PHASES)
                .map(|p| samples(family, world, p, 1, VALID, &coeff))
                .collect();
            let iid: Vec<_> = (0..PHASES)
                .map(|p| samples(family, world, p, 2, TEST, &coeff))
                .collect();
            let ood: Vec<_> = (0..PHASES)
                .map(|p| samples(family, world, p, 3, TEST, &coeff))
                .collect();
            // Exact bit-pattern disjointness across splits, not merely IDs.
            let mut keys = std::collections::BTreeSet::new();
            for split in [&training, &validation, &iid, &ood] {
                for pair in split.iter().flatten() {
                    assert!(keys.insert(pair.0.map(f32::to_bits)));
                }
            }
            println!(
                "AXON_STRESS_DATA {}",
                serde_json::json!({"family":name,"world":world,"train":training,"validation":validation,"iid":iid,"ood":ood})
            );
            for &rule in rules {
                for &policy in policies {
                    let model = Model::new(genes(rule, 907 + world as u64)).unwrap();
                    let mut state = model.begin("stress-v1", Mode::Association).unwrap();
                    let mut memory: Vec<Pair> = Vec::with_capacity(if policy == "none" {
                        0
                    } else {
                        (PHASES - 1) * BUFFER
                    });
                    let mut update_work = 0;
                    let mut selection_work = 0;
                    let mut peak_live = 0;
                    let mut replay_count = 0;
                    let mut phase_scores = Vec::new();
                    let mut training_ns = 0_u128;
                    let original = model.to_bytes().unwrap();
                    for (phase, phase_training) in training.iter().enumerate() {
                        let start = Instant::now();
                        for step in 0..WRITES {
                            let replay = phase > 0 && policy != "none" && step % 2 == 1;
                            let (x, y) = if replay {
                                let index = if policy == "priority4" {
                                    let indices = std::array::from_fn::<_, 4, _>(|i| {
                                        (4 * replay_count + i) % memory.len()
                                    });
                                    let candidates = indices
                                        .map(|i| (memory[i].0.as_slice(), memory[i].1.as_slice()));
                                    let choice = model
                                        .select_replay(&state, &candidates, 200_000, 262_144)
                                        .unwrap();
                                    selection_work += choice.work;
                                    indices[choice.index]
                                } else {
                                    replay_count % memory.len()
                                };
                                replay_count += 1;
                                memory[index]
                            } else {
                                let i = if phase == 0 || policy == "none" {
                                    step
                                } else {
                                    step / 2
                                };
                                phase_training[i % TRAIN]
                            };
                            let r = model
                                .associate(&mut state, &x, &y, 200_000, 262_144)
                                .unwrap();
                            update_work += r.work;
                            peak_live = peak_live.max(r.live_bytes);
                        }
                        training_ns += start.elapsed().as_nanos();
                        if phase + 1 < PHASES && policy != "none" {
                            memory.extend(phase_training.iter().step_by(TRAIN / BUFFER).copied());
                        }
                        // Only read validation for intermediate retention; no
                        // validation score branches on training or replay.
                        phase_scores.push(
                            (0..=phase)
                                .map(|p| score(&model, &state, &validation[p]))
                                .collect::<Vec<_>>(),
                        );
                        let snap = model.snapshot(&state).unwrap();
                        state = model
                            .restore("stress-v1", Mode::Association, &snap)
                            .unwrap();
                        assert_eq!(snap, model.snapshot(&state).unwrap());
                    }
                    assert_eq!(state.position(), PHASES * WRITES);
                    assert_eq!(original, model.to_bytes().unwrap());
                    let snapshot = model.snapshot(&state).unwrap();
                    let final_validation = phase_scores.last().unwrap().clone();
                    // Final tests never control architecture/training decisions.
                    let final_iid = iid
                        .iter()
                        .map(|d| score(&model, &state, d))
                        .collect::<Vec<_>>();
                    let final_ood = ood
                        .iter()
                        .map(|d| score(&model, &state, d))
                        .collect::<Vec<_>>();
                    rows.push(serde_json::json!({"family":name,"world":world,"rule":rule,"policy":policy,"updates":PHASES*WRITES,"replays":replay_count,"update_work":update_work,"selection_work":selection_work,"peak_live":peak_live,"memory_payload":memory.len()*std::mem::size_of::<Pair>(),"memory_capacity_payload":memory.capacity()*std::mem::size_of::<Pair>(),"model_bytes":original.len(),"checkpoint_bytes":snapshot.len(),"training_ns":training_ns,"validation":final_validation,"phase_scores":phase_scores,"iid":final_iid,"ood":final_ood}));
                }
            }
        }
    }
    assert_eq!(
        rows.len(),
        FAMILIES.len() * worlds.len() * rules.len() * policies.len()
    );
    println!(
        "AXON_STRESS_AUDIT {}",
        serde_json::to_string(&rows).unwrap()
    );
}
