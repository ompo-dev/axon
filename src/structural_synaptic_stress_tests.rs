//! Fixed, reproducible stress protocol; never an M1 certification.
use super::*;
use std::time::Instant;

#[path = "structural_synaptic_interaction_tests.rs"]
mod interaction;

#[path = "structural_synaptic_sensor_tests.rs"]
mod sensors;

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
                    if matches!(world, 3 | 6 | 9 | 13 | 17 | 21 | 25) {
                        *v += 0.03 * draw(&mut rng);
                    }
                    if matches!(world, 4 | 7 | 10 | 14 | 18 | 22 | 26) && i % 11 == 0 {
                        *v += 0.5 * draw(&mut rng);
                    }
                    if matches!(world, 11 | 15 | 19 | 23 | 27) && i % 5 == 0 {
                        *v += 1.5 * draw(&mut rng);
                    }
                }
            }
            // Same input support but a changed target function: the range
            // guard cannot detect this form of concept drift.
            if split == 5 {
                for v in &mut y {
                    *v += 0.35;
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

#[test]
#[ignore = "prospective robust learning and calibrated prediction"]
fn confidence_robustness_prospective() {
    stress_campaign(
        8..12,
        &[
            Rule::AffineDelta,
            Rule::QuadraticDelta,
            Rule::LegendreDelta,
            Rule::BoundedQuarticDelta,
            Rule::RobustQuarticDelta,
        ],
        &["cyclic"],
    );
}

#[test]
#[ignore = "prospective development of new structural channels"]
fn structural_growth_prospective() {
    growth_campaign(20..24);
}

#[test]
#[ignore = "prospective learned activation-range regulation"]
fn regulated_growth_prospective() {
    growth_campaign(24..28);
}

fn growth_campaign(worlds: std::ops::Range<usize>) {
    use growth::{Graph, GrowthGenes, GrowthPolicy};
    let mut rows = Vec::new();
    for (family, name) in FAMILIES.iter().enumerate() {
        for world in worlds.clone() {
            let mut rng = 0xa3b7_48e1_019d_9031 ^ ((family as u64 + 1) << 32) ^ (world as u64 + 1);
            let coeff: [[f32; 6]; 4] =
                std::array::from_fn(|_| std::array::from_fn(|_| draw(&mut rng)));
            let collect = |split, n| {
                (0..PHASES)
                    .map(|p| samples(family, world, p, split, n, &coeff))
                    .collect::<Vec<_>>()
            };
            let train = collect(0, TRAIN);
            let iid = collect(2, TEST);
            let ood = collect(3, TEST);
            let mut keys = std::collections::BTreeSet::new();
            for set in [&train, &iid, &ood] {
                for (x, _) in set.iter().flatten() {
                    assert!(keys.insert(x.map(f32::to_bits)));
                }
            }
            // Same genotype for every family in a world, no task name is
            // passed to birth, development or prediction.
            let dna = GrowthGenes {
                seed: 907 + world as u64,
                dimensions: 4,
                max_links: 20,
                proposals: 48,
            };
            for (label, policy) in [
                ("affine-refit", GrowthPolicy::Frozen),
                ("random-growth", GrowthPolicy::Random),
                ("experience-growth", GrowthPolicy::Experience),
            ] {
                let mut graph = Graph::birth(dna).unwrap();
                let score = |g: &Graph, data: &[Pair], regulated: bool| {
                    let mut errors = Vec::new();
                    for (x, y) in data {
                        let out = if regulated {
                            g.predict_regulated(x)
                        } else {
                            g.predict(x)
                        }
                        .unwrap();
                        errors.push(
                            out.iter()
                                .zip(y)
                                .map(|(a, b)| (a - f64::from(*b)).powi(2))
                                .sum::<f64>()
                                / 4.0,
                        );
                    }
                    serde_json::json!({"mse":errors.iter().sum::<f64>()/errors.len() as f64,
                        "strict":errors.iter().filter(|&&e|e<=1e-4).count(),"practical":errors.iter().filter(|&&e|e<=1e-2).count(),
                        "worst":errors.iter().copied().fold(0.0_f64,f64::max),"cases":errors.len()})
                };
                let mut receipts = Vec::new();
                let mut phase_scores = Vec::new();
                let start = Instant::now();
                let mut train_ns = 0;
                let born = score(&graph, &iid[0], false);
                let mut previous = 0;
                for phase in 0..PHASES {
                    let observations = train[..=phase]
                        .iter()
                        .flatten()
                        .map(|(x, y)| (x.as_slice(), y.as_slice()))
                        .collect::<Vec<_>>();
                    let step = Instant::now();
                    let r = graph
                        .develop(&observations, 5, policy, 150_000_000, 4_000_000)
                        .unwrap();
                    train_ns += step.elapsed().as_nanos();
                    assert_eq!(r.links_before, previous);
                    previous = r.links_after;
                    receipts.push(r);
                    phase_scores.push(
                        (0..=phase)
                            .map(|p| score(&graph, &iid[p], false))
                            .collect::<Vec<_>>(),
                    );
                }
                assert_eq!(graph.genes(), dna);
                assert!(graph.links().len() <= 20);
                let iid_scores = iid
                    .iter()
                    .map(|d| score(&graph, d, false))
                    .collect::<Vec<_>>();
                let ood_scores = ood
                    .iter()
                    .map(|d| score(&graph, d, false))
                    .collect::<Vec<_>>();
                let iid_regulated = iid
                    .iter()
                    .map(|d| score(&graph, d, true))
                    .collect::<Vec<_>>();
                let ood_regulated = ood
                    .iter()
                    .map(|d| score(&graph, d, true))
                    .collect::<Vec<_>>();
                rows.push(serde_json::json!({"family":name,"world":world,"policy":label,
                    "dna":dna,"links":graph.links(),"serialized_state_bytes":serde_json::to_vec(&graph).unwrap().len(),
                    "born":born,"receipts":receipts,"phase_scores":phase_scores,"iid":iid_scores,"ood":ood_scores,
                    "iid_regulated":iid_regulated,"ood_regulated":ood_regulated,
                    "train_ns":train_ns,"elapsed_ns":start.elapsed().as_nanos()}));
            }
        }
    }
    assert_eq!(rows.len(), 96);
    println!(
        "AXON_STRUCTURAL_GROWTH {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective work-matched selection campaign"]
fn budgeted_representation_prospective() {
    const PHASE_WORK: usize = 1_100_000;
    const RULES: [Rule; 5] = [
        Rule::AffineDelta,
        Rule::QuadraticDelta,
        Rule::LegendreDelta,
        Rule::BoundedQuarticDelta,
        Rule::RobustQuarticDelta,
    ];
    let mut rows = Vec::new();
    for (family, name) in FAMILIES.iter().enumerate() {
        for world in 16..20 {
            let mut rng = 0xa3b7_48e1_019d_9031 ^ ((family as u64 + 1) << 32) ^ (world as u64 + 1);
            let coeff: [[f32; 6]; 4] =
                std::array::from_fn(|_| std::array::from_fn(|_| draw(&mut rng)));
            let collect = |split, n| {
                (0..PHASES)
                    .map(|p| samples(family, world, p, split, n, &coeff))
                    .collect::<Vec<_>>()
            };
            let training = collect(0, TRAIN);
            let validation = collect(1, VALID);
            let iid = collect(2, TEST);
            let ood = collect(3, TEST);
            let mut keys = std::collections::BTreeSet::new();
            for set in [&training, &validation, &iid, &ood] {
                for (x, _) in set.iter().flatten() {
                    assert!(keys.insert(x.map(f32::to_bits)));
                }
            }
            let candidates = RULES.map(|r| genes(r, 907 + world as u64));
            let train = training[0]
                .iter()
                .map(|(x, y)| (x.as_slice(), y.as_slice()))
                .collect::<Vec<_>>();
            let valid = validation[0]
                .iter()
                .map(|(x, y)| (x.as_slice(), y.as_slice()))
                .collect::<Vec<_>>();
            for fixed in [
                Some(Rule::AffineDelta),
                Some(Rule::QuadraticDelta),
                Some(Rule::LegendreDelta),
                Some(Rule::BoundedQuarticDelta),
                Some(Rule::RobustQuarticDelta),
                None,
            ] {
                let start = Instant::now();
                let (model, mut state, pilot_work, pilot_live, pilot_receipts) =
                    if let Some(rule) = fixed {
                        let m = Model::new(genes(rule, 907 + world as u64)).unwrap();
                        let s = m.begin("budgeted-selection", Mode::Association).unwrap();
                        (m, s, 0, 0, vec![])
                    } else {
                        let result = select_representation(
                            &candidates,
                            "budgeted-selection",
                            &train,
                            &valid,
                            PilotBudget {
                                writes_per_candidate: 48,
                                max_work: PHASE_WORK,
                                max_live: 262_144,
                            },
                        )
                        .unwrap();
                        (
                            result.model,
                            result.state,
                            result.work,
                            result.local_live,
                            result.candidates,
                        )
                    };
                let mut spent = pilot_work;
                let mut phase_work = Vec::new();
                let mut memory: Vec<Pair> = Vec::with_capacity((PHASES - 1) * BUFFER);
                let mut writes = state.position();
                let mut live = pilot_live;
                for (phase, examples) in training.iter().enumerate() {
                    let pilot_offset = if phase == 0 { state.position() } else { 0 };
                    let mut used = if phase == 0 { pilot_work } else { 0 };
                    for step in 0..4096 {
                        let (x, y) = if phase > 0 && step % 2 == 1 {
                            memory[(step / 2) % memory.len()]
                        } else {
                            examples[(if phase == 0 {
                                step + pilot_offset
                            } else {
                                step / 2
                            }) % TRAIN]
                        };
                        // All successful writes are charged; failed budget
                        // preflight/attempt overhead is not in the counter.
                        let remaining = PHASE_WORK - used;
                        match model.associate(&mut state, &x, &y, remaining.min(200_000), 262_144) {
                            Ok(r) => {
                                used += r.work;
                                spent += r.work;
                                writes += 1;
                                live = live.max(model.retained_bytes() + r.live_bytes);
                            }
                            Err(Error::Budget) => break,
                            Err(e) => panic!("unexpected selection error: {e:?}"),
                        }
                    }
                    phase_work.push(used);
                    assert!(used <= PHASE_WORK);
                    if phase + 1 < PHASES {
                        memory.extend(examples.iter().step_by(TRAIN / BUFFER).copied());
                    }
                }
                assert_eq!(writes, state.position());
                assert_eq!(spent, phase_work.iter().sum::<usize>());
                let train_ns = start.elapsed().as_nanos();
                let snap = model.snapshot(&state).unwrap();
                let restored = model
                    .restore("budgeted-selection", Mode::Association, &snap)
                    .unwrap();
                assert_eq!(snap, model.snapshot(&restored).unwrap());
                rows.push(serde_json::json!({"family":name,"world":world,"policy":if fixed.is_some(){"fixed"}else{"selected"},"rule":model.genes().rule,"work":spent,"pilot_work":pilot_work,"pilot":pilot_receipts,"phase_work":phase_work,"writes_winner":writes,"writes_all":writes+if fixed.is_none(){48*(RULES.len()-1)}else{0},"local_live":live,"replay_payload":memory.capacity()*std::mem::size_of::<Pair>(),"train_ns":train_ns,"iid":iid.iter().map(|d|score(&model,&state,d)).collect::<Vec<_>>(),"ood":ood.iter().map(|d|score(&model,&state,d)).collect::<Vec<_>>() }));
            }
        }
    }
    assert_eq!(rows.len(), 192);
    println!(
        "AXON_BUDGETED_SELECTION {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective sequential drift benchmark with independent reference feedback"]
fn sequential_drift_prospective() {
    let mut rows = Vec::new();
    for (family, name) in FAMILIES.iter().enumerate() {
        for world in 12..16 {
            let mut rng = 0xa3b7_48e1_019d_9031 ^ ((family as u64 + 1) << 32) ^ (world as u64 + 1);
            let coeff: [[f32; 6]; 4] =
                std::array::from_fn(|_| std::array::from_fn(|_| draw(&mut rng)));
            let collect = |split, n| {
                (0..PHASES)
                    .map(|p| samples(family, world, p, split, n, &coeff))
                    .collect::<Vec<_>>()
            };
            let train = collect(0, TRAIN);
            let calibration = collect(6, VALID);
            let reference = collect(7, 32);
            let stable = collect(8, 64);
            let shifted = collect(9, 64);
            let mut keys = std::collections::BTreeSet::new();
            for split in [&train, &calibration, &reference, &stable, &shifted] {
                for (x, _) in split.iter().flatten() {
                    assert!(keys.insert(x.map(f32::to_bits)));
                }
            }
            let model = Model::new(genes(Rule::RobustQuarticDelta, 907 + world as u64)).unwrap();
            let mut state = model.begin("drift-v2", Mode::Association).unwrap();
            let mut memory: Vec<Pair> = Vec::new();
            let mut work = 0;
            for (phase, examples) in train.iter().enumerate() {
                for step in 0..WRITES {
                    let (x, y) = if phase > 0 && step % 2 == 1 {
                        memory[(step / 2) % memory.len()]
                    } else {
                        examples[(if phase == 0 { step } else { step / 2 }) % TRAIN]
                    };
                    work += model
                        .associate(&mut state, &x, &y, 200_000, 262_144)
                        .unwrap()
                        .work;
                }
                if phase + 1 < PHASES {
                    memory.extend(examples.iter().step_by(TRAIN / BUFFER).copied());
                }
            }
            let observed: Vec<_> = train.iter().flatten().map(|p| p.0.as_slice()).collect();
            let cal: Vec<_> = calibration
                .iter()
                .flatten()
                .map(|p| (p.0.as_slice(), p.1.as_slice()))
                .collect();
            let guard =
                Calibrated::fit(&model, &state, &observed, &cal, 1000, 2_000_000, 262_144).unwrap();
            let breach = |x: &[f32; 4], y: &[f32; 4]| {
                let q = guard.query(x, 0.2, 200_000, 262_144).unwrap();
                let b = q
                    .prediction
                    .output
                    .iter()
                    .zip(y)
                    .any(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() > q.radius);
                (b, q.work)
            };
            let mut reference_breaches = 0;
            let mut reference_work = 0;
            for (x, y) in reference.iter().flatten() {
                let (b, w) = breach(x, y);
                reference_breaches += usize::from(b);
                reference_work += w;
            }
            // Reference and stream samples are disjoint. Interleave contexts
            // at fixed order to avoid changing only the context at onset.
            for scenario in ["stable", "abrupt", "gradual"] {
                for stride in [1, 4] {
                    let horizon = 256 / stride;
                    let mut new = SequentialDrift::from_reference(
                        reference_breaches,
                        128,
                        0.025,
                        0.025,
                        horizon,
                    )
                    .unwrap();
                    let mut old = DriftMonitor::new(8, 4).unwrap();
                    let mut new_at = None;
                    let mut old_at = None;
                    let mut new_alarm = None;
                    let mut old_alarm = None;
                    let mut query_work = 0;
                    // Rotate the sampled context rather than always picking
                    // context zero when feedback is one observation in four.
                    for i in 0..horizon {
                        let t = i * stride + if stride == 4 { i % PHASES } else { 0 };
                        let phase = t % PHASES;
                        let index = t / PHASES;
                        let (x, mut y) = if scenario == "stable" || t < 64 {
                            stable[phase][index]
                        } else {
                            shifted[phase][index]
                        };
                        let delta = if t < 64 || scenario == "stable" {
                            0.0
                        } else if scenario == "abrupt" {
                            0.35
                        } else {
                            0.35 * ((t - 64) as f32 / 96.0).min(1.0)
                        };
                        for v in &mut y {
                            *v += delta;
                        }
                        let q = guard.query(&x, 0.2, 200_000, 262_144).unwrap();
                        query_work += q.work;
                        let next = new.verify(&q, &y).unwrap();
                        let previous = old.verify(&q, &y).unwrap();
                        // Labels arrive eight predictions later; no unseen
                        // outcomes are counted. Delay is charged in alarms.
                        if new_at.is_none() && next.is_some() {
                            new_at = Some(t + 8);
                            new_alarm = next;
                        }
                        if old_at.is_none() && previous.is_some() {
                            old_at = Some(t + 8);
                            old_alarm = previous;
                        }
                    }
                    rows.push(serde_json::json!({"family":name,"world":world,"scenario":scenario,"stride":stride,
                        "null_upper":new.null_upper,"reference_breaches":reference_breaches,"old_at":old_at,"new_at":new_at,
                        "old_verified":old_alarm,"new_verified":new_alarm,"query_work":query_work,
                        "training_work":work,"reference_work":reference_work,"calibration_work":guard.calibration_work}));
                }
            }
        }
    }
    assert_eq!(rows.len(), 192);
    println!(
        "AXON_SEQUENTIAL_DRIFT {}",
        serde_json::to_string(&rows).unwrap()
    );
}

fn confidence_score(guard: &Calibrated<'_>, data: &[Pair]) -> serde_json::Value {
    let mut accepted = 0;
    let mut covered = 0;
    let mut accepted_bad = 0;
    let mut outside = 0;
    let mut work = 0;
    for (x, y) in data {
        let q = guard.query(x, 0.2, 200_000, 262_144).unwrap();
        let e = q
            .prediction
            .output
            .iter()
            .zip(y)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
            .fold(0.0_f64, f64::max);
        covered += usize::from(e <= q.radius);
        if q.decision == ConfidenceDecision::Accepted {
            accepted += 1;
            accepted_bad += usize::from(e > 0.2);
        }
        outside += usize::from(q.decision == ConfidenceDecision::OutsideObservedRange);
        work += q.work;
    }
    serde_json::json!({"cases":data.len(),"accepted":accepted,"covered":covered,"accepted_bad":accepted_bad,"outside":outside,"work":work})
}

fn monitor_score(guard: &Calibrated<'_>, data: &[Vec<Pair>]) -> serde_json::Value {
    let mut monitor = DriftMonitor::new(8, 4).unwrap();
    let mut alarm = None;
    let mut work = 0;
    for (x, y) in data.iter().flatten() {
        let q = guard.query(x, 0.2, 200_000, 262_144).unwrap();
        work += q.work;
        alarm = monitor.verify(&q, y).unwrap();
        if alarm.is_some() {
            break;
        }
    }
    serde_json::json!({"alarm_at":alarm,"query_work":work})
}

#[test]
fn calibrated_prediction_and_robust_update_are_bounded() {
    let m = Model::new(genes(Rule::RobustQuarticDelta, 907)).unwrap();
    let mut s = m.begin("guard", Mode::Association).unwrap();
    let x = [0.0; 4];
    m.associate(&mut s, &x, &[10.0; 4], 200_000, 262_144)
        .unwrap();
    let p = m.query(&s, &x, 200_000, 262_144).unwrap();
    for y in p.output {
        assert!((y - 0.075).abs() < 1e-5);
    }
    let before = m.snapshot(&s).unwrap();
    let lo = [-1.0; 4];
    let hi = [1.0; 4];
    let observed = [lo.as_slice(), hi.as_slice()];
    let y = [0.075; 4];
    let cal = vec![(x.as_slice(), y.as_slice()); 32];
    let guard = Calibrated::fit(&m, &s, &observed, &cal, 1000, 200_000, 262_144).unwrap();
    assert!(guard.radius() < 1e-5);
    assert_eq!(
        guard.query(&x, 0.2, 200_000, 262_144).unwrap().decision,
        ConfidenceDecision::Accepted
    );
    assert_eq!(
        guard
            .query(&[2.0; 4], 0.2, 200_000, 262_144)
            .unwrap()
            .decision,
        ConfidenceDecision::OutsideObservedRange
    );
    assert!(guard.query(&x, 0.2, 1, 262_144).is_err());
    assert!(Calibrated::fit(&m, &s, &observed, &cal, 1000, 1, 262_144).is_err());
    assert!(Calibrated::fit(&m, &s, &observed, &cal, 1000, 200_000, 1).is_err());
    assert_eq!(before, m.snapshot(&s).unwrap());
    let p = guard.query(&x, 0.2, 200_000, 262_144).unwrap();
    let mut monitor = DriftMonitor::new(8, 4).unwrap();
    for _ in 0..8 {
        assert_eq!(monitor.verify(&p, &y).unwrap(), None);
    }
    assert!(monitor.verify(&p, &[f32::NAN; 4]).is_err());
    for _ in 0..7 {
        assert_eq!(monitor.verify(&p, &[0.5; 4]).unwrap(), None);
    }
    assert_eq!(monitor.verify(&p, &[0.5; 4]).unwrap(), Some(16));
    assert_eq!(monitor.verify(&p, &y).unwrap(), Some(16));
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
            let calibration: Vec<_> = if world >= 8 {
                (0..PHASES)
                    .map(|p| samples(family, world, p, 6, VALID, &coeff))
                    .collect()
            } else {
                vec![]
            };
            let drift: Vec<_> = if world >= 8 {
                (0..PHASES)
                    .map(|p| samples(family, world, p, 5, TEST, &coeff))
                    .collect()
            } else {
                vec![]
            };
            // Exact bit-pattern disjointness across splits, not merely IDs.
            let mut keys = std::collections::BTreeSet::new();
            for split in [&training, &validation, &iid, &ood, &calibration, &drift] {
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
                    let confidence = if world >= 8 {
                        let observed: Vec<_> =
                            training.iter().flatten().map(|p| p.0.as_slice()).collect();
                        let cal: Vec<_> = calibration
                            .iter()
                            .flatten()
                            .map(|p| (p.0.as_slice(), p.1.as_slice()))
                            .collect();
                        let guard = Calibrated::fit(
                            &model, &state, &observed, &cal, 1000, 2_000_000, 262_144,
                        )
                        .unwrap();
                        serde_json::json!({"radius":guard.radius(),"fit_work":guard.calibration_work,"fit_live":guard.calibration_live_bytes,
                            "iid":iid.iter().map(|d|confidence_score(&guard,d)).collect::<Vec<_>>(),
                            "ood":ood.iter().map(|d|confidence_score(&guard,d)).collect::<Vec<_>>(),
                            "drift":drift.iter().map(|d|confidence_score(&guard,d)).collect::<Vec<_>>(),
                            "monitor_iid":monitor_score(&guard,&iid),"monitor_drift":monitor_score(&guard,&drift)})
                    } else {
                        serde_json::Value::Null
                    };
                    rows.push(serde_json::json!({"family":name,"world":world,"rule":rule,"policy":policy,"updates":PHASES*WRITES,"replays":replay_count,"update_work":update_work,"selection_work":selection_work,"peak_live":peak_live,"memory_payload":memory.len()*std::mem::size_of::<Pair>(),"memory_capacity_payload":memory.capacity()*std::mem::size_of::<Pair>(),"model_bytes":original.len(),"checkpoint_bytes":snapshot.len(),"training_ns":training_ns,"validation":final_validation,"phase_scores":phase_scores,"iid":final_iid,"ood":final_ood,"confidence":confidence}));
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
