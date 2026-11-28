use super::*;

fn reheader(bytes: &[u8], magic: &[u8; 8], change: impl FnOnce(&mut serde_json::Value)) -> Vec<u8> {
    let (b, end) = body(bytes, magic).unwrap();
    let mut header: serde_json::Value = serde_json::from_slice(&b[12..end]).unwrap();
    change(&mut header);
    let mut altered = framed(magic, &header).unwrap();
    altered.extend_from_slice(&b[end..]);
    finish(altered).unwrap()
}

#[test]
fn valid_checksums_do_not_bypass_typed_state_and_genome_boundaries() {
    let model = Model::new(genes(Rule::Hebbian, Position::Rotary)).unwrap();
    let bytes = model.to_bytes().unwrap();
    for (name, value) in [
        ("revision", serde_json::json!(2)),
        ("extra", serde_json::json!(true)),
    ] {
        let altered = reheader(&bytes, MAGIC, |h| h[name] = value);
        assert!(Model::from_bytes(&altered).is_err());
    }
    let state = model.begin("owner", Mode::Sequence).unwrap();
    let checkpoint = model.snapshot(&state).unwrap();
    for (name, value) in [
        ("revision", serde_json::json!(2)),
        ("extra", serde_json::json!(true)),
        ("slots", serde_json::json!(u64::MAX)),
        ("position", serde_json::json!(MAX_POSITION + 1)),
        ("scope", serde_json::json!("other")),
        ("mode", serde_json::json!("association")),
        ("model", serde_json::json!(model.identity.wrapping_add(1))),
    ] {
        let altered = reheader(&checkpoint, STATE_MAGIC, |h| h[name] = value);
        assert!(model.restore("owner", Mode::Sequence, &altered).is_err());
    }
    let (body, end) = body(&checkpoint, STATE_MAGIC).unwrap();
    for value in [f32::NAN, f32::INFINITY, 1e10] {
        let mut altered = body.to_vec();
        altered[end..end + 4].copy_from_slice(&value.to_le_bytes());
        assert!(
            model
                .restore("owner", Mode::Sequence, &finish(altered).unwrap())
                .is_err()
        );
    }
    let mut g = genes(Rule::Hebbian, Position::Rotary);
    g.dimensions = 32;
    g.neurons = 256;
    g.layers = 4;
    let large = Model::new(g).unwrap();
    let mut state = large.begin("bounded", Mode::Sequence).unwrap();
    let before = large.snapshot(&state).unwrap();
    assert!(
        large
            .step(
                &mut state,
                &vectors(32, 1)[0],
                2_000_000,
                262144 - large.retained_bytes()
            )
            .is_err()
    );
    assert_eq!(before, large.snapshot(&state).unwrap());
}

fn genes(rule: Rule, position: Position) -> Genes {
    Genes {
        seed: 47,
        dimensions: 8,
        neurons: 32,
        layers: 2,
        position,
        rule,
        decay: 1.0,
        learning_rate: 1.0,
    }
}
fn close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() <= 1e-4 + 1e-4 * y.abs(), "{x} vs {y}");
    }
}
fn vectors(d: usize, count: usize) -> Vec<Vec<f32>> {
    (0..count)
        .map(|i| {
            (0..d)
                .map(|j| (((i * 17 + j * 11 + 3) % 31) as f32 - 15.0) / 8.0)
                .collect()
        })
        .collect()
}

#[test]
fn affine_representation_fixed_budget_campaign() {
    // This is an architectural diagnostic, not the M1 external corpus gate.
    // No held-out targets are read until after all 144 updates.
    let seeds = [907, 911, 919, 929, 937];
    let train = [0.5_f32, 0.75, 1.0, 1.5, 2.0, 2.5];
    let heldout = [0.625_f32, 1.25, 3.0];
    let base = [0.1_f32, -0.2, 0.3, -0.4, 0.5, -0.6, 0.7, -0.8];
    let mut all = Vec::new();
    for family in ["invariant", "magnitude", "translation", "nonlinear"] {
        let sample = |s: f32| {
            let x = base
                .iter()
                .map(|v| {
                    if family == "translation" {
                        v + s - 1.5
                    } else {
                        v * s
                    }
                })
                .collect::<Vec<_>>();
            let t = match family {
                "invariant" => 0.8,
                "magnitude" => 0.3 * s,
                "translation" => 0.4 * (s - 1.5),
                _ => 0.2 * s * s,
            };
            let y = vec![t, -t, t * 0.5, -t * 0.5, t * 0.25, -t * 0.25, 0.0, 0.0];
            (x, y)
        };
        for rule in [Rule::Frozen, Rule::Delta, Rule::AffineDelta] {
            for seed in seeds {
                let mut g = genes(rule, Position::None);
                g.seed = seed;
                g.learning_rate = 0.5;
                let model = Model::new(g).unwrap();
                let mut state = model
                    .begin("representation-audit", Mode::Association)
                    .unwrap();
                let start = std::time::Instant::now();
                let mut work = 0;
                let mut live = 0;
                for _ in 0..24 {
                    for s in train {
                        let (x, y) = sample(s);
                        let r = model
                            .associate(&mut state, &x, &y, 200_000, 262_144)
                            .unwrap();
                        work += r.work;
                        live = live.max(r.live_bytes);
                    }
                }
                let train_ns = start.elapsed().as_nanos();
                let mut correct = 0;
                let mut mse = 0.0_f64;
                let mut errors = Vec::new();
                for s in heldout {
                    let (x, y) = sample(s);
                    let r = model.query(&state, &x, 200_000, 262_144).unwrap();
                    let e = r
                        .output
                        .iter()
                        .zip(y)
                        .map(|(a, b)| (f64::from(*a) - f64::from(b)).powi(2))
                        .sum::<f64>()
                        / 8.0;
                    correct += usize::from(e <= 1e-4);
                    mse += e / 3.0;
                    errors.push(e);
                }
                assert_eq!(state.position(), 144);
                let packed = model.to_bytes().unwrap();
                let state_bytes = model.snapshot(&state).unwrap();
                let decoded = Model::from_bytes(&packed).unwrap();
                let restored = decoded
                    .restore("representation-audit", Mode::Association, &state_bytes)
                    .unwrap();
                assert_eq!(state_bytes, decoded.snapshot(&restored).unwrap());
                all.push(serde_json::json!({"family":family,"rule":rule,"seed":seed,"correct":correct,"cases":3,"mse":mse,"errors":errors,"updates":144,"work":work,"train_ns":train_ns,"max_live_bytes":live,"model_bytes":packed.len(),"checkpoint_bytes":state_bytes.len()}));
            }
        }
    }
    println!(
        "AXON_REPRESENTATION_AUDIT {}",
        serde_json::to_string(&all).unwrap()
    );
    assert_eq!(all.len(), 60);
}

#[test]
fn nonlinear_retention_fixed_budget_campaign() {
    for shared in [false, true] {
        nonlinear_retention_campaign(shared);
    }
}

fn nonlinear_retention_campaign(shared: bool) {
    // Fixed synthetic diagnostic. Labels for evaluation are not used by the
    // learner or scheduler. A and B occupy different coordinates but share W.
    let seeds = [907, 911, 919, 929, 937];
    let axis = [-1.0_f32, -0.5, 0.5, 1.0];
    let train: Vec<_> = axis
        .iter()
        .flat_map(|&a| axis.iter().map(move |&b| (a, b)))
        .collect();
    let heldout = [
        (-0.75, 0.25),
        (0.25, -0.75),
        (0.75, 0.75),
        (-0.25, -0.25),
        (1.25, -0.75),
        (-1.25, 1.25),
    ];
    let sample = |task: usize, (a, b): (f32, f32)| {
        let x = if shared {
            vec![a, b, if task == 0 { -1.0 } else { 1.0 }, 0.0]
        } else if task == 0 {
            vec![a, b, 0.0, 0.0]
        } else {
            vec![0.0, 0.0, a, b]
        };
        let t = if shared && task == 1 {
            -0.15 + a * b + 0.5 * a * a - 0.25 * b * b - 0.2 * a + 0.3 * b
        } else if task == 0 {
            0.15 + a * b + 0.5 * a * a - 0.25 * b * b + 0.1 * a
        } else {
            0.15 - 0.7 * a * b - 0.4 * a * a + 0.6 * b * b - 0.2 * b
        };
        (x, vec![t, -t, 0.5 * t, -0.5 * t])
    };
    let mut rows = Vec::new();
    for rule in [
        Rule::AffineDelta,
        Rule::QuadraticDelta,
        Rule::ProjectedDelta,
    ] {
        for seed in seeds {
            for replay in [false, true] {
                let mut g = genes(rule, Position::None);
                g.seed = seed;
                g.dimensions = 4;
                g.learning_rate = 0.5;
                let model = Model::new(g).unwrap();
                let mut state = model
                    .begin("nonlinear-retention", Mode::Association)
                    .unwrap();
                let score = |state: &State, task: usize| {
                    let errors: Vec<_> = heldout
                        .iter()
                        .map(|&pair| {
                            let (x, y) = sample(task, pair);
                            let r = model.query(state, &x, 200_000, 262_144).unwrap();
                            r.output
                                .iter()
                                .zip(y)
                                .map(|(a, b)| (f64::from(*a) - f64::from(b)).powi(2))
                                .sum::<f64>()
                                / 4.0
                        })
                        .collect();
                    let correct = errors.iter().filter(|&&e| e <= 1e-4).count();
                    let mse = errors.iter().sum::<f64>() / errors.len() as f64;
                    serde_json::json!({"correct":correct,"mse":mse,"errors":errors})
                };
                let mut work = 0;
                let mut live = 0;
                let mut durations = [0_u128; 2];
                let mut before = None;
                for (phase, duration) in durations.iter_mut().enumerate() {
                    let start = std::time::Instant::now();
                    for pass in 0..24 {
                        let task = if phase == 1 && replay && pass % 2 == 0 {
                            0
                        } else {
                            phase
                        };
                        for &pair in &train {
                            let (x, y) = sample(task, pair);
                            let r = model
                                .associate(&mut state, &x, &y, 200_000, 262_144)
                                .unwrap();
                            work += r.work;
                            live = live.max(r.live_bytes);
                        }
                    }
                    *duration = start.elapsed().as_nanos();
                    if phase == 0 {
                        // Read-only measurement; phase 2 never branches on it.
                        before = Some(score(&state, 0));
                    }
                }
                let a = score(&state, 0);
                let b = score(&state, 1);
                let snapshot = model.snapshot(&state).unwrap();
                let packed = model.to_bytes().unwrap();
                let decoded = Model::from_bytes(&packed).unwrap();
                let restored = decoded
                    .restore("nonlinear-retention", Mode::Association, &snapshot)
                    .unwrap();
                assert_eq!(snapshot, decoded.snapshot(&restored).unwrap());
                assert_eq!(state.position(), 768);
                rows.push(serde_json::json!({"shared_coordinates":shared,"rule":rule,"seed":seed,"replay":replay,"before_a":before,"after_a":a,"after_b":b,"updates":768,"work":work,"max_live_bytes":live,"model_bytes":packed.len(),"checkpoint_bytes":snapshot.len(),"phase_ns":durations}));
            }
        }
    }
    assert_eq!(rows.len(), 30);
    println!(
        "AXON_NONLINEAR_AUDIT {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
fn nonlinear_keys_are_bounded_and_seeded_features_are_reproducible() {
    let mut g = genes(Rule::QuadraticDelta, Position::None);
    assert!(Model::new(g).is_err()); // 45 features do not fit 32 slots.
    g.dimensions = 4;
    for rule in [Rule::QuadraticDelta, Rule::ProjectedDelta] {
        g.rule = rule;
        let model = Model::new(g).unwrap();
        let clone = Model::from_bytes(&model.to_bytes().unwrap()).unwrap();
        let x = [-1.0, 0.5, 0.25, 2.0];
        let mut work = 0;
        let k = model.key(&x, &mut work).unwrap();
        assert_eq!(k, clone.key(&x, &mut 0).unwrap());
        assert_eq!(&k[..5], &[1.0, -1.0, 0.5, 0.25, 2.0]);
        let mut state = model.begin("nonlinear", Mode::Association).unwrap();
        model
            .associate(&mut state, &x, &[1.0, -1.0, 0.5, -0.5], 200_000, 262_144)
            .unwrap();
        close(
            &model.query(&state, &x, 200_000, 262_144).unwrap().output,
            &[1.0, -1.0, 0.5, -0.5],
        );
        let before = model.snapshot(&state).unwrap();
        assert!(
            model
                .associate(&mut state, &x, &[1.0; 4], 1, 262_144)
                .is_err()
        );
        assert_eq!(before, model.snapshot(&state).unwrap());
        g.seed += 1;
        let other = Model::new(g).unwrap();
        if rule == Rule::ProjectedDelta {
            assert_ne!(k, other.key(&x, &mut 0).unwrap());
        }
    }
}

#[test]
fn cubic_replay_audit() {
    let axis = [-1.0_f32, -0.5, 0.0, 0.5, 1.0];
    let train: Vec<_> = axis
        .iter()
        .flat_map(|&a| axis.iter().map(move |&b| (a, b)))
        .collect();
    let heldout = [
        (-0.75, 0.25),
        (0.25, -0.75),
        (0.75, 0.75),
        (-0.25, -0.25),
        (1.25, -0.75),
        (-1.25, 1.25),
    ];
    let mut rows = Vec::new();
    let mut datasets = Vec::new();
    for world in 0..5 {
        for quartic in [false, true] {
            let sample = |task: usize, (a, b): (f32, f32)| {
                let c = if task == 0 { -1.0 } else { 1.0 };
                let k = world as f32;
                let t = 0.1 + (0.6 + k * 0.1) * a * a * a - (0.3 + k * 0.05) * a * b * b
                    + (0.2 + k * 0.02) * b * b * b
                    + 0.4 * a * b
                    + c * (0.15 * a * a - 0.2 * b + 0.1)
                    + if quartic { 0.6 * a * a * b * b } else { 0.0 };
                (vec![a, b, c, 0.0], vec![t, -t, 0.5 * t, -0.5 * t])
            };
            let a_train: Vec<_> = train.iter().map(|&p| sample(0, p)).collect();
            let b_train: Vec<_> = train.iter().map(|&p| sample(1, p)).collect();
            let a_test: Vec<_> = heldout.iter().map(|&p| sample(0, p)).collect();
            let b_test: Vec<_> = heldout.iter().map(|&p| sample(1, p)).collect();
            datasets.push(serde_json::json!({"world":world,"quartic":quartic,"train":[a_train,b_train],"test":[a_test,b_test]}));
            for rule in [Rule::QuadraticDelta, Rule::CubicDelta, Rule::LegendreDelta] {
                for policy in ["none", "cyclic", "priority4"] {
                    let mut g = genes(rule, Position::None);
                    g.seed = 907 + world as u64;
                    g.dimensions = 4;
                    g.neurons = 40;
                    g.learning_rate = 0.5;
                    let model = Model::new(g).unwrap();
                    let mut state = model.begin("cubic-audit", Mode::Association).unwrap();
                    let mut update_work = 0;
                    let mut selection_work = 0;
                    let mut max_live = 0;
                    let mut replay = 0;
                    let mut before = None;
                    let score = |s: &State, data: &[(Vec<f32>, Vec<f32>)]| {
                        let errors: Vec<_> = data
                            .iter()
                            .map(|(x, y)| {
                                let r = model.query(s, x, 200_000, 262_144).unwrap();
                                r.output
                                    .iter()
                                    .zip(y)
                                    .map(|(a, b)| (f64::from(*a) - f64::from(*b)).powi(2))
                                    .sum::<f64>()
                                    / 4.0
                            })
                            .collect();
                        serde_json::json!({"correct":errors.iter().filter(|&&e| e<=1e-4).count(),"mse":errors.iter().sum::<f64>()/errors.len() as f64,"errors":errors})
                    };
                    let start = std::time::Instant::now();
                    for phase in 0..2 {
                        for step in 0..800 {
                            let item = if phase == 0 {
                                &a_train[step % 25]
                            } else if policy != "none" && step % 2 == 1 {
                                let index = if policy == "priority4" {
                                    let ids =
                                        std::array::from_fn::<_, 4, _>(|i| (replay * 4 + i) % 25);
                                    let window = ids.map(|i| {
                                        (a_train[i].0.as_slice(), a_train[i].1.as_slice())
                                    });
                                    let choice = model
                                        .select_replay(&state, &window, 200_000, 262_144)
                                        .unwrap();
                                    selection_work += choice.work;
                                    ids[choice.index]
                                } else {
                                    replay % 25
                                };
                                replay += 1;
                                &a_train[index]
                            } else {
                                let i = if policy == "none" { step } else { step / 2 };
                                &b_train[i % 25]
                            };
                            let r = model
                                .associate(&mut state, &item.0, &item.1, 200_000, 262_144)
                                .unwrap();
                            update_work += r.work;
                            max_live = max_live.max(r.live_bytes);
                        }
                        if phase == 0 {
                            before = Some(score(&state, &a_test));
                        }
                    }
                    let ns = start.elapsed().as_nanos();
                    assert_eq!(state.position(), 1600);
                    let state_bytes = model.snapshot(&state).unwrap();
                    let packed = model.to_bytes().unwrap();
                    let decoded = Model::from_bytes(&packed).unwrap();
                    let restored = decoded
                        .restore("cubic-audit", Mode::Association, &state_bytes)
                        .unwrap();
                    assert_eq!(state_bytes, decoded.snapshot(&restored).unwrap());
                    rows.push(serde_json::json!({"world":world,"quartic":quartic,"rule":rule,"policy":policy,"before_a":before,"after_a":score(&state,&a_test),"after_b":score(&state,&b_test),"updates":1600,"replays":replay,"update_work":update_work,"selection_work":selection_work,"max_live":max_live,"model_bytes":packed.len(),"checkpoint_bytes":state_bytes.len(),"elapsed_ns":ns,"candidate_payload_bytes":if policy=="none" {0} else {25*8*4}}));
                }
            }
        }
    }
    assert_eq!(rows.len(), 90);
    println!("AXON_CUBIC_AUDIT {}", serde_json::to_string(&rows).unwrap());
    println!(
        "AXON_CUBIC_DATASETS {}",
        serde_json::to_string(&datasets).unwrap()
    );
}

#[test]
fn replay_selection_is_read_only_and_bounded_and_cubic_keys_fit() {
    let mut g = genes(Rule::CubicDelta, Position::None);
    g.dimensions = 4;
    assert!(Model::new(g).is_err());
    g.neurons = 40;
    let model = Model::new(g).unwrap();
    let x = [2.0, -1.0, 0.5, 0.0];
    let key = model.key(&x, &mut 0).unwrap();
    assert_eq!(key.len(), 40);
    assert_eq!(key[15], 8.0);
    assert_eq!(key[16], -4.0);
    let mut state = model.begin("replay", Mode::Association).unwrap();
    let z = [0.0; 4];
    let y = [1.0; 4];
    let other = [2.0; 4];
    let candidates = [
        (x.as_slice(), y.as_slice()),
        (z.as_slice(), other.as_slice()),
    ];
    let before = model.snapshot(&state).unwrap();
    let choice = model
        .select_replay(&state, &candidates, 200_000, 262_144)
        .unwrap();
    assert_eq!(choice.index, 1);
    assert_eq!(model.snapshot(&state).unwrap(), before);
    assert!(
        model
            .select_replay(&state, &candidates, choice.work - 1, 262_144)
            .is_err()
    );
    assert!(model.select_replay(&state, &[], 200_000, 262_144).is_err());
    assert!(
        model
            .select_replay(&state, &[candidates[0]; 65], 200_000, 262_144)
            .is_err()
    );
    assert_eq!(model.snapshot(&state).unwrap(), before);
    model
        .associate(&mut state, &x, &y, 200_000, 262_144)
        .unwrap();
    close(
        &model.query(&state, &x, 200_000, 262_144).unwrap().output,
        &y,
    );
}

#[test]
fn affine_rule_preserves_signed_magnitude_and_accepts_zero() {
    let model = Model::new(genes(Rule::AffineDelta, Position::None)).unwrap();
    let mut state = model.begin("affine", Mode::Association).unwrap();
    let mut x = vec![0.0; 8];
    for i in 0..128 {
        x[0] = (i % 3) as f32 - 1.0;
        let y = vec![2.0 * x[0] + 0.25; 8];
        model
            .associate(&mut state, &x, &y, 200_000, 262_144)
            .unwrap();
    }
    for v in [-3.0, 0.0, 2.0] {
        x[0] = v;
        close(
            &model.query(&state, &x, 200_000, 262_144).unwrap().output,
            &[2.0 * v + 0.25; 8],
        );
    }
    let before = model.snapshot(&state).unwrap();
    assert!(
        model
            .associate(&mut state, &x, &[1.0; 8], 1, 262_144)
            .is_err()
    );
    assert_eq!(before, model.snapshot(&state).unwrap());
}

#[test]
fn plasticity_changes_state_not_genes_and_delta_corrects_repeated_associations() {
    let key = vectors(8, 1).remove(0);
    let mut old = vec![0.0; 8];
    old[2] = 1.0;
    let mut new = vec![0.0; 8];
    new[5] = 1.0;
    for rule in [Rule::Frozen, Rule::Hebbian, Rule::Delta, Rule::AffineDelta] {
        let model = Model::new(genes(rule, Position::None)).unwrap();
        let original = model.to_bytes().unwrap();
        let mut state = model.begin("private-owner", Mode::Association).unwrap();
        let zero = model.query(&state, &key, 2_000_000, 262144).unwrap();
        assert_eq!(zero.output, vec![0.0; 8]);
        for _ in 0..4 {
            model
                .associate(&mut state, &key, &old, 2_000_000, 262144)
                .unwrap();
        }
        model
            .associate(&mut state, &key, &new, 2_000_000, 262144)
            .unwrap();
        let before = model.snapshot(&state).unwrap();
        let answer = model.query(&state, &key, 2_000_000, 262144).unwrap();
        assert_eq!(before, model.snapshot(&state).unwrap());
        assert_eq!(answer.synapses_written, 0);
        match rule {
            Rule::Frozen => assert_eq!(answer.output, vec![0.0; 8]),
            Rule::Hebbian => assert!(answer.output[2] > answer.output[5]),
            Rule::Delta
            | Rule::AffineDelta
            | Rule::QuadraticDelta
            | Rule::CubicDelta
            | Rule::LegendreDelta
            | Rule::QuarticDelta
            | Rule::BoundedQuarticDelta
            | Rule::RobustQuarticDelta
            | Rule::FourierDelta
            | Rule::ProjectedDelta => close(&answer.output, &new),
        }
        assert_eq!(model.to_bytes().unwrap(), original);
        let fresh = model.begin("private-owner", Mode::Association).unwrap();
        assert_eq!(
            model.query(&fresh, &key, 2_000_000, 262144).unwrap().output,
            vec![0.0; 8]
        );
        let restored = model
            .restore("private-owner", Mode::Association, &before)
            .unwrap();
        assert_eq!(model.snapshot(&restored).unwrap(), before);
        assert!(
            model
                .restore("another-owner", Mode::Association, &before)
                .is_err()
        );
        assert!(
            model
                .restore("private-owner", Mode::Sequence, &before)
                .is_err()
        );
        let mut other = genes(rule, Position::None);
        other.seed = 71;
        assert!(
            Model::new(other)
                .unwrap()
                .restore("private-owner", Mode::Association, &before)
                .is_err()
        );
        assert!(Model::from_bytes(&before).is_err());
        assert!(
            model
                .restore("private-owner", Mode::Association, &original)
                .is_err()
        );
    }
}

// Independent dense, strictly-lower-triangular attention oracle, not streaming S.
fn dense(model: &Model, inputs: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let g = model.genes();
    let (d, n) = (g.dimensions, g.neurons);
    let [enc, enc_v, dec] = model.reference_parameters();
    let norm = |v: &[f32]| {
        let mean = v.iter().map(|x| *x as f64).sum::<f64>() / v.len() as f64;
        let variance = v.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / v.len() as f64;
        v.iter()
            .map(|x| ((*x as f64 - mean) / (variance + 1e-5).sqrt()) as f32)
            .collect::<Vec<_>>()
    };
    let mul = |v: &[f32], m: &[f32], width: usize| {
        (0..width)
            .map(|j| (0..v.len()).map(|i| v[i] * m[i * width + j]).sum::<f32>())
            .collect::<Vec<_>>()
    };
    let mut x = inputs.iter().map(|v| norm(v)).collect::<Vec<_>>();
    for _ in 0..g.layers {
        let values = x.clone();
        let positive = x
            .iter()
            .map(|v| {
                mul(v, &enc, n)
                    .into_iter()
                    .map(|v| v.max(0.0))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        let mut keys = positive.clone();
        if g.position == Position::Rotary {
            for (t, k) in keys.iter_mut().enumerate() {
                for j in (0..n).step_by(2) {
                    let a = t as f64 / 65536f64.powf(j as f64 / n as f64);
                    let (c, s) = (a.cos() as f32, a.sin() as f32);
                    let (v, w) = (k[j], k[j + 1]);
                    k[j] = v * c - w * s;
                    k[j + 1] = w * c + v * s;
                }
            }
        }
        for t in 0..x.len() {
            let mut attention = vec![0.0; d];
            for past in 0..t {
                let weight = keys[t]
                    .iter()
                    .zip(&keys[past])
                    .map(|(q, k)| q * k)
                    .sum::<f32>();
                for (j, a) in attention.iter_mut().enumerate() {
                    *a += weight * values[past][j];
                }
            }
            let mapped = mul(&norm(&attention), &enc_v, n);
            let gates = mapped
                .iter()
                .zip(&positive[t])
                .map(|(a, b)| a.max(0.0) * b)
                .collect::<Vec<_>>();
            let y = norm(&mul(&gates, &dec, d));
            x[t] = norm(
                &values[t]
                    .iter()
                    .zip(y)
                    .map(|(a, b)| a + b)
                    .collect::<Vec<_>>(),
            );
        }
    }
    x
}

#[test]
fn recurrent_bdh_cell_matches_dense_past_attention_and_checkpoint_chunks() {
    for position in [Position::None, Position::Rotary] {
        let model = Model::new(genes(Rule::Hebbian, position)).unwrap();
        let inputs = vectors(8, 17);
        let expected = dense(&model, &inputs);
        let mut state = model.begin("sequence-a", Mode::Sequence).unwrap();
        let mut outputs = Vec::new();
        let size = state.retained_bytes();
        for (i, input) in inputs.iter().enumerate() {
            let result = model.step(&mut state, input, 2_000_000, 262144).unwrap();
            close(&result.output, &expected[i]);
            assert_eq!(result.position, i);
            assert_eq!(result.neurons_active.len(), 2);
            assert!(result.live_bytes < 262144);
            assert_eq!(state.retained_bytes(), size);
            outputs.push(result.output);
            if i == 7 {
                state = model
                    .restore(
                        "sequence-a",
                        Mode::Sequence,
                        &model.snapshot(&state).unwrap(),
                    )
                    .unwrap();
            }
        }
        let prefix = dense(&model, &inputs[..8]);
        for i in 0..8 {
            close(&prefix[i], &outputs[i]);
        }
        let mut uninterrupted = model.begin("sequence-a", Mode::Sequence).unwrap();
        for input in &inputs {
            model
                .step(&mut uninterrupted, input, 2_000_000, 262144)
                .unwrap();
        }
        assert_eq!(
            model.snapshot(&state).unwrap(),
            model.snapshot(&uninterrupted).unwrap()
        );
    }
}

#[test]
fn failures_are_atomic_and_codecs_refuse_cross_identity_and_corruption() {
    let model = Model::new(genes(Rule::Hebbian, Position::Rotary)).unwrap();
    let bytes = model.to_bytes().unwrap();
    let restored = Model::from_bytes(&bytes).unwrap();
    assert_eq!(restored.to_bytes().unwrap(), bytes);
    assert_eq!(restored.retained_bytes(), model.retained_bytes());
    let mut state = model.begin("scope", Mode::Sequence).unwrap();
    let before = model.snapshot(&state).unwrap();
    for input in [vec![0.0; 7], vec![f32::NAN; 8], vec![1e7; 8]] {
        assert!(model.step(&mut state, &input, 2_000_000, 262144).is_err());
        assert_eq!(before, model.snapshot(&state).unwrap());
    }
    for (work, mem) in [
        (0, 262144),
        (1, 262144),
        (2_000_001, 262144),
        (2_000_000, 0),
    ] {
        assert!(model.step(&mut state, &[1.0; 8], work, mem).is_err());
        assert_eq!(before, model.snapshot(&state).unwrap());
    }
    let mut broken = bytes.clone();
    let end = broken.len() - 9;
    broken[end] ^= 1;
    assert!(Model::from_bytes(&broken).is_err());
    assert!(Model::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    let mut corrupt = before.clone();
    let end = corrupt.len() - 9;
    corrupt[end] ^= 1;
    assert!(model.restore("scope", Mode::Sequence, &corrupt).is_err());
    state.position = MAX_POSITION;
    let last = model.snapshot(&state).unwrap();
    assert!(
        model
            .step(&mut state, &[1.0; 8], 2_000_000, 262144)
            .is_err()
    );
    assert_eq!(last, model.snapshot(&state).unwrap());
    assert!(model.begin("", Mode::Sequence).is_err());
    for (d, n, l) in [(3, 32, 2), (8, 15, 2), (8, 33, 2), (8, 32, 0), (8, 32, 5)] {
        let mut g = genes(Rule::Hebbian, Position::None);
        g.dimensions = d;
        g.neurons = n;
        g.layers = l;
        assert!(Model::new(g).is_err());
    }
}

#[test]
fn neuron_and_latent_dimensions_are_independent_and_bounded() {
    for d in [4, 8, 16, 32] {
        for n in [16, 64, 128] {
            let mut g = genes(Rule::Hebbian, Position::Rotary);
            g.dimensions = d;
            g.neurons = n;
            let model = Model::new(g).unwrap();
            let mut state = model.begin("dimensions", Mode::Sequence).unwrap();
            for v in vectors(d, 5) {
                let out = model.step(&mut state, &v, 2_000_000, 262144).unwrap();
                assert_eq!(out.output.len(), d);
                assert!(out.neurons_active.iter().all(|a| *a <= n));
            }
            assert!(model.snapshot(&state).unwrap().len() < MAX_BYTES);
        }
    }
}
