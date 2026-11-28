//! Prequential evaluation: predict before seeing each outcome.
use super::super::super::growth::{OnlineGenes, OnlineGraph};
use super::*;

#[test]
#[ignore = "prospective online learning under repeated environmental change"]
fn online_plasticity_prospective() {
    let mut rows = Vec::new();
    for (kind, &family) in FAMILIES.iter().enumerate() {
        for lineage in 0..4 {
            let seed = 0xd2c5_671a_397b_aed1_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let genes = GrowthGenes {
                seed: 3301 + lineage as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 48,
            };
            let original = World::new(kind, seed ^ 0x1234);
            let altered = World::new((kind + 2) % 6, seed ^ 0x3245);
            let ancestor = World::new(kind, seed ^ 0x88);
            let data = observe(ancestor, seed ^ 0x77, 96);
            let mut parent = Graph::birth(genes).unwrap();
            let ancestor_cost = fit(&mut parent, &data, 8, GrowthPolicy::Experience).0;
            let structure = parent.structure();
            // Every policy sees exactly the same stream, including outliers.
            let mut rng = seed ^ 0xaa55;
            let mut stream = Vec::new();
            let mut state = [0.0; 2];
            for i in 0..1536 {
                if i % 8 == 0 {
                    state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
                }
                let action = ACTIONS[(random(&mut rng) % 9) as usize];
                let x = [state[0], state[1], action[0], action[1]];
                state = if (512..1024).contains(&i) {
                    altered
                } else {
                    original
                }
                .transition(state, action);
                let truth = [state[0], state[1], 0.0, 0.0];
                let mut label = truth;
                if lineage >= 2 && i % 13 == 0 {
                    label[0] += 0.8 * draw(&mut rng);
                    label[1] += 0.8 * draw(&mut rng);
                }
                stream.push((x, label, truth));
            }
            for policy in [
                "batch-all",
                "batch-window",
                "online-retain",
                "online-forget",
                "online-robust",
            ] {
                let mut batch = Graph::birth_from_structure(genes, &structure).unwrap();
                let config = OnlineGenes {
                    ridge: 0.01,
                    retention: if policy == "online-retain" { 1.0 } else { 0.99 },
                    innovation_limit: if policy == "online-robust" {
                        Some(0.1)
                    } else {
                        None
                    },
                };
                let mut online = OnlineGraph::birth(genes, &structure, config).unwrap();
                let mut memory = Vec::new();
                let mut errors = [0.0; 3];
                let mut early = [0.0; 3];
                let mut strict = [0; 3];
                let mut update_work = 0;
                let mut learning_ns = 0_u128;
                let mut peak = 0;
                let mut clipped = 0;
                for (i, (x, label, truth)) in stream.iter().enumerate() {
                    let phase = i / 512;
                    let start = Instant::now();
                    let prediction = if policy.starts_with("online") {
                        let r = online.observe(x, label, 100_000, 262_144).unwrap();
                        update_work += r.work_bound;
                        peak = peak.max(r.payload_bound);
                        clipped += usize::from(r.innovation_scale < 1.0);
                        r.prediction
                    } else {
                        let p = batch.predict_regulated(x).unwrap();
                        memory.push((*x, *label));
                        let window = if policy == "batch-all" { 512 } else { 64 };
                        if memory.len() > window {
                            memory.remove(0);
                        }
                        if (i + 1) % 8 == 0 {
                            let r = batch
                                .develop(
                                    &refs(&memory),
                                    0,
                                    GrowthPolicy::Frozen,
                                    150_000_000,
                                    4_000_000,
                                )
                                .unwrap();
                            update_work += r.charged_work_bound;
                            peak = peak.max(
                                r.local_payload_bound
                                    + memory.capacity() * std::mem::size_of::<Pair>(),
                            );
                        }
                        p
                    };
                    learning_ns += start.elapsed().as_nanos();
                    let e = ((prediction[0] - f64::from(truth[0])).powi(2)
                        + (prediction[1] - f64::from(truth[1])).powi(2))
                        * 0.5;
                    errors[phase] += e;
                    if i % 512 < 64 {
                        early[phase] += e;
                    }
                    strict[phase] += usize::from(e <= 1e-4);
                }
                rows.push(serde_json::json!({"family":family,"lineage":lineage,"policy":policy,"links":structure.links().len(),
                    "observations":stream.len(),"ancestor_work":ancestor_cost,"phase_mse":errors.map(|v|v/512.0),
                    "early_mse":early.map(|v|v/64.0),"strict":strict,"work":update_work,"peak":peak,"ns":learning_ns,
                    "retained_samples":memory.len(),"online_payload":if policy.starts_with("online"){online.payload_bytes()}else{0},"clipped":clipped}));
            }
        }
    }
    assert_eq!(rows.len(), 120);
    println!(
        "AXON_ONLINE_PLASTICITY {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective recurring dynamics with hidden regimes and noise"]
fn dormant_memory_prospective() {
    memory_campaign(0..4, false);
}

#[test]
#[ignore = "prospective non-destructive archive memory"]
fn archive_memory_prospective() {
    memory_campaign(4..8, true);
}

fn memory_campaign(lineages: std::ops::Range<usize>, archive_enabled: bool) {
    use super::super::super::growth::{ArchiveMemory, RegimeGenes, RegimeMemory};
    let mut rows = Vec::new();
    for (kind, &family) in FAMILIES.iter().enumerate() {
        for lineage in lineages.clone() {
            let seed = 0x1b91_af45_89e2_3317_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let genes = GrowthGenes {
                seed: 3701 + lineage as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 48,
            };
            let worlds = [
                World::new(kind, seed ^ 0x121),
                World::new((kind + 2) % 6, seed ^ 0x324),
                World::new((kind + 4) % 6, seed ^ 0x543),
            ];
            let mut parent = Graph::birth(genes).unwrap();
            let ancestor = fit(
                &mut parent,
                &observe(World::new(kind, seed ^ 0x987), seed ^ 0x781, 96),
                8,
                GrowthPolicy::Experience,
            );
            let structure = parent.structure();
            let config = OnlineGenes {
                ridge: 0.01,
                retention: 0.99,
                innovation_limit: if lineage % 4 >= 2 { Some(0.15) } else { None },
            };
            // Both protocols receive the identical pre-generated sequence.
            for scenario in ["recurring", "stable"] {
                let mut rng = seed ^ 0x7312;
                let mut stream = Vec::new();
                let mut state = [0.0; 2];
                for i in 0..1536 {
                    if i % 8 == 0 {
                        state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
                    }
                    let a = ACTIONS[(random(&mut rng) % 9) as usize];
                    let x = [state[0], state[1], a[0], a[1]];
                    let regime = if scenario == "stable" {
                        0
                    } else {
                        (i / 256) % 3
                    };
                    state = worlds[regime].transition(state, a);
                    let truth = [state[0], state[1], 0.0, 0.0];
                    let mut y = truth;
                    if lineage % 4 >= 2 && i % 13 == 0 {
                        y[0] += 0.7 * draw(&mut rng);
                        y[1] += 0.7 * draw(&mut rng);
                    }
                    stream.push((x, y, truth));
                }
                let policies = [
                    "single-immediate",
                    "single-delayed",
                    "reset",
                    "dormant",
                    "archive",
                ];
                for &policy in &policies[..if archive_enabled { 5 } else { 4 }] {
                    let mut single = OnlineGraph::birth(genes, &structure, config).unwrap();
                    let template = OnlineGraph::birth(genes, &structure, config).unwrap();
                    let regime_genes = RegimeGenes {
                        capacity: if policy == "reset" { 1 } else { 4 },
                        window: 8,
                        maturity: 64,
                        surprise_ratio: 3.0,
                        error_floor: 0.001,
                        improvement_ratio: 0.65,
                        loss_cap: 0.1,
                    };
                    let mut archive =
                        ArchiveMemory::birth(template.clone(), regime_genes, 8, 2).unwrap();
                    let mut memory = RegimeMemory::birth(template, regime_genes).unwrap();
                    let mut mse = [0.0; 6];
                    let mut early = [0.0; 6];
                    let mut strict = [0; 6];
                    let mut work = 0;
                    let mut peak = 0;
                    let mut ns = 0_u128;
                    let mut births = 0;
                    let mut recalls = 0;
                    let mut evictions = 0;
                    let mut scans = 0;
                    let mut events = Vec::new();
                    for (block, window) in stream.as_chunks::<8>().0.iter().enumerate() {
                        let start = Instant::now();
                        let predictions = if matches!(policy, "dormant" | "reset" | "archive") {
                            let data: Vec<_> = window
                                .iter()
                                .map(|(x, y, _)| (x.as_slice(), y.as_slice()))
                                .collect();
                            let r = if policy == "archive" {
                                archive.observe_window(&data, 2_000_000, 262_144)
                            } else {
                                memory.observe_window(&data, 2_000_000, 262_144)
                            }
                            .unwrap();
                            work += r.work_bound;
                            peak = peak.max(r.payload_bound);
                            births += usize::from(r.allocated);
                            recalls += usize::from(r.recalled);
                            evictions += usize::from(r.evicted);
                            scans += r.evaluated - 1;
                            if r.surprise || r.allocated || r.recalled {
                                events.push((
                                    block * 8,
                                    r.active_before,
                                    r.active_after,
                                    r.allocated,
                                    r.recalled,
                                ));
                            }
                            r.predictions
                        } else {
                            let mut predictions = if policy == "single-delayed" {
                                window
                                    .iter()
                                    .map(|(x, _, _)| single.predict(x).unwrap())
                                    .collect::<Vec<_>>()
                            } else {
                                Vec::new()
                            };
                            if policy == "single-delayed" {
                                work += window.len() * (single.prediction_work() + 8 * 4 + 8);
                            }
                            for (x, y, _) in window {
                                let r = single.observe(x, y, 500_000, 262_144).unwrap();
                                work += r.work_bound;
                                peak = peak.max(r.payload_bound);
                                if policy == "single-immediate" {
                                    predictions.push(r.prediction);
                                }
                            }
                            predictions
                        };
                        if policy == "archive" && (block + 1) % 64 == 0 {
                            let bytes = archive.checkpoint();
                            archive = ArchiveMemory::restore(&bytes).unwrap();
                            assert_eq!(bytes, archive.checkpoint());
                        }
                        ns += start.elapsed().as_nanos();
                        for (j, (p, (_, _, y))) in predictions.iter().zip(window).enumerate() {
                            let i = block * 8 + j;
                            let phase = i / 256;
                            let e = ((p[0] - f64::from(y[0])).powi(2)
                                + (p[1] - f64::from(y[1])).powi(2))
                                * 0.5;
                            mse[phase] += e;
                            if i % 256 < 32 {
                                early[phase] += e;
                            }
                            strict[phase] += usize::from(e <= 1e-4);
                        }
                    }
                    rows.push(serde_json::json!({"family":family,"lineage":lineage,"scenario":scenario,"policy":policy,
                        "phase_mse":mse.map(|v|v/256.0),"early_mse":early.map(|v|v/32.0),"strict":strict,
                        "work":work,"peak":peak,"ns":ns,"births":births,"recalls":recalls,"evictions":evictions,
                        "scans":scans,"events":events,"retained":if policy=="archive"{archive.payload_bytes()}else if policy=="reset"||policy=="dormant"{memory.payload_bytes()}else{single.payload_bytes()},
                        "ancestral_work":ancestor.0}));
                }
            }
        }
    }
    assert_eq!(rows.len(), if archive_enabled { 240 } else { 192 });
    println!(
        "AXON_DORMANT_MEMORY {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective growth during life without replay of old observations"]
fn online_structural_development_prospective() {
    let mut rows = Vec::new();
    for kind in 0..9 {
        for lineage in 0..4 {
            let seed = 0xe3b1_7763_81aa_049d_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let genes = GrowthGenes {
                seed: 4301 + lineage as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 48,
            };
            let world = World::new(kind, seed ^ 0x88);
            let initial = World::new(0, seed ^ 0x99);
            let mut rng = seed ^ 0xa1;
            let mut stream = Vec::new();
            let mut state = [0.0; 2];
            for i in 0..1536 {
                if i % 8 == 0 {
                    state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
                }
                let action = ACTIONS[(random(&mut rng) % 9) as usize];
                let key = [state[0], state[1], action[0], action[1]];
                state = if i < 256 { initial } else { world }.transition(state, action);
                let truth = [state[0], state[1], 0.0, 0.0];
                let mut label = truth;
                if lineage >= 2 && i % 17 == 0 {
                    label[0] += 0.5 * draw(&mut rng);
                    label[1] += 0.5 * draw(&mut rng);
                }
                stream.push((key, label, truth));
            }
            let mut parent = Graph::birth(genes).unwrap();
            let ancestry = fit(
                &mut parent,
                &observe(World::new(kind, seed ^ 0x78), seed ^ 0x11, 96),
                8,
                GrowthPolicy::Experience,
            );
            let empty = Graph::birth(genes).unwrap().structure();
            let inherited = parent.structure();
            let cfg = OnlineGenes {
                ridge: 0.01,
                retention: 0.99,
                innovation_limit: if lineage >= 2 { Some(0.15) } else { None },
            };
            for policy in ["affine", "random-growth", "experience-growth", "inherited"] {
                let mut model = OnlineGraph::birth(
                    genes,
                    if policy == "inherited" {
                        &inherited
                    } else {
                        &empty
                    },
                    cfg,
                )
                .unwrap();
                let mut memory = Vec::new();
                let mut errors = [0.0; 6];
                let mut strict = [0; 6];
                let mut work = 0;
                let mut growth_work = 0;
                let mut peak = 0;
                let mut ns = 0_u128;
                let mut accepted = Vec::new();
                let mut attempts = 0;
                let mut evaluated = 0;
                for (i, (x, y, truth)) in stream.iter().enumerate() {
                    let start = Instant::now();
                    let r = model.observe(x, y, 500_000, 262_144).unwrap();
                    work += r.work_bound;
                    peak = peak.max(r.payload_bound);
                    let phase = i / 256;
                    let e = ((r.prediction[0] - f64::from(truth[0])).powi(2)
                        + (r.prediction[1] - f64::from(truth[1])).powi(2))
                        * 0.5;
                    errors[phase] += e;
                    strict[phase] += usize::from(e <= 1e-4);
                    if matches!(policy, "random-growth" | "experience-growth") {
                        memory.push((*x, *y));
                        if memory.len() == 64 {
                            let p = model.predict(&[0.31, -0.21, 1.0, 0.0]).unwrap();
                            let before = model.observations();
                            let r = model
                                .develop_connection(
                                    &refs(&memory),
                                    if policy == "random-growth" {
                                        GrowthPolicy::Random
                                    } else {
                                        GrowthPolicy::Experience
                                    },
                                    0.1,
                                    2_000_000,
                                    262_144,
                                )
                                .unwrap();
                            assert_eq!(before, model.observations());
                            assert_eq!(p, model.predict(&[0.31, -0.21, 1.0, 0.0]).unwrap());
                            growth_work += r.work_bound;
                            peak = peak.max(
                                r.payload_bound + memory.capacity() * std::mem::size_of::<Pair>(),
                            );
                            attempts += r.proposals;
                            evaluated += r.evaluated;
                            if let Some(l) = r.added {
                                accepted.push((i + 1, l, r.relative_gain));
                            }
                            memory.clear();
                        }
                    }
                    if (i + 1) % 512 == 0 {
                        let b = model.checkpoint();
                        model = OnlineGraph::restore(&b).unwrap();
                        assert_eq!(b, model.checkpoint());
                    }
                    ns += start.elapsed().as_nanos();
                }
                rows.push(serde_json::json!({"kind":kind,"hybrid":kind>=6,"lineage":lineage,"policy":policy,
                    "phase_mse":errors.map(|v|v/256.0),"strict":strict,"work":work+growth_work,"growth_work":growth_work,
                    "peak":peak,"ns":ns,"accepted":accepted,"proposals":attempts,"evaluated":evaluated,"structure":model.structure(),
                    "numeric_payload":model.payload_bytes(),"checkpoint_bytes":model.checkpoint().len(),
                    "ancestor_work":if policy=="inherited"{ancestry.0}else{0}}));
            }
        }
    }
    assert_eq!(rows.len(), 144);
    println!(
        "AXON_ONLINE_DEVELOPMENT {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective growth and pruning with bounded topology under recurring drift"]
fn online_reorganization_prospective() {
    let mut rows = Vec::new();
    for kind in 0..6 {
        for lineage in 0..4 {
            let seed = 0x32b1_36b7_913b_4431_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let genes = GrowthGenes {
                seed: 5101 + lineage as u64,
                dimensions: 4,
                max_links: 4,
                proposals: 48,
            };
            let worlds = [
                World::new(kind, seed ^ 0xa3),
                World::new((kind + 2) % 6, seed ^ 0xc1),
                World::new(0, seed ^ 0xd7),
            ];
            let empty = Graph::birth(genes).unwrap().structure();
            let cfg = OnlineGenes {
                ridge: 0.01,
                retention: 0.99,
                innovation_limit: if lineage >= 2 { Some(0.15) } else { None },
            };
            let mut rng = seed ^ 0xb2;
            let mut state = [0.0; 2];
            let stream: Vec<_> = (0..2304)
                .map(|i| {
                    if i % 8 == 0 {
                        state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
                    }
                    let action = ACTIONS[(random(&mut rng) % 9) as usize];
                    let x = [state[0], state[1], action[0], action[1]];
                    state = worlds[(i / 384) % 3].transition(state, action);
                    let truth = [state[0], state[1], 0.0, 0.0];
                    let mut y = truth;
                    if lineage >= 2 && i % 17 == 0 {
                        y[0] += 0.5 * draw(&mut rng);
                        y[1] += 0.5 * draw(&mut rng);
                    }
                    (x, y, truth)
                })
                .collect();
            for policy in ["affine", "grow", "reorganize"] {
                let mut model = OnlineGraph::birth(genes, &empty, cfg).unwrap();
                let mut memory = Vec::new();
                let mut errors = [0.0; 6];
                let mut strict = [0; 6];
                let mut work = 0;
                let mut search_work = 0;
                let mut peak = 0;
                let mut ns = 0_u128;
                let mut births = 0;
                let mut pruned = 0;
                let mut probes = 0;
                let mut width_sum = 0;
                for (i, (x, y, truth)) in stream.iter().enumerate() {
                    let start = Instant::now();
                    let r = model.observe(x, y, 500_000, 262_144).unwrap();
                    work += r.work_bound;
                    peak = peak.max(r.payload_bound);
                    let e = ((r.prediction[0] - f64::from(truth[0])).powi(2)
                        + (r.prediction[1] - f64::from(truth[1])).powi(2))
                        * 0.5;
                    errors[i / 384] += e;
                    strict[i / 384] += usize::from(e <= 1e-4);
                    width_sum += model.structure().links().len();
                    if policy != "affine" {
                        memory.push((*x, *y));
                        if memory.len() == 64 {
                            let samples = refs(&memory);
                            if policy == "reorganize"
                                && (i + 1) % 128 == 0
                                && !model.structure().links().is_empty()
                            {
                                let r = model
                                    .prune_connection(&samples, 0.05, 0.0001, 10_000_000, 262_144)
                                    .unwrap();
                                pruned += r.removed;
                                probes += r.tested;
                                search_work += r.work_bound;
                                peak = peak.max(
                                    r.payload_bound
                                        + memory.capacity() * std::mem::size_of::<Pair>(),
                                );
                            }
                            let r = model
                                .develop_connection(
                                    &samples,
                                    GrowthPolicy::Experience,
                                    0.1,
                                    2_000_000,
                                    262_144,
                                )
                                .unwrap();
                            births += usize::from(r.added.is_some());
                            search_work += r.work_bound;
                            peak = peak.max(
                                r.payload_bound + memory.capacity() * std::mem::size_of::<Pair>(),
                            );
                            memory.clear();
                        }
                    }
                    if (i + 1) % 384 == 0 {
                        let b = model.checkpoint();
                        model = OnlineGraph::restore(&b).unwrap();
                        assert_eq!(b, model.checkpoint());
                    }
                    ns += start.elapsed().as_nanos();
                }
                rows.push(serde_json::json!({"kind":kind,"lineage":lineage,"policy":policy,"phase_mse":errors.map(|v|v/384.0),
                    "strict":strict,"births":births,"pruned":pruned,"prune_probes":probes,"mean_links":width_sum as f64/2304.0,
                    "final_links":model.structure().links().len(),"work":work+search_work,"search_work":search_work,
                    "peak":peak,"ns":ns,"structure":model.structure()}));
            }
        }
    }
    assert_eq!(rows.len(), 72);
    println!(
        "AXON_ONLINE_REORGANIZATION {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective integrated adaptation and structural memory"]
fn integrated_structural_memory_prospective() {
    integrated_memory_campaign(0..4, false, false);
}

#[test]
#[ignore = "fresh worlds for bounded candidate screening"]
fn budgeted_structural_memory_prospective() {
    integrated_memory_campaign(4..8, true, false);
}

#[test]
#[ignore = "prospective reciprocal recall and conservative structural fusion"]
fn reciprocal_structural_memory_prospective() {
    integrated_memory_campaign(8..12, true, true);
}

#[test]
#[ignore = "prospective composition of independently developed complementary sensor structures"]
fn complementary_information_fusion_prospective() {
    complementary_fusion_campaign(0..4, false);
}

#[test]
#[ignore = "prospective exact fusion of new complementary observation segments"]
fn exact_evidence_fusion_prospective() {
    complementary_fusion_campaign(4..8, true);
}

fn complementary_fusion_campaign(lineages: std::ops::Range<usize>, exact: bool) {
    use super::super::super::growth::EvidenceGraph;
    let mut results = Vec::new();
    fn law(kind: usize, a: f32, b: f32) -> [f32; 2] {
        match kind % 6 {
            0 => [a * b, a * a - b * b],
            1 => [a * a, b * b],
            2 => [a * a * b, a * b * b],
            3 => [a / (1.0 + a.abs()), b / (1.0 + b.abs())],
            4 => [a * b + a * 0.3, b * b - b * 0.2],
            _ => [a * a * a, b * b * b],
        }
    }
    for kind in 0..6 {
        for lineage in lineages.clone() {
            let seed = 0x61fa_118c_b194_657d_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let genes = GrowthGenes {
                seed: 7901 + lineage as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 48,
            };
            let cfg = OnlineGenes {
                ridge: 0.01,
                retention: 1.0,
                innovation_limit: None,
            };
            let mut rng = seed;
            let gains = [
                0.5 + 0.4 * draw(&mut rng),
                0.8 + 0.4 * draw(&mut rng),
                0.7 + 0.4 * draw(&mut rng),
                0.6 + 0.4 * draw(&mut rng),
            ];
            let target = |x: [f32; 4]| {
                let a = law(kind, x[0], x[1]);
                let b = law(kind + 2, x[2], x[3]);
                [
                    gains[0] * a[0] + gains[2] * b[0],
                    gains[1] * a[1] + gains[3] * b[1],
                    0.0,
                    0.0,
                ]
            };
            let left: Vec<Pair> = (0..96)
                .map(|_| {
                    let x = [draw(&mut rng), draw(&mut rng), 0.0, 0.0];
                    (x, target(x))
                })
                .collect();
            let right: Vec<Pair> = (0..96)
                .map(|_| {
                    let x = [0.0, 0.0, draw(&mut rng), draw(&mut rng)];
                    (x, target(x))
                })
                .collect();
            let mut both = left.clone();
            both.extend_from_slice(&right);
            let develop = |data: &[Pair], births: usize| {
                let mut g = Graph::birth(genes).unwrap();
                let ancestor = fit(&mut g, data, births, GrowthPolicy::Experience).0;
                let mut online = OnlineGraph::birth(genes, &g.structure(), cfg).unwrap();
                let mut work = ancestor;
                for (x, y) in data {
                    work += online.observe(x, y, 500_000, 262_144).unwrap().work_bound;
                }
                (online, work, ancestor)
            };
            let (a, aw, ac) = develop(&left, 4);
            let (b, bw, bc) = develop(&right, 4);
            let (joint, jw, _) = develop(&both, 8);
            let (fused, receipt) = a.fuse(&b, 0.5, 2_000_000, 262_144).unwrap();
            let fused = fused.unwrap();
            assert_eq!(fused.observations(), 96);
            assert!(fused.structure().links().len() <= 8);
            assert_eq!(
                fused.checkpoint(),
                OnlineGraph::restore(&fused.checkpoint())
                    .unwrap()
                    .checkpoint()
            );
            let mut evidence_work = 0;
            let mut evidence_merge_work = 0;
            let mut evidence_payload = 0;
            let mut replay_work = 0;
            let mut evidence = None;
            let mut replay = None;
            if exact {
                let mut ea =
                    EvidenceGraph::birth(genes, &a.structure(), cfg.ridge, seed, 0).unwrap();
                let mut eb =
                    EvidenceGraph::birth(genes, &b.structure(), cfg.ridge, seed, 96).unwrap();
                evidence_work = ac + bc;
                for (i, (x, y)) in left.iter().enumerate() {
                    evidence_work += ea
                        .observe(i as u64, x, y, 1_000_000, 262_144)
                        .unwrap()
                        .work_bound;
                }
                for (i, (x, y)) in right.iter().enumerate() {
                    evidence_work += eb
                        .observe(i as u64 + 96, x, y, 1_000_000, 262_144)
                        .unwrap()
                        .work_bound;
                }
                let (merged, r) = ea.merge(&eb, 10_000_000, 262_144).unwrap();
                evidence_merge_work = r.work_bound;
                evidence_work += r.work_bound;
                if let Some(merged) = merged {
                    assert_eq!(merged.observations(), 192);
                    evidence_payload = merged.payload_bytes();
                    let bytes = merged.checkpoint();
                    let merged = EvidenceGraph::restore(&bytes).unwrap();
                    assert_eq!(bytes, merged.checkpoint());
                    let mut reference =
                        OnlineGraph::birth(genes, &merged.structure(), cfg).unwrap();
                    for (x, y) in &both {
                        replay_work += reference
                            .observe(x, y, 500_000, 262_144)
                            .unwrap()
                            .work_bound;
                    }
                    evidence = Some(merged);
                    replay = Some(reference);
                }
            }
            let seen: BTreeSet<_> = both.iter().map(|(x, _)| x.map(f32::to_bits)).collect();
            for domain in 0..3 {
                let mut errors = [0.0; 6];
                let mut strict = [0; 6];
                let mut exact_error = 0.0;
                let mut exact_strict = 0;
                let mut max_replay_difference = 0.0_f64;
                let mut evaluated = 0;
                let mut reserve_rng = seed ^ ((domain as u64 + 1) << 10) ^ 0xa781;
                while evaluated < 128 {
                    let x = match domain {
                        0 => [draw(&mut reserve_rng), draw(&mut reserve_rng), 0.0, 0.0],
                        1 => [0.0, 0.0, draw(&mut reserve_rng), draw(&mut reserve_rng)],
                        _ => [
                            draw(&mut reserve_rng),
                            draw(&mut reserve_rng),
                            draw(&mut reserve_rng),
                            draw(&mut reserve_rng),
                        ],
                    };
                    if seen.contains(&x.map(f32::to_bits)) {
                        continue;
                    }
                    let y = target(x);
                    if let (Some(e), Some(r)) = (&evidence, &replay) {
                        let p = e.predict(&x).unwrap();
                        let q = r.predict(&x).unwrap();
                        for (&a, b) in p.iter().zip(q) {
                            max_replay_difference = max_replay_difference.max((a - b).abs());
                        }
                        let mse = p[..2]
                            .iter()
                            .zip(&y[..2])
                            .map(|(p, &t)| (p - f64::from(t)).powi(2))
                            .sum::<f64>()
                            / 2.0;
                        exact_error += mse;
                        exact_strict += usize::from(mse <= 1e-4);
                    }
                    let ap = a.predict(&x).unwrap();
                    let bp = b.predict(&x).unwrap();
                    let mean = ap
                        .iter()
                        .zip(&bp)
                        .map(|(a, b)| (a + b) * 0.5)
                        .collect::<Vec<_>>();
                    let sum = ap.iter().zip(&bp).map(|(a, b)| a + b).collect::<Vec<_>>();
                    for (i, p) in [
                        ap,
                        bp,
                        mean,
                        sum,
                        fused.predict(&x).unwrap(),
                        joint.predict(&x).unwrap(),
                    ]
                    .iter()
                    .enumerate()
                    {
                        let e = p[..2]
                            .iter()
                            .zip(&y[..2])
                            .map(|(p, &t)| (p - f64::from(t)).powi(2))
                            .sum::<f64>()
                            / 2.0;
                        errors[i] += e;
                        strict[i] += usize::from(e <= 1e-4);
                    }
                    evaluated += 1;
                }
                if evidence.is_some() {
                    assert!(max_replay_difference < 1e-8);
                }
                results.push(serde_json::json!({"kind":kind,"lineage":lineage,"domain":domain,
                    "policies":["left","right","mean","sum","fusion","joint"],"mse":errors.map(|e|e/128.0),"strict":strict,
                    "left_links":a.structure().links().len(),"right_links":b.structure().links().len(),"fused_links":fused.structure().links().len(),
                    "joint_links":joint.structure().links().len(),"branch_work":aw+bw,"fusion_work":receipt.work_bound,
                    "joint_work":jw,"fused_payload":fused.payload_bytes(),"joint_payload":joint.payload_bytes(),
                    "evidence_accepted":evidence.is_some(),"evidence_mse":evidence.as_ref().map(|_|exact_error/128.0),
                    "evidence_strict":exact_strict,"evidence_work":evidence_work,"evidence_merge_work":evidence_merge_work,
                    "evidence_payload":evidence_payload,"union_replay_work":replay_work,"max_replay_difference":max_replay_difference}));
            }
        }
    }
    assert_eq!(results.len(), 72);
    println!(
        "AXON_COMPLEMENTARY_FUSION {}",
        serde_json::to_string(&results).unwrap()
    );
}

fn integrated_memory_campaign(lineages: std::ops::Range<usize>, ranked: bool, fusion: bool) {
    use super::super::super::growth::{ArchiveMemory, RecallPolicy, RegimeGenes};
    let mut rows = Vec::new();
    for (kind, _) in FAMILIES.iter().enumerate() {
        for lineage in lineages.clone() {
            let seed = 0x88e2_31b4_76c1_93b7_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let genes = GrowthGenes {
                seed: 6101 + lineage as u64,
                dimensions: 4,
                max_links: 4,
                proposals: 48,
            };
            let worlds = [
                World::new(kind, seed ^ 0xa3),
                World::new((kind + 2) % 6, seed ^ 0xc1),
                World::new(0, seed ^ 0xd7),
            ];
            let empty = Graph::birth(genes).unwrap().structure();
            let cfg = OnlineGenes {
                ridge: 0.01,
                retention: 0.99,
                innovation_limit: if lineage % 4 >= 2 { Some(0.15) } else { None },
            };
            let mut rng = seed ^ 0xb2;
            let mut state = [0.0; 2];
            let stream: Vec<_> = (0..2304)
                .map(|i| {
                    if i % 8 == 0 {
                        state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
                    }
                    let action = ACTIONS[(random(&mut rng) % 9) as usize];
                    let x = [state[0], state[1], action[0], action[1]];
                    state = worlds[(i / 384) % 3].transition(state, action);
                    let truth = [state[0], state[1], 0.0, 0.0];
                    let mut y = truth;
                    if lineage % 4 >= 2 && i % 17 == 0 {
                        y[0] += 0.5 * draw(&mut rng);
                        y[1] += 0.5 * draw(&mut rng);
                    }
                    (x, y, truth)
                })
                .collect();
            let policies = [
                "affine",
                "grow",
                "selective",
                "integrated",
                "integrated-ranked",
                "integrated-exchange",
                "integrated-fuse",
            ];
            for &policy in &policies[..if fusion {
                7
            } else if ranked {
                5
            } else {
                4
            }] {
                let archived = policy.starts_with("integrated");
                let limit = if matches!(
                    policy,
                    "integrated-ranked" | "integrated-exchange" | "integrated-fuse"
                ) {
                    2
                } else {
                    32
                };
                let recall_policy = match policy {
                    "integrated-exchange" => RecallPolicy::Exchange,
                    "integrated-fuse" => RecallPolicy::Fuse,
                    _ => RecallPolicy::Replace,
                };
                let mut model = OnlineGraph::birth(genes, &empty, cfg).unwrap();
                let mut archive = ArchiveMemory::birth(
                    model.clone(),
                    RegimeGenes {
                        capacity: 4,
                        window: 8,
                        maturity: 64,
                        surprise_ratio: 3.0,
                        error_floor: 0.001,
                        improvement_ratio: 0.65,
                        loss_cap: 0.1,
                    },
                    8,
                    2,
                )
                .unwrap();
                let mut memory = Vec::new();
                let mut errors = [0.0; 6];
                let mut strict = [0; 6];
                let mut early = [0.0; 6];
                let mut work = 0;
                let mut search_work = 0;
                let mut peak = 0;
                let mut ns = 0_u128;
                let mut births = 0;
                let mut pruned = 0;
                let mut probes = 0;
                let mut width_sum = 0;
                let mut recalls = 0;
                let mut snapshots = 0;
                let mut different = 0;
                let mut preserved = 0;
                let mut fusion_attempts = 0;
                let mut fused = 0;
                for (block, window) in stream.as_chunks::<8>().0.iter().enumerate() {
                    let start = Instant::now();
                    let data: Vec<_> = window
                        .iter()
                        .map(|(x, y, _)| (x.as_slice(), y.as_slice()))
                        .collect();
                    let predictions = if archived {
                        let r = archive
                            .observe_window_with(&data, recall_policy, 2_000_000, 262_144)
                            .unwrap();
                        work += r.work_bound;
                        peak = peak.max(r.payload_bound);
                        recalls += usize::from(r.recalled);
                        preserved += usize::from(r.preserved);
                        fusion_attempts += usize::from(r.fusion_attempted);
                        fused += usize::from(r.fused);
                        snapshots += usize::from(r.allocated);
                        r.predictions
                    } else {
                        let p = window
                            .iter()
                            .map(|(x, _, _)| model.predict(x).unwrap())
                            .collect::<Vec<_>>();
                        work += 8 * (model.prediction_work() + 40);
                        for (x, y, _) in window {
                            let r = model.observe(x, y, 500_000, 262_144).unwrap();
                            work += r.work_bound;
                            peak = peak.max(r.payload_bound);
                        }
                        p
                    };
                    for (j, (p, (_, _, truth))) in predictions.iter().zip(window).enumerate() {
                        let i = block * 8 + j;
                        let phase = i / 384;
                        let e = ((p[0] - f64::from(truth[0])).powi(2)
                            + (p[1] - f64::from(truth[1])).powi(2))
                            * 0.5;
                        errors[phase] += e;
                        strict[phase] += usize::from(e <= 1e-4);
                        if i % 384 < 32 {
                            early[phase] += e;
                        }
                    }
                    width_sum += 8 * if archived {
                        archive.active_structure().links().len()
                    } else {
                        model.structure().links().len()
                    };
                    if policy != "affine" {
                        memory.extend(window.iter().map(|(x, y, _)| (*x, *y)));
                        if memory.len() == 64 {
                            let samples = refs(&memory);
                            if policy == "grow" {
                                let r = model
                                    .develop_connection(
                                        &samples,
                                        GrowthPolicy::Experience,
                                        0.1,
                                        2_000_000,
                                        262_144,
                                    )
                                    .unwrap();
                                births += usize::from(r.added.is_some());
                                search_work += r.work_bound;
                                peak = peak.max(r.payload_bound);
                            } else {
                                // At capacity probe replacements only every other window.
                                let links = if archived {
                                    archive.active_structure().links().len()
                                } else {
                                    model.structure().links().len()
                                };
                                if links < genes.max_links || (block + 1) % 16 == 0 {
                                    let r = if archived {
                                        archive.reorganize_active(
                                            &samples, 0.1, limit, 4_000_000, 262_144,
                                        )
                                    } else {
                                        model.reorganize_connection(
                                            &samples, 0.1, limit, 4_000_000, 262_144,
                                        )
                                    }
                                    .unwrap();
                                    births += usize::from(r.added.is_some());
                                    pruned += r.removed;
                                    probes += r.tested;
                                    search_work += r.work_bound;
                                    peak = peak.max(r.payload_bound);
                                }
                            }
                            memory.clear();
                        }
                    }
                    if (block + 1) % 48 == 0 {
                        if archived {
                            let active = archive.active_structure();
                            different += archive
                                .archived_structures()
                                .iter()
                                .filter(|s| **s != active)
                                .count();
                            let b = archive.checkpoint();
                            archive = ArchiveMemory::restore(&b).unwrap();
                            assert_eq!(b, archive.checkpoint());
                        } else {
                            let b = model.checkpoint();
                            model = OnlineGraph::restore(&b).unwrap();
                            assert_eq!(b, model.checkpoint());
                        }
                    }
                    ns += start.elapsed().as_nanos();
                }
                rows.push(serde_json::json!({"kind":kind,"lineage":lineage,"policy":policy,"phase_mse":errors.map(|v|v/384.0),
                    "early_mse":early.map(|v|v/32.0),"strict":strict,"births":births,"pruned":pruned,"prune_probes":probes,"mean_links":width_sum as f64/2304.0,
                    "work":work+search_work,"search_work":search_work,"peak":peak,"ns":ns,"recalls":recalls,"snapshots":snapshots,
                    "different_archive_at_checkpoints":different,"preserved":preserved,"fusion_attempts":fusion_attempts,"fused":fused,
                    "structure":if archived{archive.active_structure()}else{model.structure()}}));
            }
        }
    }
    assert_eq!(
        rows.len(),
        if fusion {
            168
        } else if ranked {
            120
        } else {
            96
        }
    );
    println!(
        "AXON_INTEGRATED_MEMORY {}",
        serde_json::to_string(&rows).unwrap()
    );
}
