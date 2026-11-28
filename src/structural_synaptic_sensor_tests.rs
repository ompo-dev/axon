//! External real-sensor evaluation. No class labels are used by the learner.
use super::super::growth::{Graph, GrowthGenes, GrowthPolicy};
use serde::Deserialize;
use std::{collections::BTreeSet, fs::File, time::Instant};

type Pair = ([f32; 6], [f32; 6]);

#[derive(Deserialize)]
struct Fixture {
    schema: String,
    groups: Vec<Group>,
}
#[derive(Deserialize)]
struct Group {
    name: String,
    reserve_ids: Vec<String>,
    budgets: Vec<Budget>,
}
#[derive(Deserialize)]
struct Budget {
    episodes: usize,
    training: Vec<Pair>,
    reserve: Vec<Pair>,
    training_ids: Vec<String>,
}

fn fit(g: &mut Graph, rows: &[Pair], births: usize, policy: GrowthPolicy) -> (usize, u128) {
    let data = rows
        .iter()
        .map(|(x, y)| (x.as_slice(), y.as_slice()))
        .collect::<Vec<_>>();
    let start = Instant::now();
    let r = g
        .develop(&data, births, policy, 150_000_000, 4_000_000)
        .unwrap();
    (r.work_bound, start.elapsed().as_nanos())
}

fn score(g: &Graph, rows: &[Pair]) -> serde_json::Value {
    let mut mse = 0.0;
    let mut worst = 0.0_f64;
    let mut persistence = 0.0;
    let mut better = 0;
    let mut practical = 0;
    for (x, y) in rows {
        let p = g.predict_regulated(x).unwrap();
        let e = p
            .iter()
            .zip(y)
            .map(|(&a, &b)| (a - f64::from(b)).powi(2))
            .sum::<f64>()
            / 6.0;
        let b = x
            .iter()
            .zip(y)
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).powi(2))
            .sum::<f64>()
            / 6.0;
        assert!(e.is_finite());
        mse += e;
        worst = worst.max(e);
        persistence += b;
        better += usize::from(e < b);
        practical += usize::from(e <= 1e-2);
    }
    serde_json::json!({"mse":mse/rows.len() as f64,"persistence":persistence/rows.len() as f64,
        "relative_mse":mse/persistence,"worst_mse":worst,"better_than_persistence":better,"practical":practical,"cases":rows.len()})
}

#[test]
#[ignore = "requires checksum-pinned public UCI fixture; see preparation script"]
fn external_robot_sensor_transfer() {
    let path = std::env::var("AXON_ROBOT_FIXTURE")
        .unwrap_or_else(|_| ".axon-memory/uci-robotfailure-20261128/protocol.json".into());
    let fixture: Fixture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
    assert_eq!(fixture.schema, "axon-robot-observations/v1");
    assert_eq!(fixture.groups.len(), 3);
    let mut globally_disjoint = BTreeSet::new();
    for group in &fixture.groups {
        assert_eq!(group.budgets.len(), 2);
        let large = &group.budgets[1];
        assert_eq!(large.episodes, 16);
        assert_eq!(large.training_ids.len(), 16);
        assert!(
            group.budgets[0]
                .training_ids
                .iter()
                .all(|id| large.training_ids.contains(id))
        );
        for id in group.reserve_ids.iter().chain(&large.training_ids) {
            assert!(globally_disjoint.insert(id));
        }
        for b in &group.budgets {
            assert_eq!(b.training.len(), b.episodes * 14);
            assert_eq!(b.reserve.len(), group.reserve_ids.len() * 14);
        }
    }
    let genes = GrowthGenes {
        seed: 907,
        dimensions: 6,
        max_links: 8,
        proposals: 48,
    };
    let mut sources = Vec::new();
    for group in &fixture.groups {
        let b = &group.budgets[1];
        let mut learned = Graph::birth(genes).unwrap();
        let mut random = Graph::birth(genes).unwrap();
        let lc = fit(&mut learned, &b.training, 8, GrowthPolicy::Experience);
        let rc = fit(&mut random, &b.training, 8, GrowthPolicy::Random);
        sources.push((learned.structure(), random.structure(), lc, rc));
    }
    let mut rows = Vec::new();
    for (target, group) in fixture.groups.iter().enumerate() {
        for b in &group.budgets {
            for (policy, births) in [("affine", 0), ("cold-growth", 8), ("random-growth", 8)] {
                let mut g = Graph::birth(genes).unwrap();
                let cost = fit(
                    &mut g,
                    &b.training,
                    births,
                    if policy == "random-growth" {
                        GrowthPolicy::Random
                    } else {
                        GrowthPolicy::Experience
                    },
                );
                rows.push(serde_json::json!({"target":group.name,"source":null,"episodes":b.episodes,"policy":policy,"links":g.links().len(),
                    "work_bound":cost.0,"fit_ns":cost.1,"ancestor_work":0,"test":score(&g,&b.reserve)}));
            }
            for (source, (learned, random, lc, rc)) in sources.iter().enumerate() {
                if source == target {
                    continue;
                }
                for (policy, s, cost) in
                    [("inherited", learned, lc), ("random-inherited", random, rc)]
                {
                    let mut g = Graph::birth_from_structure(genes, s).unwrap();
                    let child_cost = fit(&mut g, &b.training, 0, GrowthPolicy::Frozen);
                    rows.push(serde_json::json!({"target":group.name,"source":fixture.groups[source].name,"episodes":b.episodes,
                        "policy":policy,"links":g.links().len(),"work_bound":child_cost.0,"fit_ns":child_cost.1,
                        "ancestor_work":cost.0,"test":score(&g,&b.reserve)}));
                }
            }
        }
    }
    assert_eq!(rows.len(), 42);
    println!(
        "AXON_EXTERNAL_ROBOT {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[derive(Deserialize)]
struct EnergyFixture {
    schema: String,
    warmup_transitions: usize,
    groups: Vec<EnergyGroup>,
}
#[derive(Deserialize)]
struct EnergyGroup {
    name: String,
    values: Vec<[f32; 6]>,
    #[serde(default)]
    gaps: Vec<usize>,
}

#[test]
#[ignore = "real chronological evidence consolidation on existing public fixtures"]
fn external_exact_evidence_consolidation() {
    use super::super::growth::{EvidenceGraph, OnlineGenes, OnlineGraph};
    let mut results = Vec::new();
    for (dataset, path) in [
        ("energy", ".axon-memory/uci-energy-20261128/protocol.json"),
        ("sml", ".axon-memory/uci-sml2010-20261128/protocol.json"),
    ] {
        let fixture: EnergyFixture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
        for group in fixture.groups {
            let gaps: BTreeSet<_> = group.gaps.into_iter().collect();
            let all: Vec<Pair> = group
                .values
                .windows(2)
                .enumerate()
                .filter(|(i, _)| !gaps.contains(i))
                .map(|(_, v)| (v[0], v[1]))
                .collect();
            let prefix = fixture.warmup_transitions;
            let genes = GrowthGenes {
                seed: 907,
                dimensions: 6,
                max_links: 8,
                proposals: 48,
            };
            let mut parent = Graph::birth(genes).unwrap();
            let ancestral = fit(&mut parent, &all[..prefix], 4, GrowthPolicy::Experience);
            let structure = parent.structure();
            let cut = prefix + (all.len() - prefix) * 4 / 5;
            let data = &all[prefix..cut];
            let reserve = &all[cut..];
            let config = OnlineGenes {
                ridge: 0.05,
                retention: 1.0,
                innovation_limit: None,
            };
            let mut reference = OnlineGraph::birth(genes, &structure, config).unwrap();
            let mut direct_work = 0;
            for (x, y) in data {
                direct_work += reference
                    .observe(x, y, 1_000_000, 262_144)
                    .unwrap()
                    .work_bound;
            }
            let mut parts = Vec::new();
            let mut acquisition_work = 0;
            let mut peak = 0;
            let mut merge_work = 0;
            let start = Instant::now();
            for segment in 0..4 {
                let lo = data.len() * segment / 4;
                let hi = data.len() * (segment + 1) / 4;
                let mut evidence =
                    EvidenceGraph::birth(genes, &structure, config.ridge, 17, lo as u64).unwrap();
                for (i, (x, y)) in data[lo..hi].iter().enumerate() {
                    let r = evidence
                        .observe((lo + i) as u64, x, y, 1_000_000, 262_144)
                        .unwrap();
                    acquisition_work += r.work_bound;
                    peak = peak.max(r.payload_bound);
                }
                let b = evidence.checkpoint();
                let restored = EvidenceGraph::restore(&b).unwrap();
                assert_eq!(b, restored.checkpoint());
                parts.push(restored);
            }
            // Merge pairs, then merge their two adjacent ranges.
            for _ in 0..2 {
                let mut next = Vec::new();
                for pair in parts.as_chunks::<2>().0 {
                    let (merged, r) = pair[0].merge(&pair[1], 10_000_000, 262_144).unwrap();
                    assert!(r.accepted);
                    merge_work += r.work_bound;
                    peak = peak.max(r.payload_bound);
                    let merged = merged.unwrap();
                    let b = merged.checkpoint();
                    let restored = EvidenceGraph::restore(&b).unwrap();
                    assert_eq!(b, restored.checkpoint());
                    next.push(restored);
                }
                parts = next;
            }
            let merged = parts.pop().unwrap();
            assert_eq!(merged.observations(), data.len() as u64);
            let mut max_abs = 0.0_f64;
            let mut mse = 0.0;
            let mut persistence = 0.0;
            let mut mse_reference = 0.0;
            for (x, y) in reserve {
                let p = merged.predict(x).unwrap();
                let q = reference.predict(x).unwrap();
                for ((&a, &b), (&x, &y)) in p.iter().zip(&q).zip(x.iter().zip(y)) {
                    max_abs = max_abs.max((a - b).abs());
                    mse += (a - f64::from(y)).powi(2);
                    mse_reference += (b - f64::from(y)).powi(2);
                    persistence += (f64::from(x) - f64::from(y)).powi(2);
                }
            }
            assert!(
                max_abs < 1e-6,
                "real fusion discrepancy {dataset}/{}: {max_abs}",
                group.name
            );
            results.push(serde_json::json!({"dataset":dataset,"group":group.name,"training":data.len(),"reserve":reserve.len(),
                "max_prediction_difference":max_abs,"mse":mse/(reserve.len()*6) as f64,
                "reference_mse":mse_reference/(reserve.len()*6) as f64,"relative_mse":mse/persistence,
                "direct_work":direct_work,"acquisition_work":acquisition_work,"merge_work":merge_work,
                "ancestral_work":ancestral.0,"peak":peak,"payload":merged.payload_bytes(),"checkpoint_bytes":merged.checkpoint().len(),
                "elapsed_ns":start.elapsed().as_nanos()}));
        }
    }
    assert_eq!(results.len(), 5);
    println!(
        "AXON_REAL_EVIDENCE {}",
        serde_json::to_string(&results).unwrap()
    );
}

#[test]
#[ignore = "prospective chronological public sensor stream"]
fn external_energy_prequential() {
    use super::super::growth::{OnlineGenes, OnlineGraph, PredictionCompetition};
    let path = std::env::var("AXON_ENERGY_FIXTURE")
        .unwrap_or_else(|_| ".axon-memory/uci-energy-20261128/protocol.json".into());
    let fixture: EnergyFixture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
    assert_eq!(fixture.schema, "axon-energy-stream/v1");
    assert_eq!(fixture.warmup_transitions, 288);
    assert_eq!(fixture.groups.len(), 3);
    let genes = GrowthGenes {
        seed: 907,
        dimensions: 6,
        max_links: 8,
        proposals: 48,
    };
    let mut results = Vec::new();
    for group in fixture.groups {
        assert_eq!(group.values.len(), 19735);
        let warmup: Vec<Pair> = group.values[..289]
            .windows(2)
            .map(|v| (v[0], v[1]))
            .collect();
        let mut parent = Graph::birth(genes).unwrap();
        let ancestry = fit(&mut parent, &warmup, 8, GrowthPolicy::Experience);
        let empty = Graph::birth(genes).unwrap().structure();
        let structure = parent.structure();
        let mut learners = [
            OnlineGraph::birth(
                genes,
                &empty,
                OnlineGenes {
                    ridge: 0.01,
                    retention: 0.99,
                    innovation_limit: None,
                },
            )
            .unwrap(),
            OnlineGraph::birth(
                genes,
                &structure,
                OnlineGenes {
                    ridge: 0.01,
                    retention: 1.0,
                    innovation_limit: None,
                },
            )
            .unwrap(),
            OnlineGraph::birth(
                genes,
                &structure,
                OnlineGenes {
                    ridge: 0.01,
                    retention: 0.99,
                    innovation_limit: None,
                },
            )
            .unwrap(),
            OnlineGraph::birth(
                genes,
                &structure,
                OnlineGenes {
                    ridge: 0.01,
                    retention: 0.99,
                    innovation_limit: Some(0.1),
                },
            )
            .unwrap(),
            OnlineGraph::birth(
                genes,
                &structure,
                OnlineGenes {
                    ridge: 0.01,
                    retention: 0.95,
                    innovation_limit: None,
                },
            )
            .unwrap(),
        ];
        let labels = [
            "affine-forget",
            "struct-retain",
            "struct-forget",
            "struct-robust",
            "struct-fast",
            "persistence",
            "competition",
            "static-growth",
        ];
        let mut competition = PredictionCompetition::new(6, 6, 0.95, 0.05).unwrap();
        let mut mse = [0.0; 8];
        let mut worst = [0.0_f64; 8];
        let mut work = [0; 8];
        let mut peak = [0; 8];
        let mut ns = [0_u128; 8];
        let mut reconditioned = [0; 5];
        let mut cases = 0;
        let mut weights = [0.0; 6];
        for (i, window) in group.values.windows(2).enumerate() {
            let (x, y) = (&window[0], &window[1]);
            let mut predictions = Vec::new();
            for (k, g) in learners.iter_mut().enumerate() {
                let start = Instant::now();
                let r = g.observe(x, y, 500_000, 262_144).unwrap();
                ns[k] += start.elapsed().as_nanos();
                work[k] += r.work_bound;
                peak[k] = peak[k].max(r.payload_bound);
                reconditioned[k] += usize::from(r.reconditioned);
                predictions.push(r.prediction);
            }
            predictions.push(x.iter().map(|&v| f64::from(v)).collect());
            let refs = predictions.iter().map(Vec::as_slice).collect::<Vec<_>>();
            let start = Instant::now();
            let w = competition.weights();
            let combined = competition.verify(&refs, y).unwrap();
            ns[6] += start.elapsed().as_nanos();
            work[6] += competition.work_bound();
            predictions.push(combined);
            if i >= fixture.warmup_transitions {
                let start = Instant::now();
                predictions.push(parent.predict_regulated(x).unwrap());
                ns[7] += start.elapsed().as_nanos();
                for (k, p) in predictions.iter().enumerate() {
                    let e = p
                        .iter()
                        .zip(y)
                        .map(|(&a, &b)| (a - f64::from(b)).powi(2))
                        .sum::<f64>()
                        / 6.0;
                    mse[k] += e;
                    worst[k] = worst[k].max(e);
                }
                for (a, b) in weights.iter_mut().zip(w) {
                    *a += b;
                }
                cases += 1;
            }
            // Prove state persistence without changing the stream.
            if i % 4096 == 4095 {
                for g in &mut learners {
                    let b = g.checkpoint();
                    *g = OnlineGraph::restore(&b).unwrap();
                    assert_eq!(b, g.checkpoint());
                }
            }
        }
        assert_eq!(cases, 19446);
        let combined_work = work[6] + work[..5].iter().sum::<usize>();
        let combined_peak = peak[..5].iter().sum::<usize>() + competition.payload_bound();
        ns[6] += ns[..5].iter().sum::<u128>();
        work[6] = combined_work;
        peak[6] = combined_peak;
        for (i, policy) in labels.into_iter().enumerate() {
            results.push(serde_json::json!({"group":group.name,"policy":policy,"cases":cases,"mse":mse[i]/cases as f64,"relative_mse":mse[i]/mse[5],
                "worst":worst[i],"work":work[i],"peak":peak[i],"ns":ns[i],"ancestral_work":ancestry.0,
                "reconditioned":reconditioned.get(i),"weights":if i==6{Some(weights.map(|v|v/cases as f64))}else{None}}));
        }
    }
    assert_eq!(results.len(), 24);
    println!(
        "AXON_ENERGY_PREQUENTIAL {}",
        serde_json::to_string(&results).unwrap()
    );
}

#[test]
#[ignore = "stability retest on energy and prospective independent SML2010 stream"]
fn stabilized_real_streams() {
    use super::super::growth::{OnlineGenes, OnlineGraph, PredictionCompetition};
    let mut rows = Vec::new();
    for (dataset, path) in [
        (
            "energy-retest",
            ".axon-memory/uci-energy-20261128/protocol.json",
        ),
        (
            "sml-prospective",
            ".axon-memory/uci-sml2010-20261128/protocol.json",
        ),
    ] {
        let fixture: EnergyFixture = serde_json::from_reader(File::open(path).unwrap()).unwrap();
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 6,
            max_links: 8,
            proposals: 48,
        };
        for group in fixture.groups {
            let gaps: BTreeSet<_> = group.gaps.iter().copied().collect();
            let warmup: Vec<Pair> = group.values[..289]
                .windows(2)
                .enumerate()
                .filter(|(i, _)| !gaps.contains(i))
                .map(|(_, v)| (v[0], v[1]))
                .collect();
            let mut parent = Graph::birth(genes).unwrap();
            let ancestor = fit(&mut parent, &warmup, 8, GrowthPolicy::Experience);
            let structure = parent.structure();
            let empty = Graph::birth(genes).unwrap().structure();
            let calibration: Vec<_> = group.values[..289].iter().map(|x| x.as_slice()).collect();
            let configs = [
                OnlineGenes {
                    ridge: 0.01,
                    retention: 0.99,
                    innovation_limit: None,
                },
                OnlineGenes {
                    ridge: 0.01,
                    retention: 0.95,
                    innovation_limit: None,
                },
                OnlineGenes {
                    ridge: 0.05,
                    retention: 0.99,
                    innovation_limit: None,
                },
                OnlineGenes {
                    ridge: 0.05,
                    retention: 0.95,
                    innovation_limit: None,
                },
                OnlineGenes {
                    ridge: 0.05,
                    retention: 0.99,
                    innovation_limit: Some(0.1),
                },
            ];
            let mut learners = [
                OnlineGraph::birth(genes, &empty, configs[0]).unwrap(),
                OnlineGraph::birth(genes, &structure, configs[0]).unwrap(),
                OnlineGraph::birth(genes, &structure, configs[1]).unwrap(),
                OnlineGraph::birth_stabilized(genes, &structure, configs[2], &calibration).unwrap(),
                OnlineGraph::birth_stabilized(genes, &structure, configs[3], &calibration).unwrap(),
                OnlineGraph::birth_stabilized(genes, &structure, configs[4], &calibration).unwrap(),
            ];
            let mut gate = PredictionCompetition::new(5, 6, 0.95, 0.05).unwrap();
            let mut sums = [0.0; 8];
            let mut worst = [0.0_f64; 8];
            let mut work = [0; 8];
            let mut peak = [0; 8];
            let mut ns = [0_u128; 8];
            let mut cases = 0;
            for (i, window) in group.values.windows(2).enumerate() {
                if gaps.contains(&i) {
                    continue;
                }
                let (x, y) = (&window[0], &window[1]);
                let mut predictions = Vec::new();
                for (k, g) in learners.iter_mut().enumerate() {
                    let start = Instant::now();
                    let r = g.observe(x, y, 500_000, 262_144).unwrap();
                    ns[k] += start.elapsed().as_nanos();
                    work[k] += r.work_bound;
                    peak[k] = peak[k].max(r.payload_bound);
                    predictions.push(r.prediction);
                }
                predictions.push(x.iter().map(|&v| f64::from(v)).collect());
                let chosen = [0, 3, 4, 5, 6].map(|k| predictions[k].as_slice());
                let start = Instant::now();
                predictions.push(gate.verify_median(&chosen, y).unwrap());
                ns[7] += start.elapsed().as_nanos();
                work[7] += gate.median_work_bound();
                if i >= 288 {
                    for (k, p) in predictions.iter().enumerate() {
                        let e = p
                            .iter()
                            .zip(y)
                            .map(|(&a, &b)| (a - f64::from(b)).powi(2))
                            .sum::<f64>()
                            / 6.0;
                        sums[k] += e;
                        worst[k] = worst[k].max(e);
                    }
                    cases += 1;
                }
                if i % 4096 == 4095 {
                    for g in &mut learners {
                        let b = g.checkpoint();
                        *g = OnlineGraph::restore(&b).unwrap();
                        assert_eq!(b, g.checkpoint());
                    }
                }
            }
            for k in [0, 3, 4, 5] {
                work[7] += work[k];
                peak[7] += peak[k];
                ns[7] += ns[k];
            }
            peak[7] += gate.payload_bound();
            for (k, policy) in [
                "affine",
                "raw-forget",
                "raw-fast",
                "stable-forget",
                "stable-fast",
                "stable-robust",
                "persistence",
                "median-competition",
            ]
            .into_iter()
            .enumerate()
            {
                rows.push(serde_json::json!({"dataset":dataset,"group":group.name,"policy":policy,"cases":cases,
                    "mse":sums[k]/cases as f64,"ratio":sums[k]/sums[6],"worst":worst[k],
                    "work":work[k],"peak":peak[k],"ns":ns[k],"ancestor_work":ancestor.0,"skipped_gaps":gaps.len()}));
            }
        }
    }
    assert_eq!(rows.len(), 40);
    println!(
        "AXON_STABILIZED_STREAMS {}",
        serde_json::to_string(&rows).unwrap()
    );
}
