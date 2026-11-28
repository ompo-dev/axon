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
