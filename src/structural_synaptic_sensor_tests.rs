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
