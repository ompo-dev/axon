//! Hidden dynamics and structural inheritance. Simulator laws are test
//! fixtures, never used by a learned controller except oracle controls.
use super::super::{
    growth::{ActionBudget, Graph, GrowthGenes, GrowthPolicy, Structure},
    random,
};
use super::{Pair, draw};
use std::{collections::BTreeSet, time::Instant};

#[path = "structural_synaptic_evolution_tests.rs"]
mod evolution;
#[path = "structural_synaptic_online_tests.rs"]
mod online;

const ACTIONS: [[f32; 2]; 9] = [
    [-1.0, -1.0],
    [-1.0, 0.0],
    [-1.0, 1.0],
    [0.0, -1.0],
    [0.0, 0.0],
    [0.0, 1.0],
    [1.0, -1.0],
    [1.0, 0.0],
    [1.0, 1.0],
];
const FAMILIES: [&str; 6] = [
    "coupled",
    "bilinear",
    "quadratic",
    "cubic",
    "saturation",
    "oscillatory",
];

#[derive(Clone, Copy)]
struct World {
    kind: usize,
    parameters: [f32; 4],
}
impl World {
    fn new(kind: usize, seed: u64) -> Self {
        let mut rng = seed;
        Self {
            kind,
            parameters: std::array::from_fn(|_| draw(&mut rng)),
        }
    }
    fn transition(self, state: [f32; 2], action: [f32; 2]) -> [f32; 2] {
        // Reserved hybrid dynamics used only in the prospective repertoire
        // experiment. The inherited library never sees these worlds.
        if self.kind >= 6 {
            let (a, b) = match self.kind {
                6 => (1, 3),
                7 => (2, 4),
                _ => (4, 5),
            };
            let left = Self { kind: a, ..self }.transition(state, action);
            let right = Self { kind: b, ..self }.transition(state, action);
            return if self.kind == 8 {
                Self { kind: b, ..self }.transition(left, action)
            } else {
                [(left[0] + right[0]) * 0.5, (left[1] + right[1]) * 0.5]
            };
        }
        let [x, y] = state;
        let [u, v] = action;
        let [a, b, c, d] = self.parameters;
        let base_x = (0.53 + 0.05 * a) * x + (0.34 + 0.04 * b) * u + 0.10 * v + 0.07 * y;
        let base_y = (0.55 + 0.05 * c) * y + (0.35 + 0.04 * d) * v - 0.09 * u + 0.06 * x;
        let (dx, dy) = match self.kind {
            0 => (0.0, 0.0),
            1 => (0.26 * y * u + 0.09 * x * v, -0.24 * x * v + 0.08 * y * u),
            2 => (0.21 * u * v + 0.13 * y * y, -0.20 * u * v - 0.12 * x * x),
            3 => (
                0.33 * x * y * v + 0.10 * u * u * y,
                -0.31 * x * y * u + 0.09 * v * v * x,
            ),
            4 => (
                0.30 * (3.0 * y + v) / (1.0 + (3.0 * y + v).abs()),
                -0.30 * (3.0 * x + u) / (1.0 + (3.0 * x + u).abs()),
            ),
            _ => (
                0.28 * (3.0 * y * u + 0.7 * v).sin(),
                0.28 * (3.0 * x * v - 0.7 * u).sin(),
            ),
        };
        [
            (base_x + dx).clamp(-1.0, 1.0),
            (base_y + dy).clamp(-1.0, 1.0),
        ]
    }
}

fn observe(world: World, seed: u64, n: usize) -> Vec<Pair> {
    let mut rng = seed;
    let mut state = [0.0; 2];
    (0..n)
        .map(|i| {
            if i % 8 == 0 {
                state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
            }
            let action = ACTIONS[(random(&mut rng) % 9) as usize];
            let key = [state[0], state[1], action[0], action[1]];
            state = world.transition(state, action);
            (key, [state[0], state[1], 0.0, 0.0])
        })
        .collect()
}

fn refs(samples: &[Pair]) -> Vec<(&[f32], &[f32])> {
    samples
        .iter()
        .map(|(x, y)| (x.as_slice(), y.as_slice()))
        .collect()
}

fn fit(
    graph: &mut Graph,
    data: &[Pair],
    growth: usize,
    policy: GrowthPolicy,
) -> (usize, usize, u128) {
    let start = Instant::now();
    let r = graph
        .develop(&refs(data), growth, policy, 150_000_000, 4_000_000)
        .unwrap();
    (r.work_bound, r.proposals, start.elapsed().as_nanos())
}

fn score(graph: &Graph, tests: &[Pair]) -> serde_json::Value {
    let errors: Vec<_> = tests
        .iter()
        .map(|(x, y)| {
            let p = graph.predict_regulated(x).unwrap();
            ((p[0] - f64::from(y[0])).powi(2) + (p[1] - f64::from(y[1])).powi(2)) / 2.0
        })
        .collect();
    serde_json::json!({"mse":errors.iter().sum::<f64>()/errors.len() as f64,
        "strict":errors.iter().filter(|&&e|e<=1e-4).count(),
        "practical":errors.iter().filter(|&&e|e<=1e-2).count(),"cases":errors.len()})
}

fn distance(a: [f32; 2], b: [f32; 2]) -> f64 {
    a.iter()
        .zip(b)
        .map(|(&x, y)| (f64::from(x) - f64::from(y)).powi(2))
        .sum()
}

fn oracle(world: World, s: [f32; 2], goal: [f32; 2]) -> usize {
    let mut best = (0, f64::INFINITY);
    for (i, &a) in ACTIONS.iter().enumerate() {
        let next = world.transition(s, a);
        let mut cost = distance(next, goal);
        for b in ACTIONS {
            cost = cost.min(distance(world.transition(next, b), goal));
        }
        if cost < best.1 {
            best = (i, cost);
        }
    }
    best.0
}

fn goals(world: World, seed: u64) -> Vec<([f32; 2], [f32; 2])> {
    let mut rng = seed;
    (0..12)
        .map(|_| {
            let s = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
            let mut g = s;
            for _ in 0..3 {
                g = world.transition(g, ACTIONS[(random(&mut rng) % 9) as usize]);
            }
            (s, g)
        })
        .collect()
}

fn act(
    world: World,
    goals: &[([f32; 2], [f32; 2])],
    graph: Option<&Graph>,
    oracle_control: bool,
    seed: u64,
) -> serde_json::Value {
    let mut rng = seed;
    let choices = ACTIONS.each_ref().map(|a| a.as_slice());
    let mut success = 0;
    let mut actions_taken = 0;
    let mut prediction_queries = 0;
    let mut simulated_oracle_queries = 0;
    let mut work = 0;
    let mut final_loss = 0.0;
    let start = Instant::now();
    for &(mut s, goal) in goals {
        for _ in 0..8 {
            if distance(s, goal) <= 0.0144 {
                break;
            }
            let i = if let Some(g) = graph {
                let p = g
                    .plan(
                        &s,
                        &goal,
                        &choices,
                        ActionBudget {
                            horizon: 2,
                            max_queries: 90,
                            max_work: 2_000_000,
                        },
                    )
                    .unwrap();
                prediction_queries += p.queries;
                work += p.work_bound;
                p.index
            } else if oracle_control {
                simulated_oracle_queries += 90;
                oracle(world, s, goal)
            } else {
                (random(&mut rng) % 9) as usize
            };
            s = world.transition(s, ACTIONS[i]);
            actions_taken += 1;
        }
        let e = distance(s, goal);
        final_loss += e;
        success += usize::from(e <= 0.0144);
    }
    serde_json::json!({"success":success,"episodes":goals.len(),"actions":actions_taken,"queries":prediction_queries,
        "oracle_queries":simulated_oracle_queries,"planning_work_bound":work,"final_loss":final_loss/goals.len() as f64,
        "elapsed_ns":start.elapsed().as_nanos()})
}

#[test]
#[ignore = "prospective closed-loop control and topology inheritance"]
fn inherited_world_models() {
    let mut rows = Vec::new();
    for (kind, name) in FAMILIES.iter().enumerate() {
        for world_id in 0..4 {
            let seed =
                0x9a46_b51c_8a63_7143_u64 ^ ((kind as u64 + 1) << 32) ^ (world_id as u64 + 1);
            let parent_world = World::new(kind, seed);
            let child_world = World::new(kind, seed ^ 0x7c19_4b33_55fe_a903);
            let unrelated_world = World::new((kind + 3) % FAMILIES.len(), seed ^ 0x3322_ffee);
            let genes = GrowthGenes {
                seed: 937 + world_id as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 48,
            };
            let parent_data = observe(parent_world, seed ^ 0x1717, 192);
            let other_data = observe(unrelated_world, seed ^ 0x1717, 192);
            let mut parent = Graph::birth(genes).unwrap();
            let mut random_parent = Graph::birth(genes).unwrap();
            let mut unrelated = Graph::birth(genes).unwrap();
            let mut parent_costs = Vec::new();
            for (g, data, policy) in [
                (&mut parent, &parent_data, GrowthPolicy::Experience),
                (&mut random_parent, &parent_data, GrowthPolicy::Random),
                (&mut unrelated, &other_data, GrowthPolicy::Experience),
            ] {
                let first = fit(g, &data[..96], 4, policy);
                let second = fit(g, data, 4, policy);
                parent_costs.push((first.0 + second.0, first.1 + second.1, first.2 + second.2));
                let bytes = g.checkpoint();
                *g = Graph::restore(&bytes).unwrap();
                assert_eq!(bytes, g.checkpoint());
            }
            let child_data = observe(child_world, seed ^ 0x6565, 96);
            let seen: BTreeSet<_> = child_data
                .iter()
                .map(|(x, _)| x.map(f32::to_bits))
                .collect();
            let tests: Vec<_> = observe(child_world, seed ^ 0x9292, 160)
                .into_iter()
                .filter(|(x, _)| !seen.contains(&x.map(f32::to_bits)))
                .take(128)
                .collect();
            assert_eq!(tests.len(), 128);
            let goals = goals(child_world, seed ^ 0x178953);
            let random_result = act(child_world, &goals, None, false, seed ^ 0x1000);
            let oracle_result = act(child_world, &goals, None, true, seed ^ 0x1000);
            for n in [24, 48, 96] {
                for (policy, source, source_id) in [
                    ("affine", None, None),
                    ("cold-growth", None, None),
                    ("inherited", Some(&parent), Some(0)),
                    ("random-inherited", Some(&random_parent), Some(1)),
                    ("unrelated-inherited", Some(&unrelated), Some(2)),
                ] {
                    let mut graph = if let Some(parent) = source {
                        let structure =
                            Structure::from_bytes(&parent.structure().to_bytes()).unwrap();
                        let child = Graph::birth_from_structure(genes, &structure).unwrap();
                        assert_eq!(child.predict(&[0.1, 0.2, 0.0, 0.0]).unwrap(), vec![0.0; 4]);
                        child
                    } else {
                        Graph::birth(genes).unwrap()
                    };
                    let growth = if policy == "cold-growth" { 8 } else { 0 };
                    let (work, proposals, ns) = fit(
                        &mut graph,
                        &child_data[..n],
                        growth,
                        GrowthPolicy::Experience,
                    );
                    let bytes = graph.checkpoint();
                    let resumed = Graph::restore(&bytes).unwrap();
                    assert_eq!(bytes, resumed.checkpoint());
                    let result = score(&resumed, &tests);
                    let control = if n >= 48 {
                        act(child_world, &goals, Some(&resumed), false, seed ^ 0x1000)
                    } else {
                        serde_json::Value::Null
                    };
                    rows.push(serde_json::json!({"family":name,"world":world_id,"samples":n,"policy":policy,
                        "links":graph.links().len(),"topology_bytes":graph.structure().to_bytes().len(),"checkpoint_bytes":bytes.len(),
                        "work_bound":work,"proposals":proposals,"fit_ns":ns,"ancestor":source_id.map(|i|parent_costs[i]),
                        "test":result,"control":control,"random_control":random_result,"oracle_control":oracle_result}));
                }
            }
        }
    }
    assert_eq!(rows.len(), 360);
    println!(
        "AXON_INHERITED_WORLDS {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "closed-loop curiosity versus random exploration in fresh worlds"]
fn active_experience_acquisition() {
    let mut rows = Vec::new();
    for (kind, name) in FAMILIES.iter().enumerate() {
        for world_id in 4..8 {
            let seed =
                0x9a46_b51c_8a63_7143_u64 ^ ((kind as u64 + 1) << 32) ^ (world_id as u64 + 1);
            let world = World::new(kind, seed);
            let genes = GrowthGenes {
                seed: 937 + world_id as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 48,
            };
            let test = observe(world, seed ^ 0x9292, 160);
            let goals = goals(world, seed ^ 0x178953);
            for policy in ["random", "leverage"] {
                let mut graph = Graph::birth(genes).unwrap();
                let mut rng = seed ^ 0x4ca9;
                let mut observations = Vec::new();
                let mut work = 0;
                let mut choice_work = 0;
                let mut choice_queries = 0;
                let mut state = [0.0; 2];
                let start = Instant::now();
                for i in 0..96 {
                    if i % 8 == 0 {
                        state = [draw(&mut rng) * 0.9, draw(&mut rng) * 0.9];
                    }
                    // Consume identical random draws regardless of policy;
                    // both receive the same exogenous episode starts.
                    let random_index = (random(&mut rng) % 9) as usize;
                    let keys = ACTIONS.map(|a| [state[0], state[1], a[0], a[1]]);
                    let refs = keys.each_ref().map(|x| x.as_slice());
                    let index = if i >= 16 && policy == "leverage" {
                        let choice = graph.experiment(&refs, 2_000_000).unwrap();
                        choice_work += choice.work_bound;
                        choice_queries += choice.candidates;
                        choice.index
                    } else {
                        random_index
                    };
                    let x = keys[index];
                    state = world.transition(state, ACTIONS[index]);
                    observations.push((x, [state[0], state[1], 0.0, 0.0]));
                    if (i + 1) % 8 == 0 && i + 1 >= 16 {
                        let n = i + 1;
                        let growth = if n % 24 == 0 { 2 } else { 0 };
                        work += fit(&mut graph, &observations, growth, GrowthPolicy::Experience).0;
                        if n == 48 || n == 96 {
                            let seen: BTreeSet<_> = observations
                                .iter()
                                .map(|(x, _)| x.map(f32::to_bits))
                                .collect();
                            let reserve: Vec<_> = test
                                .iter()
                                .filter(|(x, _)| !seen.contains(&x.map(f32::to_bits)))
                                .take(128)
                                .copied()
                                .collect();
                            assert_eq!(reserve.len(), 128);
                            let bytes = graph.checkpoint();
                            graph = Graph::restore(&bytes).unwrap();
                            assert_eq!(bytes, graph.checkpoint());
                            rows.push(serde_json::json!({"family":name,"world":world_id,"policy":policy,"samples":n,
                                "links":graph.links().len(),"work_bound":work,"experiment_work_bound":choice_work,
                                "experiment_queries":choice_queries,"elapsed_ns":start.elapsed().as_nanos(),
                                "test":score(&graph,&reserve),"control":act(world,&goals,Some(&graph),false,seed^0x1000)}));
                        }
                    }
                }
            }
        }
    }
    assert_eq!(rows.len(), 96);
    println!(
        "AXON_ACTIVE_EXPERIENCE {}",
        serde_json::to_string(&rows).unwrap()
    );
}
