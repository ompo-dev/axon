//! Multi-generation selection, with matched noncumulative search and
//! fresh environments reserved from all ancestral fitness decisions.
use super::super::super::growth::{EvolutionBudget, ExperienceWindow, evolve_generation};
use super::*;

fn disjoint(world: World, seed: u64, train: &[Pair], n: usize) -> Vec<Pair> {
    let seen: BTreeSet<_> = train.iter().map(|(x, _)| x.map(f32::to_bits)).collect();
    let out: Vec<_> = observe(world, seed, n * 3)
        .into_iter()
        .filter(|(x, _)| !seen.contains(&x.map(f32::to_bits)))
        .take(n)
        .collect();
    assert_eq!(out.len(), n);
    out
}

#[test]
#[ignore = "population evolution across fresh hidden dynamics"]
fn cumulative_evolution_prospective() {
    const GENERATIONS: usize = 8;
    let mut rows = Vec::new();
    for (kind, &family) in FAMILIES.iter().enumerate() {
        for lineage in 0..4 {
            let seed = 0x13a5_2217_ace9_77d1_u64
                ^ ((kind as u64 + 1) << 40)
                ^ ((lineage as u64 + 1) << 24);
            let dna = GrowthGenes {
                seed: 1709 + lineage as u64,
                dimensions: 4,
                max_links: 10,
                proposals: 48,
            };
            let mut ancestors = Vec::new();
            let mut ancestral_work = 0;
            for source in 0..2 {
                let world =
                    World::new((kind + source) % FAMILIES.len(), seed ^ (source as u64 + 1));
                let data = observe(world, seed ^ (source as u64 + 10), 96);
                let mut g = Graph::birth(dna).unwrap();
                ancestral_work += fit(&mut g, &data, 8, GrowthPolicy::Experience).0;
                ancestors.push(g.structure());
            }
            let mut populations = [ancestors.clone(), ancestors.clone()];
            let mut histories: [Vec<Structure>; 2] =
                std::array::from_fn(|_| vec![ancestors[0].clone()]);
            let mut cumulative = [ancestral_work; 2];
            let mut search_costs: [Vec<usize>; 2] = std::array::from_fn(|_| vec![ancestral_work]);
            for generation in 0..GENERATIONS {
                let generation_seed = seed ^ ((generation as u64 + 1) << 12);
                let training: Vec<_> = (0..2)
                    .map(|p| {
                        let world = World::new(
                            (kind + p) % FAMILIES.len(),
                            generation_seed ^ (0x123 + p as u64),
                        );
                        let train = observe(world, generation_seed ^ (0x223 + p as u64), 32);
                        let verify =
                            disjoint(world, generation_seed ^ (0x323 + p as u64), &train, 48);
                        (train, verify)
                    })
                    .collect();
                let learning: Vec<_> = training.iter().map(|(x, _)| refs(x)).collect();
                let verifying: Vec<_> = training.iter().map(|(_, y)| refs(y)).collect();
                let windows: Vec<_> = learning
                    .iter()
                    .zip(&verifying)
                    .map(|(a, b)| ExperienceWindow {
                        learning: a,
                        verification: b,
                    })
                    .collect();
                for mode in 0..2 {
                    let parents = if mode == 0 {
                        &populations[mode]
                    } else {
                        &ancestors
                    };
                    let a = &parents[0];
                    let b = &parents[1];
                    let mut candidates = vec![a.clone(), b.clone()];
                    candidates.push(a.recombine(b, generation_seed ^ 0x9a, 10).unwrap());
                    candidates.push(b.recombine(a, generation_seed ^ 0x9b, 10).unwrap());
                    for i in 0..4 {
                        let parent = &parents[i % 2];
                        candidates.push(
                            parent
                                .mutate(generation_seed ^ (0x881 + i as u64), 10)
                                .unwrap(),
                        );
                    }
                    let results = evolve_generation(
                        dna,
                        &candidates,
                        &windows,
                        EvolutionBudget {
                            max_work: 100_000_000,
                            max_live: 4_000_000,
                            complexity_price: 0.00001,
                        },
                    )
                    .unwrap();
                    let cost = results.iter().map(|r| r.work_bound).sum::<usize>();
                    cumulative[mode] += cost;
                    search_costs[mode].push(cumulative[mode]);
                    histories[mode].push(results[0].structure.clone());
                    let second = results
                        .iter()
                        .find(|r| r.structure != results[0].structure)
                        .unwrap_or(&results[1]);
                    populations[mode] =
                        vec![results[0].structure.clone(), second.structure.clone()];
                }
            }
            // Only after every breeding decision, instantiate each historical
            // champion on two reserved worlds, including a new mixture.
            for target in 0..3 {
                let target_kind = if target < 2 {
                    (kind + target) % FAMILIES.len()
                } else {
                    (kind + 3) % FAMILIES.len()
                };
                let world = World::new(target_kind, seed ^ (0xff91 + target as u64));
                let train = observe(world, seed ^ (0xfeed + target as u64), 48);
                let reserve = disjoint(world, seed ^ (0x9215 + target as u64), &train, 128);
                let goals = goals(world, seed ^ (0x1993 + target as u64));
                for mode in 0..2 {
                    for (generation, structure) in histories[mode].iter().enumerate() {
                        let mut child = Graph::birth_from_structure(dna, structure).unwrap();
                        let c = fit(&mut child, &train[..24], 0, GrowthPolicy::Frozen);
                        let result = score(&child, &reserve);
                        let control = if generation == 0 || generation == GENERATIONS {
                            act(world, &goals, Some(&child), false, seed)
                        } else {
                            serde_json::Value::Null
                        };
                        rows.push(serde_json::json!({"family":family,"target":FAMILIES[target_kind],"lineage":lineage,"target_id":target,"generation":generation,
                            "policy":if mode==0{"cumulative"}else{"reset-search"},"links":structure.links().len(),"structure":structure,"ancestor_work":search_costs[mode][generation],
                            "adaptation_work":c.0,"test":result,"control":control}));
                    }
                }
                for (policy, births) in [("affine", 0), ("cold-growth", 10)] {
                    let mut child = Graph::birth(dna).unwrap();
                    let c = fit(&mut child, &train[..24], births, GrowthPolicy::Experience);
                    rows.push(serde_json::json!({"family":family,"target":FAMILIES[target_kind],"lineage":lineage,"target_id":target,"generation":0,
                        "policy":policy,"links":child.links().len(),"ancestor_work":0,"adaptation_work":c.0,
                        "test":score(&child,&reserve),"control":act(world,&goals,Some(&child),false,seed)}));
                }
            }
        }
    }
    assert_eq!(rows.len(), 1440);
    println!(
        "AXON_CUMULATIVE_EVOLUTION {}",
        serde_json::to_string(&rows).unwrap()
    );
}

#[test]
#[ignore = "prospective inheritance of a repertoire rather than a single champion"]
fn repertoire_recruitment_prospective() {
    let mut rows = Vec::new();
    for lineage in 0..4 {
        let seed = 0xb122_93cd_6f73_4281_u64 ^ ((lineage as u64 + 1) << 32);
        let dna = GrowthGenes {
            seed: 2129 + lineage as u64,
            dimensions: 4,
            max_links: 10,
            proposals: 48,
        };
        let mut learned = Vec::new();
        let mut random_bank = Vec::new();
        let mut ancestry = [0; 2];
        for family in 0..6 {
            let world = World::new(family, seed ^ ((family as u64 + 1) << 20));
            let data = observe(world, seed ^ ((family as u64 + 1) << 12), 96);
            for (index, (bank, policy)) in [
                (&mut learned, GrowthPolicy::Experience),
                (&mut random_bank, GrowthPolicy::Random),
            ]
            .into_iter()
            .enumerate()
            {
                let mut parent = Graph::birth(dna).unwrap();
                ancestry[index] += fit(&mut parent, &data, 8, policy).0;
                bank.push(Structure::from_bytes(&parent.structure().to_bytes()).unwrap());
            }
        }
        for kind in 0..9 {
            let world = World::new(kind, seed ^ (0xe712 + kind as u64));
            let train = observe(world, seed ^ (0xf911 + kind as u64), 48);
            let reserve = disjoint(world, seed ^ (0xe921 + kind as u64), &train, 128);
            let goals = goals(world, seed ^ (0x9812 + kind as u64));
            for n in [24, 48] {
                for policy in [
                    "affine",
                    "cold",
                    "random-bank",
                    "learned-bank",
                    "learned-plus-innovation",
                ] {
                    let mut child = Graph::birth(dna).unwrap();
                    assert_eq!(child.links().len(), 0);
                    let data = refs(&train[..n]);
                    let start = Instant::now();
                    let (receipt, ancestral) = match policy {
                        "affine" => (
                            child
                                .develop(&data, 0, GrowthPolicy::Frozen, 150_000_000, 4_000_000)
                                .unwrap(),
                            0,
                        ),
                        "cold" => (
                            child
                                .develop(
                                    &data,
                                    10,
                                    GrowthPolicy::Experience,
                                    150_000_000,
                                    4_000_000,
                                )
                                .unwrap(),
                            0,
                        ),
                        "random-bank" => (
                            child
                                .develop_repertoire(
                                    &data,
                                    10,
                                    &random_bank,
                                    0,
                                    150_000_000,
                                    4_000_000,
                                )
                                .unwrap(),
                            ancestry[1],
                        ),
                        "learned-bank" => (
                            child
                                .develop_repertoire(&data, 10, &learned, 0, 150_000_000, 4_000_000)
                                .unwrap(),
                            ancestry[0],
                        ),
                        _ => (
                            child
                                .develop_repertoire(&data, 10, &learned, 8, 150_000_000, 4_000_000)
                                .unwrap(),
                            ancestry[0],
                        ),
                    };
                    let fit_ns = start.elapsed().as_nanos();
                    let ckpt = child.checkpoint();
                    child = Graph::restore(&ckpt).unwrap();
                    assert_eq!(ckpt, child.checkpoint());
                    let test = score(&child, &reserve);
                    let control = if n == 48 {
                        act(world, &goals, Some(&child), false, seed)
                    } else {
                        serde_json::Value::Null
                    };
                    rows.push(serde_json::json!({"lineage":lineage,"kind":kind,"unseen_composition":kind>=6,"policy":policy,
                        "samples":n,"ancestor_work":ancestral,"fit_ns":fit_ns,"receipt":receipt,"checkpoint_bytes":ckpt.len(),
                        "structure":child.structure(),"test":test,"control":control,
                        "bank_bytes":if policy=="random-bank"{random_bank.iter().map(|s|s.to_bytes().len()).sum::<usize>()}else if policy.starts_with("learned"){learned.iter().map(|s|s.to_bytes().len()).sum::<usize>()}else{0}}));
                }
            }
        }
    }
    assert_eq!(rows.len(), 360);
    println!("AXON_REPERTOIRE {}", serde_json::to_string(&rows).unwrap());
}
