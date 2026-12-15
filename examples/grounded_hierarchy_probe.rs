//! End-to-end sensory acquisition, binding, discovered laws and causal planning.
//! Synthetic simulator supplies resettable interventions, not entity IDs.
use axon_uic::cognitive_grounding::{Concepts, GroundedPlanner, Grounding};
use axon_uic::cognitive_sensory::{Bits, and, or};
use std::time::Instant;
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }
    fn pick(&mut self, n: usize) -> usize {
        self.next() as usize % n
    }
}
const N: usize = 24;
const MASK: u32 = (1 << N) - 1;
fn scene(state: u32, patterns: &[Bits]) -> Bits {
    patterns
        .iter()
        .enumerate()
        .filter(|(i, _)| state & (1 << i) != 0)
        .fold([0; 3], |v, (_, p)| or(v, *p))
}
fn patterns(rng: &mut Rng, overlap: bool) -> Vec<Bits> {
    let mut channels: Vec<_> = (0..192).collect();
    for i in (1..192).rev() {
        let j = rng.pick(i + 1);
        channels.swap(i, j);
    }
    let mut out = Vec::new();
    for i in 0..N {
        let mut v = [0; 3];
        if overlap {
            while v.iter().map(|x: &u64| x.count_ones()).sum::<u32>() < 8 {
                let j = rng.pick(192);
                v[j / 64] |= 1 << (j % 64);
            }
        } else {
            for &j in &channels[i * 8..i * 8 + 8] {
                v[j / 64] |= 1 << (j % 64);
            }
        }
        out.push(v);
    }
    out
}
fn state(rng: &mut Rng, n: usize) -> u32 {
    let mut x = 0u32;
    while x.count_ones() < n as u32 {
        x |= 1u32 << rng.pick(N);
    }
    x
}
fn learn(p: &[Bits], rng: &mut Rng) -> Option<Concepts> {
    let events = (0..384).map(|_| {
        let n = rng.pick(3);
        let x = state(rng, n);
        let y = x ^ (1 << rng.pick(N));
        (scene(x, p), scene(y, p))
    });
    Concepts::learn(events).ok()
}
fn law(x: u32, a: usize) -> u32 {
    let base = a / 4 * 4;
    let cond = match a % 4 {
        0 => true,
        1 => x & (1 << base) != 0,
        2 => x & (3 << base) == 3 << base,
        _ => x & (7 << base) == 7 << base,
    };
    x ^ (u32::from(cond) << a)
}
// The simulator accepts sensory configurations as reset requests. It uses its
// private physical sensor model to interpret them; no identity is returned.
fn prepare(raw: Bits, p: &[Bits]) -> u32 {
    p.iter()
        .enumerate()
        .fold(0, |x, (j, b)| x | (u32::from(and(raw, *b) == *b) << j))
}
fn main() {
    let paired = std::env::args().any(|v| v == "--paired");
    let mut rng = Rng(0xdec141234);
    let start = Instant::now();
    for overlap in [false, true] {
        let (
            mut bound,
            mut discovered,
            mut correct,
            mut refused,
            mut wrong,
            mut bytes,
            mut queries,
            mut prediction_correct,
        ) = (0, 0, 0, 0, 0, 0, 0, 0);
        for _ in 0..8 {
            let a = patterns(&mut rng, overlap);
            let b = patterns(&mut rng, overlap);
            let Some(first) = learn(&a, &mut rng) else {
                refused += 64;
                continue;
            };
            let Some(second) = learn(&b, &mut rng) else {
                refused += 64;
                continue;
            };
            if first.len() != N || second.len() != N {
                refused += 64;
                continue;
            }
            let pairs = (0..384).map(|_| {
                let n = 3 + rng.pick(2);
                let x = state(&mut rng, n);
                (scene(x, &a), scene(x, &b))
            });
            let Ok(g) = Grounding::learn(first, second, pairs) else {
                refused += 64;
                continue;
            };
            bound += 1;
            let anchors: Vec<_> = (0..64).map(|_| rng.next() & MASK).collect();
            let valid: Vec<_> = (0..128).map(|_| rng.next() & MASK).collect();
            let result = if paired {
                GroundedPlanner::learn_paired(g, N, &anchors, &valid, 4000, |j, raw| {
                    let physical = prepare(raw.0, &a) & prepare(raw.1, &b);
                    let y = law(physical, j as usize);
                    Ok((scene(y, &a), scene(y, &b)))
                })
            } else {
                GroundedPlanner::learn(g, N, &anchors, &valid, 4000, |j, raw| {
                    let physical = prepare(raw, &a);
                    Ok(scene(law(physical, j as usize), &a))
                })
            };
            let Ok((planner, c)) = result else {
                refused += 64;
                continue;
            };
            queries += c;
            let model = planner.model();
            let g = planner.grounding();
            discovered += 1;
            bytes += g.logical_bytes() + model.checkpoint().len();
            for _ in 0..128 {
                let x = rng.next() & MASK;
                let j = rng.pick(N);
                let phys = if paired {
                    prepare(g.first().render(x), &a) & prepare(g.express(x), &b)
                } else {
                    prepare(g.first().render(x), &a)
                };
                let pred = model.predict(x, j as u8).unwrap();
                prediction_correct +=
                    usize::from(g.first().render(pred) == scene(law(phys, j), &a));
            }
            for _ in 0..64 {
                let n = 1 + rng.pick(8);
                let x = state(&mut rng, n);
                let mut target = x;
                for _ in 0..32 {
                    target = law(target, rng.pick(N));
                }
                let initial = scene(x, &a);
                let goal = scene(target, &b);
                let plan = if paired {
                    planner.plan_paired((initial, scene(x, &b)), (scene(target, &a), goal), 4096)
                } else {
                    planner.plan(initial, goal, 4096)
                };
                match plan {
                    Ok(plan) => {
                        let actual = plan.steps().fold(x, |v, j| law(v, j as usize));
                        if scene(actual, &b) == goal
                            && (!paired || scene(actual, &a) == scene(target, &a))
                        {
                            correct += 1
                        } else {
                            wrong += 1
                        }
                    }
                    Err(_) => refused += 1,
                }
            }
        }
        println!(
            "{{\"paired\":{paired},\"overlap\":{overlap},\"worlds\":8,\"bound_worlds\":{bound},\"admitted_worlds\":{discovered},\"tasks\":512,\"correct\":{correct},\"refused\":{refused},\"wrong\":{wrong},\"mean_model_payload_bytes\":{},\"successful_discovery_observations\":{queries},\"prediction_correct\":{prediction_correct},\"prediction_total\":{},\"elapsed_ms\":{}}}",
            if discovered == 0 {
                0.
            } else {
                bytes as f64 / discovered as f64
            },
            discovered * 128,
            start.elapsed().as_secs_f64() * 1000.
        );
        assert_eq!(correct + refused + wrong, 512);
    }
}
