//! Prospective native benchmark: discover local laws, grow causal closures,
//! plan, reuse skills, restore, and revise under a new cross-component law.
use axon_uic::cognitive_hierarchy::{Failure, Hierarchy, SkillBook, discover_action};
use std::time::Instant;
use std::{
    cmp::Reverse,
    collections::{BinaryHeap, HashMap},
};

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
type Law = [u8; 5];
fn hidden(x: u32, law: Law) -> u32 {
    let [t, a, b, c, op] = law;
    let bit = |j: u8| x & (1u32 << j) != 0;
    let condition = match op {
        0 => true,
        1 => bit(a),
        2 => bit(a) && bit(b),
        3 => bit(a) && bit(b) && bit(c),
        4 => bit(a) ^ bit(b),
        _ => false,
    };
    x ^ (u32::from(condition) << t)
}
fn mask(n: usize) -> u32 {
    if n == 32 { u32::MAX } else { (1 << n) - 1 }
}
fn discover(n: usize, laws: &[Law], rng: &mut Rng) -> (Hierarchy, usize) {
    let anchors: Vec<_> = (0..64).map(|_| rng.next() & mask(n)).collect();
    let validation: Vec<_> = (0..128).map(|_| rng.next() & mask(n)).collect();
    let mut actions = Vec::new();
    let mut work = 0;
    for &law in laws {
        let (a, c) = discover_action(n, &anchors, &validation, 4000, |x| hidden(x, law))
            .expect("validated causal law");
        actions.push(a);
        work += c;
    }
    (Hierarchy::new(n, actions).unwrap(), work)
}
fn actual(start: u32, steps: impl Iterator<Item = u8>, laws: &[Law]) -> u32 {
    steps.fold(start, |x, j| hidden(x, laws[j as usize]))
}

// Stronger non-factored control. The benchmark's actions write at most one
// bit, so Hamming distance is admissible. Same transition budget as BFS.
fn astar(
    model: &Hierarchy,
    start: u32,
    goal: u32,
    actions: usize,
    limit: usize,
) -> (Option<Vec<u8>>, usize) {
    let h = |x: u32| (x ^ goal).count_ones() as usize;
    let mut heap = BinaryHeap::from([Reverse((h(start), h(start), 0usize, start))]);
    let mut nodes = HashMap::from([(start, (0usize, start, 0u8))]);
    let mut work = 0;
    while let Some(Reverse((_, _, g, x))) = heap.pop() {
        if nodes[&x].0 != g {
            continue;
        }
        if x == goal {
            let mut path = Vec::new();
            let mut v = x;
            while v != start {
                let (_, p, a) = nodes[&v];
                path.push(a);
                v = p;
            }
            path.reverse();
            return (Some(path), work);
        }
        for j in 0..actions {
            if work >= limit {
                return (None, work);
            }
            work += 1;
            let y = model.predict(x, j as u8).unwrap();
            if nodes.get(&y).is_some_and(|v| v.0 <= g + 1) {
                continue;
            }
            nodes.insert(y, (g + 1, x, j as u8));
            heap.push(Reverse((g + 1 + h(y), h(y), g + 1, y)));
        }
    }
    (None, work)
}

fn main() {
    let mut rng = Rng(0x20261214d00d);
    let start = Instant::now();
    let (
        mut tasks,
        mut flat_ok,
        mut hierarchy_ok,
        mut reused_ok,
        mut flat_budget,
        mut hier_work,
        mut reuse_work,
        mut flat_work,
        mut hits,
        mut book_bytes,
        mut max_checkpoint,
        mut queries,
        mut changed_ok,
        mut parity,
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    let (mut guided_correct, mut guided_work, mut guided_budget) = (0, 0, 0);
    for world in 0..16 {
        let n = if world < 8 { 24 } else { 32 };
        let mut permutation: Vec<_> = (0..n as u8).collect();
        for j in (1..n).rev() {
            let k = rng.pick(j + 1);
            permutation.swap(j, k);
        }
        let mut laws = Vec::new();
        for group in permutation.as_chunks::<4>().0 {
            let [a, b, c, d] = [group[0], group[1], group[2], group[3]];
            laws.extend([
                [a, a, a, a, 0],
                [b, a, a, a, 1],
                [c, a, b, b, 2],
                [d, a, b, c, if world % 2 == 0 { 3 } else { 4 }],
            ]);
        }
        let (model, work) = discover(n, &laws, &mut rng);
        queries += work;
        assert_eq!(model.components().len(), n / 4);
        let checkpoint = model.checkpoint();
        max_checkpoint = max_checkpoint.max(checkpoint.len());
        let restored = Hierarchy::restore(&checkpoint).unwrap();
        assert_eq!(model.components(), restored.components());
        for _ in 0..512 {
            let x = rng.next() & mask(n);
            let j = rng.pick(laws.len());
            assert_eq!(restored.predict(x, j as u8).unwrap(), hidden(x, laws[j]));
            parity += 1;
        }
        let mut book = SkillBook::new(&restored, 32768).unwrap();
        // Acquire local skills from independent reachable tasks; then evaluate
        // unseen global combinations, not identical start/goal pairs by design.
        for _ in 0..128 {
            let x = rng.next() & mask(n);
            let mut goal = x;
            for _ in 0..48 {
                goal = hidden(goal, laws[rng.pick(laws.len())]);
            }
            let p = book.plan(x, goal, 4096).unwrap();
            assert_eq!(actual(x, p.steps(), &laws), goal);
        }
        let before_hits = book.hits();
        for _ in 0..64 {
            let x = rng.next() & mask(n);
            let mut goal = x;
            for _ in 0..96 {
                goal = hidden(goal, laws[rng.pick(laws.len())]);
            }
            tasks += 1;
            let (guided, work) = astar(&restored, x, goal, laws.len(), 4096);
            guided_work += work;
            if let Some(p) = guided {
                guided_correct += usize::from(actual(x, p.into_iter(), &laws) == goal);
            } else {
                guided_budget += usize::from(work == 4096);
            }
            match restored.plan(x, goal, 4096, false) {
                Ok(p) => {
                    flat_ok += usize::from(actual(x, p.steps(), &laws) == goal);
                    flat_work += p.expansions;
                }
                Err(Failure::Budget) => {
                    flat_budget += 1;
                    flat_work += 4096;
                }
                Err(e) => panic!("flat {e:?}"),
            }
            let p = restored.plan(x, goal, 4096, true).unwrap();
            hierarchy_ok += usize::from(actual(x, p.steps(), &laws) == goal);
            hier_work += p.expansions;
            let p = book.plan(x, goal, 4096).unwrap();
            reused_ok += usize::from(actual(x, p.steps(), &laws) == goal);
            reuse_work += p.expansions;
        }
        hits += book.hits() - before_hits;
        book_bytes += book.bytes();
        drop(book);
        // Change one primitive so it reads a previously independent region.
        // Reacquire only that law, derive a new partition, never reuse stale skills.
        let mut changed = laws.clone();
        changed[0] = [permutation[0], permutation[4], 0, 0, 1];
        let anchors: Vec<_> = (0..64).map(|_| rng.next() & mask(n)).collect();
        let validation: Vec<_> = (0..128).map(|_| rng.next() & mask(n)).collect();
        let (new_action, _) =
            discover_action(n, &anchors, &validation, 4000, |x| hidden(x, changed[0])).unwrap();
        let revised = restored.revise(0, new_action).unwrap();
        assert_eq!(revised.components().len(), n / 4 - 1);
        for _ in 0..32 {
            let x = rng.next() & mask(n);
            let mut goal = x;
            for _ in 0..48 {
                goal = hidden(goal, changed[rng.pick(changed.len())]);
            }
            let p = revised.plan(x, goal, 16384, true).unwrap();
            changed_ok += usize::from(actual(x, p.steps(), &changed) == goal);
        }
    }
    println!(
        "{{\"worlds\":16,\"tasks\":{tasks},\"flat_correct\":{flat_ok},\"flat_budget\":{flat_budget},\"hierarchy_correct\":{hierarchy_ok},\"reused_correct\":{reused_ok},\"flat_expansions\":{flat_work},\"hierarchy_expansions\":{hier_work},\"reused_expansions\":{reuse_work},\"skill_hits\":{hits},\"mean_skill_payload_bytes\":{},\"max_checkpoint_bytes\":{max_checkpoint},\"discovery_observations\":{queries},\"prediction_parity\":{parity},\"revision_correct\":{changed_ok},\"revision_tasks\":512,\"elapsed_ms\":{}}}",
        book_bytes as f64 / 16.,
        start.elapsed().as_secs_f64() * 1000.
    );
    println!(
        "{{\"event\":\"guided_control\",\"tasks\":{tasks},\"correct\":{guided_correct},\"expansions\":{guided_work},\"budget\":{guided_budget}}}"
    );
}
