//! Compare sparse counterexample-guided discovery with the existing sweep.
//! Independent random truth tables, hidden support, 24/32-bit states.
use axon_uic::cognitive_hierarchy::{Action, Failure, discover_action, discover_action_adaptive};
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
struct Law {
    target: u8,
    inputs: Vec<u8>,
    table: u16,
}
fn apply(laws: &[Law], x: u32) -> u32 {
    laws.iter().fold(x, |y, r| {
        let k = r
            .inputs
            .iter()
            .enumerate()
            .fold(0, |v, (i, &j)| v | (((x >> j) & 1) << i));
        (y & !(1 << r.target)) | (((u32::from(r.table) >> k) & 1) << r.target)
    })
}
#[derive(Default)]
struct Stats {
    calls: usize,
    admitted: usize,
    perfect: usize,
    wrong: usize,
    refused: usize,
    ns: u128,
}
fn record(
    s: &mut Stats,
    result: Result<(Action, usize), Failure>,
    calls: usize,
    elapsed: u128,
    tests: &[(u32, u32)],
) {
    s.calls += calls;
    s.ns += elapsed;
    match result {
        Ok((a, n)) => {
            assert_eq!(n, calls);
            s.admitted += 1;
            let wrong = tests.iter().filter(|&&(x, y)| a.apply(x) != y).count();
            s.perfect += usize::from(wrong == 0);
            s.wrong += wrong;
        }
        Err(_) => s.refused += 1,
    }
}
fn main() {
    let mut rng = Rng(0x20261214ac71);
    for anchors_n in [32, 64, 128] {
        let (mut old, mut new) = (Stats::default(), Stats::default());
        for trial in 0..256 {
            let n = if trial % 2 == 0 { 24 } else { 32 };
            let mask = if n == 32 { u32::MAX } else { (1 << n) - 1 };
            let mut laws = Vec::new();
            let mut targets = 0u32;
            for j in 0..1 + trial % 4 {
                let mut t = rng.pick(n);
                while targets & (1 << t) != 0 {
                    t = rng.pick(n);
                }
                targets |= 1 << t;
                let arity = (trial + j) % 5;
                let mut inputs = Vec::new();
                while inputs.len() < arity {
                    let v = rng.pick(n) as u8;
                    if !inputs.contains(&v) {
                        inputs.push(v);
                    }
                }
                let table = rng.next() as u16;
                let table = if arity == 4 {
                    table
                } else {
                    table & ((1u16 << (1 << arity)) - 1)
                };
                laws.push(Law {
                    target: t as u8,
                    inputs,
                    table,
                });
            }
            let anchors: Vec<_> = (0..anchors_n).map(|_| rng.next() & mask).collect();
            let valid: Vec<_> = (0..128).map(|_| rng.next() & mask).collect();
            let tests: Vec<_> = (0..1024)
                .map(|_| {
                    let x = rng.next() & mask;
                    (x, apply(&laws, x))
                })
                .collect();
            let mut calls = 0;
            let t = Instant::now();
            let a = discover_action(n, &anchors, &valid, 10000, |x| {
                calls += 1;
                apply(&laws, x)
            });
            record(&mut old, a, calls, t.elapsed().as_nanos(), &tests);
            let mut calls = 0;
            let t = Instant::now();
            let a = discover_action_adaptive(n, &anchors, &valid, 10000, |x| {
                calls += 1;
                Ok(apply(&laws, x))
            });
            record(&mut new, a, calls, t.elapsed().as_nanos(), &tests);
        }
        for (name, s) in [("sweep", old), ("adaptive", new)] {
            println!(
                "{{\"anchors\":{anchors_n},\"method\":\"{name}\",\"laws\":256,\"queries\":{},\"admitted\":{},\"perfect\":{},\"wrong_predictions\":{},\"refused\":{},\"elapsed_ms\":{}}}",
                s.calls,
                s.admitted,
                s.perfect,
                s.wrong,
                s.refused,
                s.ns as f64 / 1e6
            );
        }
    }
}
