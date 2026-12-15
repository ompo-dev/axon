//! Bounded local transition learning, without a raw experience buffer.
//! Native parity at the concept/cue boundary, not the complete sensory pipeline.
use std::{error::Error, fs::File, io::Read, time::Instant};
const N: usize = 24;
const CUES: usize = 12;
const CELLS: usize = N * N * 4 * 2;
type Rule = [u8; 3];
type Tables = [Vec<Rule>; CUES];

struct Circuit {
    train: Box<[u8; CELLS]>,
    validation: Box<[u8; CELLS]>,
}
impl Circuit {
    fn new() -> Self {
        Self {
            train: Box::new([0; CELLS]),
            validation: Box::new([0; CELLS]),
        }
    }
    fn idx(t: usize, s: usize, k: usize, y: usize) -> usize {
        (((t * N + s) * 4 + k) * 2) + y
    }
    fn observe(&mut self, x: u32, y: u32, validation: bool) {
        let a = if validation {
            &mut self.validation
        } else {
            &mut self.train
        };
        if a.iter().any(|&v| v >= 250) {
            a.iter_mut().for_each(|v| *v /= 2);
        }
        for t in 0..N {
            let own = ((x >> t) & 1) as usize;
            let next = ((y >> t) & 1) as usize;
            for s in 0..N {
                let k = 2 * own + ((x >> s) & 1) as usize;
                a[Self::idx(t, s, k, next)] += 1;
            }
        }
    }
    fn consolidate(&self) -> Vec<Rule> {
        let mut rules = Vec::new();
        for t in 0..N {
            let identity = (0..4)
                .map(|k| u32::from(self.validation[Self::idx(t, 0, k, usize::from(k < 2))]))
                .sum::<u32>();
            let mut best = identity * 100;
            let mut chosen = None;
            for s in 0..N {
                let mut table = 0u8;
                let mut err = 0u32;
                for k in 0..4 {
                    let a = self.train[Self::idx(t, s, k, 0)];
                    let b = self.train[Self::idx(t, s, k, 1)];
                    let yes = if a == 0 && b == 0 { k >= 2 } else { b > a };
                    table |= u8::from(yes) << k;
                    err += u32::from(self.validation[Self::idx(t, s, k, usize::from(!yes))]);
                }
                let cost = match table {
                    0 | 15 | 3 => 1,
                    5 | 10 => 2,
                    _ => 3,
                };
                let score = err * 100 + 35 * cost;
                if score < best {
                    best = score;
                    chosen = Some([t as u8, s as u8, table]);
                }
            }
            if let Some(v) = chosen {
                rules.push(v);
            }
        }
        rules
    }
}
fn apply(x: u32, rules: &[Rule]) -> u32 {
    let mut out = x;
    for &[t, s, b] in rules {
        let k = 2 * ((x >> t) & 1) + ((x >> s) & 1);
        out = (out & !(1 << t)) | (((u32::from(b) >> k) & 1) << t);
    }
    out
}
fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
    if n > b.len() {
        return Err("truncated");
    }
    let (x, y) = b.split_at(n);
    *b = y;
    Ok(x)
}
fn integer(b: &mut &[u8]) -> Result<u32, &'static str> {
    Ok(u32::from_le_bytes(take(b, 4)?.try_into().unwrap()))
}
fn state(b: &mut &[u8]) -> Result<u32, &'static str> {
    let x = integer(b)?;
    if x >> N != 0 {
        return Err("invalid state");
    }
    Ok(x)
}
fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).ok_or("fixture path")?;
    let mut bytes = Vec::new();
    File::open(path)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("budget".into());
    }
    let mut b = bytes.as_slice();
    if take(&mut b, 8)? != b"AXRL0001" || integer(&mut b)? != 8 {
        return Err("header".into());
    }
    let (mut exact, mut parity, mut table_count, mut max_rules, mut train_ms, mut infer_ms) =
        (0, 0, 0, 0, 0., 0.);
    for _ in 0..8 {
        let mut bank: [Option<Circuit>; CUES] = std::array::from_fn(|_| None);
        if integer(&mut b)? != 1200 {
            return Err("training count".into());
        }
        let start = Instant::now();
        for _ in 0..1200 {
            let h = take(&mut b, 2)?;
            let (j, valid) = (h[0] as usize, h[1]);
            if j >= CUES || valid > 1 {
                return Err("cue".into());
            }
            let x = state(&mut b)?;
            let y = state(&mut b)?;
            bank[j]
                .get_or_insert_with(Circuit::new)
                .observe(x, y, valid == 1);
        }
        let tables: Tables =
            std::array::from_fn(|j| bank[j].as_ref().map_or_else(Vec::new, Circuit::consolidate));
        train_ms += start.elapsed().as_secs_f64() * 1000.;
        drop(bank);
        max_rules = max_rules.max(tables.iter().map(|v| v.len() * 3).sum::<usize>());
        for table in &tables {
            let n = take(&mut b, 1)?[0] as usize;
            if n > N || table.len() != n {
                return Err("rule count parity".into());
            }
            for rule in table {
                if take(&mut b, 3)? != rule {
                    return Err("rule parity".into());
                }
            }
            table_count += 1;
        }
        if integer(&mut b)? != 128 {
            return Err("test count".into());
        }
        for _ in 0..128 {
            let x = state(&mut b)?;
            let reference = state(&mut b)?;
            let target = state(&mut b)?;
            let seq = take(&mut b, 15)?;
            if seq.iter().any(|&j| j as usize >= CUES) {
                return Err("action sequence".into());
            }
            let start = Instant::now();
            let out = seq.iter().fold(x, |v, &j| apply(v, &tables[j as usize]));
            infer_ms += start.elapsed().as_secs_f64() * 1000.;
            parity += usize::from(out == reference);
            exact += usize::from(out == target);
        }
    }
    if !b.is_empty() || parity != 1024 {
        return Err("prediction parity".into());
    }
    // Counter decay must keep every update bounded, even across a long stream.
    let mut c = Circuit::new();
    for _ in 0..10000 {
        c.observe(1, 1, false);
    }
    assert!(c.train.iter().all(|&v| v <= 250));
    println!(
        "{{\"worlds\":8,\"table_parity\":{table_count},\"prediction_parity\":{parity},\"exact\":{exact},\"max_rule_bytes\":{max_rules},\"max_counter_bytes\":{},\"training_ms\":{train_ms},\"inference_ms\":{infer_ms},\"decay_contract\":true}}",
        CUES * CELLS * 2
    );
    Ok(())
}
