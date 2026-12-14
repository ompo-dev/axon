//! Character-stream sensory traces; no lexicon, language-token IDs or generator.
//! Standalone Rust/std only. Learns local salience from observed frequencies.
use std::{
    error::Error,
    fs,
    io::{self, Read, Write},
    path::Path,
    time::Instant,
};

const DIMENSIONS: [usize; 6] = [128, 256, 512, 1024, 2048, 4096];
const MAX_TEXT: usize = 16384;

#[derive(Clone)]
struct Observation {
    original: String,
    alternate: String,
    answer: String,
}
fn take<'a>(data: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
    if n > data.len() {
        return Err("truncated data");
    }
    let (x, rest) = data.split_at(n);
    *data = rest;
    Ok(x)
}
fn integer(data: &mut &[u8]) -> Result<usize, &'static str> {
    Ok(u32::from_le_bytes(take(data, 4)?.try_into().unwrap()) as usize)
}
fn string(data: &mut &[u8]) -> Result<String, Box<dyn Error>> {
    let n = integer(data)?;
    if n == 0 || n > MAX_TEXT {
        return Err("text budget".into());
    }
    Ok(String::from_utf8(take(data, n)?.to_vec())?)
}
fn load(path: &Path) -> Result<Vec<Vec<Observation>>, Box<dyn Error>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(16 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 16 * 1024 * 1024 {
        return Err("fixture budget".into());
    }
    let mut data = bytes.as_slice();
    if take(&mut data, 8)? != b"AXSM0001" {
        return Err("fixture magic".into());
    }
    let mut groups = Vec::new();
    for _ in 0..3 {
        let n = integer(&mut data)?;
        if n == 0 || n > 5000 {
            return Err("row budget".into());
        }
        let mut rows = Vec::with_capacity(n);
        for _ in 0..n {
            rows.push(Observation {
                original: string(&mut data)?,
                alternate: string(&mut data)?,
                answer: string(&mut data)?,
            });
        }
        groups.push(rows);
    }
    if !data.is_empty() {
        return Err("trailing bytes".into());
    }
    Ok(groups)
}

// Four parallel traces with distinct receptive fields, updated one character
// at a time. Spaces remain observations. No word splitting or learned vocabulary.
fn sensation(text: &str, dim: usize) -> Vec<u8> {
    let mut out = vec![0u8; dim];
    let mut ring = [0u32; 5];
    let mut count = 0usize;
    let mut space = true;
    for c in text.chars().flat_map(char::to_lowercase) {
        let c = if c.is_alphanumeric() {
            space = false;
            c
        } else if !space {
            space = true;
            ' '
        } else {
            continue;
        };
        ring[count % 5] = c as u32;
        count += 1;
        for n in 2..=5.min(count) {
            let mut h = 0xcbf29ce484222325u64 ^ (n as u64);
            for j in count - n..count {
                h = (h ^ u64::from(ring[j % 5])).wrapping_mul(0x100000001b3);
            }
            // Mix high bits before masking to avoid low-bit FNV correlations.
            h ^= h >> 33;
            h = h.wrapping_mul(0xff51afd7ed558ccd);
            h ^= h >> 33;
            let k = h as usize & (dim - 1);
            out[k] = out[k].saturating_add(1).min(3);
        }
    }
    out
}

struct Tissue {
    weights: Vec<u8>,
}
impl Tissue {
    fn learn(rows: &[Observation], dim: usize, adaptive: bool) -> Self {
        let mut df = vec![0u32; dim];
        let mut n = 0u32;
        for r in rows {
            for s in [&r.original, &r.alternate] {
                for (i, v) in sensation(s, dim).iter().enumerate() {
                    df[i] += u32::from(*v > 0);
                }
                n += 1;
            }
        }
        let weights = df
            .into_iter()
            .map(|v| {
                if adaptive {
                    ((1. + ((1. + n as f64) / (1. + v as f64)).ln()) * 16.)
                        .round()
                        .clamp(1., 85.) as u8
                } else {
                    16
                }
            })
            .collect();
        Self { weights }
    }
    fn perceive(&self, text: &str) -> Trace {
        let values: Vec<u8> = sensation(text, self.weights.len())
            .iter()
            .zip(&self.weights)
            .map(|(a, b)| a * b)
            .collect();
        Trace::new(values)
    }
}
struct Trace {
    values: Vec<u8>,
    inv_norm: f64,
}
impl Trace {
    fn new(values: Vec<u8>) -> Self {
        let norm = values
            .iter()
            .map(|v| u64::from(*v) * u64::from(*v))
            .sum::<u64>();
        Self {
            values,
            inv_norm: if norm == 0 {
                0.
            } else {
                1. / (norm as f64).sqrt()
            },
        }
    }
    fn similarity(&self, b: &Self) -> f64 {
        let dot = self
            .values
            .iter()
            .zip(&b.values)
            .map(|(a, b)| u64::from(*a) * u64::from(*b))
            .sum::<u64>();
        dot as f64 * self.inv_norm * b.inv_norm
    }
}
fn score(t: &Tissue, rows: &[Observation]) -> Vec<Vec<f64>> {
    let bank: Vec<_> = rows.iter().map(|r| t.perceive(&r.original)).collect();
    rows.iter()
        .map(|r| {
            let q = t.perceive(&r.alternate);
            bank.iter().map(|b| q.similarity(b)).collect()
        })
        .collect()
}
fn ranked(s: &[f64], exclude: Option<usize>) -> (usize, f64, f64) {
    let (mut j, mut first, mut second) = (0, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for (i, &v) in s.iter().enumerate() {
        if Some(i) == exclude {
            continue;
        }
        if v > first {
            second = first;
            first = v;
            j = i;
        } else if v > second {
            second = v;
        }
    }
    (j, first, first - second)
}
fn top1(s: &[Vec<f64>]) -> usize {
    s.iter()
        .enumerate()
        .filter(|(i, v)| ranked(v, None).0 == *i)
        .count()
}
fn selective(s: &[Vec<f64>], threshold: f64, margin: f64) -> (usize, usize, usize) {
    let (mut accepted, mut correct, mut missing) = (0, 0, 0);
    for (i, row) in s.iter().enumerate() {
        let (j, v, m) = ranked(row, None);
        if v >= threshold && m >= margin {
            accepted += 1;
            correct += usize::from(i == j);
        }
        let (_, v, m) = ranked(row, Some(i));
        missing += usize::from(v >= threshold && m >= margin);
    }
    (accepted, correct, missing)
}
fn calibrate(s: &[Vec<f64>]) -> (f64, f64) {
    let mut best = (0usize, usize::MAX, usize::MAX, 0., 0.);
    // Precompute maxima; thresholds only see validation, not test.
    let stats: Vec<_> = s
        .iter()
        .enumerate()
        .map(|(i, row)| (i, ranked(row, None), ranked(row, Some(i))))
        .collect();
    for t in 0..=100 {
        for m in 0..=30 {
            let threshold = t as f64 / 100.;
            let margin = m as f64 / 100.;
            let (mut ok, mut bad, mut absent) = (0, 0, 0);
            for &(i, (j, v, gap), (_, v2, gap2)) in &stats {
                if v >= threshold && gap >= margin {
                    if i == j { ok += 1 } else { bad += 1 }
                }
                absent += usize::from(v2 >= threshold && gap2 >= margin);
            }
            if bad <= 1
                && absent <= s.len() / 20
                && (ok > best.0
                    || (ok == best.0 && (absent < best.1 || (absent == best.1 && bad < best.2))))
            {
                best = (ok, absent, bad, threshold, margin);
            }
        }
    }
    (best.3, best.4)
}

#[derive(Clone, Copy)]
struct Config {
    dim: usize,
    planes: usize,
    threshold: f64,
    margin: f64,
}
struct Packed {
    bits: Vec<u64>,
    inv_norm: f64,
}
impl Packed {
    fn new(text: &str, cfg: Config) -> Self {
        let counts = sensation(text, cfg.dim);
        let words = cfg.dim / 64;
        let mut bits = vec![0u64; words * cfg.planes];
        let mut norm = 0u64;
        for (i, v) in counts.into_iter().enumerate() {
            let v = if cfg.planes == 1 { u8::from(v > 0) } else { v };
            norm += u64::from(v) * u64::from(v);
            for p in 0..cfg.planes {
                if v & (1 << p) != 0 {
                    bits[p * words + i / 64] |= 1u64 << (i % 64);
                }
            }
        }
        Self {
            bits,
            inv_norm: if norm == 0 {
                0.
            } else {
                1. / (norm as f64).sqrt()
            },
        }
    }
    fn similarity(&self, other: &Self, cfg: Config) -> f64 {
        let words = cfg.dim / 64;
        let mut dot = 0u64;
        for p in 0..cfg.planes {
            for q in 0..cfg.planes {
                let n = self.bits[p * words..(p + 1) * words]
                    .iter()
                    .zip(&other.bits[q * words..(q + 1) * words])
                    .map(|(a, b)| u64::from((a & b).count_ones()))
                    .sum::<u64>();
                dot += n << (p + q);
            }
        }
        dot as f64 * self.inv_norm * other.inv_norm
    }
}
fn packed_scores(rows: &[Observation], cfg: Config) -> Vec<Vec<f64>> {
    let bank: Vec<_> = rows.iter().map(|r| Packed::new(&r.original, cfg)).collect();
    rows.iter()
        .map(|r| {
            let q = Packed::new(&r.alternate, cfg);
            bank.iter().map(|b| q.similarity(b, cfg)).collect()
        })
        .collect()
}
fn packed_experiment(groups: &[Vec<Observation>], output: &Path) -> Result<(), Box<dyn Error>> {
    let val = &groups[1];
    let test = &groups[2];
    let mut candidates = Vec::new();
    for dim in [512, 1024, 2048, 4096, 8192, 16384] {
        for planes in [1, 2] {
            let mut cfg = Config {
                dim,
                planes,
                threshold: 0.,
                margin: 0.,
            };
            let v = packed_scores(val, cfg);
            (cfg.threshold, cfg.margin) = calibrate(&v);
            let (accepted, correct, missing) = selective(&v, cfg.threshold, cfg.margin);
            let bytes = dim * planes / 8;
            println!(
                "{{\"event\":\"packed_candidate\",\"dim\":{dim},\"planes\":{planes},\"bytes_per_trace\":{bytes},\"top1\":{},\"accepted\":{accepted},\"correct\":{correct},\"missing\":{missing}}}",
                top1(&v)
            );
            candidates.push((correct, top1(&v), bytes, cfg));
        }
    }
    let best = candidates.iter().map(|v| v.0).max().unwrap();
    let cfg = candidates
        .iter()
        .filter(|v| v.0 + 2 >= best)
        .min_by_key(|v| (v.2, std::cmp::Reverse(v.0), std::cmp::Reverse(v.1)))
        .unwrap()
        .3;
    let s = packed_scores(test, cfg);
    let (accepted, correct, missing) = selective(&s, cfg.threshold, cfg.margin);
    let trace_bytes = test.len() * (cfg.dim * cfg.planes / 8 + 8);
    println!(
        "{{\"event\":\"packed_test\",\"n\":{},\"dim\":{},\"planes\":{},\"top1\":{},\"accepted\":{accepted},\"correct\":{correct},\"missing\":{missing},\"trace_bytes\":{trace_bytes},\"threshold\":{},\"margin\":{}}}",
        test.len(),
        cfg.dim,
        cfg.planes,
        top1(&s),
        cfg.threshold,
        cfg.margin
    );
    // Check exact packed/dense dot equivalence for two-bit uniform traces.
    let check = Config {
        dim: 4096,
        planes: 2,
        threshold: 0.,
        margin: 0.,
    };
    let dense = Tissue {
        weights: vec![16; 4096],
    };
    let mut delta = 0_f64;
    for r in test {
        delta = delta.max(
            (Packed::new(&r.original, check).similarity(&Packed::new(&r.alternate, check), check)
                - dense
                    .perceive(&r.original)
                    .similarity(&dense.perceive(&r.alternate)))
            .abs(),
        );
    }
    assert!(delta < 1e-12);
    let bank: Vec<_> = test.iter().map(|r| Packed::new(&r.original, cfg)).collect();
    let mut times = Vec::new();
    for r in test {
        let now = Instant::now();
        let q = Packed::new(&r.alternate, cfg);
        let row: Vec<_> = bank.iter().map(|b| q.similarity(b, cfg)).collect();
        std::hint::black_box(ranked(&row, None));
        times.push(now.elapsed().as_secs_f64() * 1000.);
    }
    times.sort_by(f64::total_cmp);
    println!(
        "{{\"event\":\"packed_latency\",\"median_ms\":{},\"p95_ms\":{},\"dense_delta\":{delta}}}",
        times[times.len() / 2],
        times[times.len() * 95 / 100]
    );
    let mut f = fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(output)?;
    f.write_all(b"AXPK0001")?;
    f.write_all(&(cfg.dim as u32).to_le_bytes())?;
    f.write_all(&(cfg.planes as u32).to_le_bytes())?;
    f.write_all(&cfg.threshold.to_le_bytes())?;
    f.write_all(&cfg.margin.to_le_bytes())?;
    f.write_all(&(test.len() as u32).to_le_bytes())?;
    for r in test {
        for v in [&r.original, &r.answer] {
            f.write_all(&(v.len() as u32).to_le_bytes())?;
            f.write_all(v.as_bytes())?;
        }
    }
    f.sync_all()?;
    println!("{{\"event\":\"saved\",\"bytes\":{}}}", f.metadata()?.len());
    Ok(())
}
// Each local channel keeps a quantized reliability derived from paired
// experiences. No vocabulary, gradient graph, or next-character objective.
struct Plastic {
    cfg: Config,
    masks: Vec<u64>,
    gain: [u64; 4],
}
impl Plastic {
    fn learn(rows: &[Observation], dim: usize, kind: usize, steep: bool) -> Self {
        let mut a = vec![0u32; dim];
        let mut b = a.clone();
        let mut c = a.clone();
        for r in rows {
            let x = sensation(&r.original, dim);
            let y = sensation(&r.alternate, dim);
            for j in 0..dim {
                a[j] += u32::from(x[j] > 0);
                b[j] += u32::from(y[j] > 0);
                c[j] += u32::from(x[j] > 0 && y[j] > 0);
            }
        }
        let n = rows.len() as f64;
        let mut ranks: Vec<_> = (0..dim)
            .map(|j| {
                let p = (a[j] as f64 + b[j] as f64 + 2.) / (2. * n + 2.);
                let agree = (c[j] as f64 + 1.) / (n + 2.);
                let score = match kind {
                    0 => -p.ln(),
                    1 => (agree - p * p) / (p * (1. - p)).max(0.001),
                    _ => ((agree + 0.001) / (p * p + 0.001)).ln(),
                };
                (j, score)
            })
            .collect();
        ranks.sort_by(|x, y| x.1.total_cmp(&y.1).then(x.0.cmp(&y.0)));
        let words = dim / 64;
        let mut masks = vec![0u64; words * 4];
        for (i, (j, _)) in ranks.into_iter().enumerate() {
            masks[(i * 4 / dim) * words + j / 64] |= 1u64 << (j % 64);
        }
        Self {
            cfg: Config {
                dim,
                planes: 1,
                threshold: 0.,
                margin: 0.,
            },
            masks,
            gain: if steep { [1, 2, 4, 8] } else { [2, 3, 4, 5] },
        }
    }
    fn dot(&self, a: &Packed, b: &Packed) -> u64 {
        let words = self.cfg.dim / 64;
        let mut sum = 0;
        for p in 0..4 {
            sum += self.gain[p]
                * a.bits
                    .iter()
                    .zip(&b.bits)
                    .zip(&self.masks[p * words..(p + 1) * words])
                    .map(|((x, y), m)| u64::from((x & y & m).count_ones()))
                    .sum::<u64>();
        }
        sum
    }
    fn perceive(&self, text: &str) -> Packed {
        let mut p = Packed::new(text, self.cfg);
        let n = self.dot(&p, &p);
        p.inv_norm = if n == 0 { 0. } else { 1. / (n as f64).sqrt() };
        p
    }
    fn score(&self, rows: &[Observation]) -> Vec<Vec<f64>> {
        let bank: Vec<_> = rows.iter().map(|r| self.perceive(&r.original)).collect();
        rows.iter()
            .map(|r| {
                let q = self.perceive(&r.alternate);
                bank.iter()
                    .map(|b| self.dot(&q, b) as f64 * q.inv_norm * b.inv_norm)
                    .collect()
            })
            .collect()
    }
}
fn plastic_experiment(groups: &[Vec<Observation>]) {
    let (train, val, test) = (&groups[0], &groups[1], &groups[2]);
    let mut results = Vec::new();
    for dim in [512, 1024, 2048, 4096] {
        for kind in 0..3 {
            for steep in [false, true] {
                let m = Plastic::learn(train, dim, kind, steep);
                let v = m.score(val);
                let (t, g) = calibrate(&v);
                let (a, c, missing) = selective(&v, t, g);
                println!(
                    "{{\"event\":\"plastic_candidate\",\"dim\":{dim},\"kind\":{kind},\"steep\":{steep},\"top1\":{},\"accepted\":{a},\"correct\":{c},\"missing\":{missing}}}",
                    top1(&v)
                );
                results.push((c, missing, dim, kind, steep, t, g));
            }
        }
    }
    let &(_, _, dim, kind, steep, t, g) = results
        .iter()
        .min_by_key(|v| (std::cmp::Reverse(v.0), v.1, v.2))
        .unwrap();
    let m = Plastic::learn(train, dim, kind, steep);
    let s = m.score(test);
    let (a, c, missing) = selective(&s, t, g);
    println!(
        "{{\"event\":\"plastic_test\",\"dim\":{dim},\"kind\":{kind},\"steep\":{steep},\"top1\":{},\"accepted\":{a},\"correct\":{c},\"missing\":{missing},\"learned_bytes\":{},\"trace_bytes\":{},\"threshold\":{t},\"margin\":{g}}}",
        top1(&s),
        m.masks.len() * 8,
        test.len() * (dim / 8 + 8)
    );
}
fn serve(path: &Path) -> Result<(), Box<dyn Error>> {
    let mut bytes = Vec::new();
    fs::File::open(path)?
        .take(8 * 1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 8 * 1024 * 1024 {
        return Err("bank size".into());
    }
    let mut data = bytes.as_slice();
    if take(&mut data, 8)? != b"AXPK0001" {
        return Err("bank magic".into());
    }
    let dim = integer(&mut data)?;
    let planes = integer(&mut data)?;
    let threshold = f64::from_le_bytes(take(&mut data, 8)?.try_into().unwrap());
    let margin = f64::from_le_bytes(take(&mut data, 8)?.try_into().unwrap());
    let cfg = Config {
        dim,
        planes,
        threshold,
        margin,
    };
    let n = integer(&mut data)?;
    if !(512..=16384).contains(&dim)
        || !dim.is_power_of_two()
        || !(1..=2).contains(&planes)
        || !(0. ..=1.).contains(&threshold)
        || !(0. ..=1.).contains(&margin)
        || n > 4096
    {
        return Err("bank config".into());
    }
    let mut bank = Vec::new();
    for _ in 0..n {
        let q = string(&mut data)?;
        let a = string(&mut data)?;
        bank.push((Packed::new(&q, cfg), a));
    }
    if !data.is_empty() {
        return Err("trailing data".into());
    }
    drop(bytes);
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        line.clear();
        if stdin.read_line(&mut line)? == 0 {
            break;
        }
        let text = line.trim();
        if text == "/exit" {
            break;
        }
        if text.len() > 2048 || text.is_empty() || bank.is_empty() {
            println!("ABSTAIN");
            continue;
        }
        let now = Instant::now();
        let q = Packed::new(text, cfg);
        let scores: Vec<_> = bank.iter().map(|(b, _)| q.similarity(b, cfg)).collect();
        let (j, v, gap) = ranked(&scores, None);
        if v >= cfg.threshold && gap >= cfg.margin {
            println!(
                "RECALLED\t{j}\t{:.6}\t{}",
                now.elapsed().as_secs_f64() * 1000.,
                bank[j].1.replace(['\r', '\n', '\t'], " ")
            );
        } else {
            println!("ABSTAIN");
        }
        io::stdout().flush()?;
    }
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() < 2 {
        return Err("fixture path required".into());
    }
    if args.get(1).is_some_and(|v| v == "--serve") {
        return serve(Path::new(args.get(2).ok_or("bank path")?));
    }
    let groups = load(Path::new(&args[1]))?;
    if args.get(2).is_some_and(|v| v == "--plastic") {
        plastic_experiment(&groups);
        return Ok(());
    }
    if args.get(2).is_some_and(|v| v == "--packed") {
        return packed_experiment(&groups, Path::new(args.get(3).ok_or("output path")?));
    }
    let (train, val, test) = (&groups[0], &groups[1], &groups[2]);
    let mut candidates = Vec::new();
    for dim in DIMENSIONS {
        for adaptive in [false, true] {
            let start = Instant::now();
            let t = Tissue::learn(train, dim, adaptive);
            let v = score(&t, val);
            let (threshold, margin) = calibrate(&v);
            let (accepted, correct, missing) = selective(&v, threshold, margin);
            println!(
                "{{\"event\":\"candidate\",\"dim\":{dim},\"adaptive\":{adaptive},\"top1\":{},\"accepted\":{accepted},\"correct\":{correct},\"missing\":{missing},\"threshold\":{threshold},\"margin\":{margin},\"elapsed_ms\":{}}}",
                top1(&v),
                start.elapsed().as_secs_f64() * 1000.
            );
            candidates.push((correct, top1(&v), dim, adaptive, threshold, margin));
        }
    }
    // Select smallest tissue within 2 correct retrievals of best validation.
    let best = candidates.iter().map(|v| v.0).max().unwrap();
    let &(.., dim, adaptive, threshold, margin) = candidates
        .iter()
        .filter(|v| v.0 + 2 >= best)
        .min_by_key(|v| (v.2, std::cmp::Reverse(v.0), std::cmp::Reverse(v.1)))
        .unwrap();
    let t = Tissue::learn(train, dim, adaptive);
    let s = score(&t, test);
    let (accepted, correct, missing) = selective(&s, threshold, margin);
    println!(
        "{{\"event\":\"test\",\"n\":{},\"dim\":{dim},\"adaptive\":{adaptive},\"top1\":{},\"accepted\":{accepted},\"correct\":{correct},\"missing\":{missing},\"weight_bytes\":{},\"trace_bytes\":{},\"threshold\":{threshold},\"margin\":{margin}}}",
        test.len(),
        top1(&s),
        t.weights.len(),
        test.len() * (dim + 8)
    );
    let bank: Vec<_> = test.iter().map(|r| t.perceive(&r.original)).collect();
    let mut durations = Vec::new();
    for r in test {
        let now = Instant::now();
        let q = t.perceive(&r.alternate);
        let row: Vec<_> = bank.iter().map(|b| q.similarity(b)).collect();
        std::hint::black_box(ranked(&row, None));
        durations.push(now.elapsed().as_secs_f64() * 1000.);
    }
    durations.sort_by(f64::total_cmp);
    println!(
        "{{\"event\":\"latency\",\"median_ms\":{},\"p95_ms\":{},\"answer_utf8_bytes\":{}}}",
        durations[durations.len() / 2],
        durations[durations.len() * 95 / 100],
        test.iter().map(|r| r.answer.len()).sum::<usize>()
    );
    if args.get(2).is_some_and(|v| v == "--hold") {
        drop(groups);
        drop(candidates);
        drop(s);
        drop(durations);
        println!("READY");
        io::stdout().flush()?;
        let mut line = String::new();
        io::stdin().read_line(&mut line)?;
        std::hint::black_box((&t, &bank));
    }
    Ok(())
}
