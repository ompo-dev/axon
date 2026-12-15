//! Standalone local-event developmental tissue; 192 binary sensor channels.
//! No external dependencies, learned vocabulary or global gradient.
use std::{error::Error, fs::File, io::Read, time::Instant};
#[path = "../src/cognitive_sensory.rs"]
mod cognitive_sensory;
use cognitive_sensory::{Bits, D, Tissue, analogy, and, bit, count, diff};
fn take<'a>(bytes: &mut &'a [u8], n: usize) -> Result<&'a [u8], &'static str> {
    if n > bytes.len() {
        return Err("truncated");
    }
    let (a, b) = bytes.split_at(n);
    *bytes = b;
    Ok(a)
}
fn integer(bytes: &mut &[u8]) -> Result<usize, &'static str> {
    Ok(u32::from_le_bytes(take(bytes, 4)?.try_into().unwrap()) as usize)
}
fn vector(bytes: &mut &[u8]) -> Result<Bits, &'static str> {
    let b = take(bytes, 24)?;
    Ok(std::array::from_fn(|i| {
        u64::from_le_bytes(b[i * 8..i * 8 + 8].try_into().unwrap())
    }))
}

// Symmetric pair statistics: each undirected coactivation stored once.
// Checked arithmetic rejects exhaustion instead of silently saturating.
const PAIRS: usize = D * (D - 1) / 2;
struct PairTissue {
    count: [u16; D],
    pairs: Box<[u8; PAIRS]>,
}
impl PairTissue {
    fn new() -> Self {
        Self {
            count: [0; D],
            pairs: Box::new([0; PAIRS]),
        }
    }
    fn idx(i: usize, j: usize) -> usize {
        let (a, b) = (i.min(j), i.max(j));
        b * (b - 1) / 2 + a
    }
    fn event(&mut self, x: Bits) -> Result<(), &'static str> {
        if count(x) < 4 {
            return Ok(());
        }
        let ids: Vec<_> = (0..D).filter(|&j| bit(x, j)).collect();
        // Preflight the entire event so rejection leaves statistics unchanged.
        if ids.iter().any(|&i| self.count[i] == u16::MAX)
            || ids.iter().enumerate().any(|(k, &i)| {
                ids[..k]
                    .iter()
                    .any(|&j| self.pairs[Self::idx(i, j)] == u8::MAX)
            })
        {
            return Err("coactivation budget");
        }
        for (k, &i) in ids.iter().enumerate() {
            self.count[i] += 1;
            for &j in &ids[..k] {
                self.pairs[Self::idx(i, j)] += 1;
            }
        }
        Ok(())
    }
    fn observe(&mut self, a: Bits, b: Bits) -> Result<(), &'static str> {
        self.event(diff(b, a))?;
        self.event(diff(a, b))
    }
    fn develop(&self) -> Vec<Bits> {
        let mut ids: Vec<_> = (0..D).filter(|&i| self.count[i] >= 5).collect();
        ids.sort_by_key(|&i| std::cmp::Reverse(self.count[i]));
        let mut groups: Vec<([u16; D], u16)> = Vec::new();
        fn majority(v: &[u16; D], n: u16) -> Bits {
            let mut x = [0; 3];
            for (j, &v) in v.iter().enumerate() {
                if v * 2 >= n {
                    x[j / 64] |= 1 << (j % 64);
                }
            }
            x
        }
        for i in ids {
            let mut x = [0; 3];
            for j in 0..D {
                if i == j
                    || (self.pairs[Self::idx(i, j)] >= 4
                        && 100 * u32::from(self.pairs[Self::idx(i, j)])
                            >= 65 * u32::from(self.count[i]))
                {
                    x[j / 64] |= 1 << (j % 64);
                }
            }
            if count(x) < 4 {
                continue;
            }
            let mut best = None;
            let mut score = 0.58;
            for (k, (v, n)) in groups.iter().enumerate() {
                let y = majority(v, *n);
                let s = 2. * f64::from(count(and(x, y))) / f64::from((count(x) + count(y)).max(1));
                if s > score {
                    score = s;
                    best = Some(k);
                }
            }
            if let Some(k) = best {
                let (v, n) = &mut groups[k];
                for (j, a) in v.iter_mut().enumerate() {
                    *a += u16::from(bit(x, j));
                }
                *n += 1;
            } else {
                groups.push((std::array::from_fn(|j| u16::from(bit(x, j))), 1));
            }
        }
        groups
            .iter()
            .map(|(v, n)| majority(v, *n))
            .filter(|x| count(*x) >= 4)
            .take(64)
            .collect()
    }
}
fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).ok_or("fixture path")?;
    let mut bytes = Vec::new();
    File::open(path)?
        .take(1024 * 1024 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > 1024 * 1024 {
        return Err("fixture budget".into());
    }
    let mut b = bytes.as_slice();
    let magic = take(&mut b, 8)?;
    let sparse = magic == b"AXEV0002";
    if (!sparse && magic != b"AXEV0001") || integer(&mut b)? != 8 {
        return Err("fixture header".into());
    }
    let mut exact = 0;
    let mut parity = 0;
    let mut max_plastic = 0;
    let mut max_packed = 0;
    let mut time = 0.;
    let mut motif_parity = 0;
    for _ in 0..8 {
        let steps = if sparse { 240 } else { 192 };
        if integer(&mut b)? != steps {
            return Err("training count".into());
        }
        let start = Instant::now();
        let p = if sparse {
            let mut t = PairTissue::new();
            for _ in 0..steps {
                t.observe(vector(&mut b)?, vector(&mut b)?)?;
            }
            max_plastic = max_plastic.max(PAIRS + 2 * D);
            t.develop()
        } else {
            let mut t = Tissue::default();
            for _ in 0..steps {
                t.observe(vector(&mut b)?, vector(&mut b)?);
            }
            max_plastic = max_plastic.max(t.plastic_bytes());
            t.consolidate()
        };
        time += start.elapsed().as_secs_f64();
        max_packed = max_packed.max(p.len() * 24);
        let n = integer(&mut b)?;
        if n > 64 {
            return Err("concept count".into());
        }
        let expected = (0..n)
            .map(|_| vector(&mut b))
            .collect::<Result<Vec<_>, _>>()?;
        if p != expected {
            return Err("concept parity".into());
        }
        motif_parity += n;
        if integer(&mut b)? != 64 {
            return Err("test count".into());
        }
        for _ in 0..64 {
            let a = vector(&mut b)?;
            let c = vector(&mut b)?;
            let d = vector(&mut b)?;
            let target = vector(&mut b)?;
            let reference = vector(&mut b)?;
            let start = Instant::now();
            let actual = analogy(a, c, d, &p);
            time += start.elapsed().as_secs_f64();
            parity += usize::from(actual == reference);
            exact += usize::from(actual == target);
        }
    }
    if !b.is_empty() || parity != 512 {
        return Err("fixture parity".into());
    }
    println!(
        "{{\"worlds\":8,\"concept_parity\":{motif_parity},\"prediction_parity\":{parity},\"exact\":{exact},\"max_plastic_bytes\":{max_plastic},\"max_packed_bytes\":{max_packed},\"learn_and_infer_ms\":{}}}",
        time * 1000.
    );
    Ok(())
}
