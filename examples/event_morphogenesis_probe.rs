//! Standalone local-event developmental tissue; 192 binary sensor channels.
//! No external dependencies, learned vocabulary or global gradient.
use std::{error::Error, fs::File, io::Read, time::Instant};
type Bits = [u64; 3];
const D: usize = 192;
fn and(a: Bits, b: Bits) -> Bits {
    std::array::from_fn(|i| a[i] & b[i])
}
fn or(a: Bits, b: Bits) -> Bits {
    std::array::from_fn(|i| a[i] | b[i])
}
fn diff(a: Bits, b: Bits) -> Bits {
    std::array::from_fn(|i| a[i] & !b[i])
}
fn count(a: Bits) -> u32 {
    a.iter().map(|v| v.count_ones()).sum()
}
fn bit(a: Bits, j: usize) -> bool {
    a[j / 64] & (1 << (j % 64)) != 0
}
fn jaccard(a: Bits, b: Bits) -> f64 {
    f64::from(count(and(a, b))) / f64::from(count(or(a, b)).max(1))
}
struct Cell {
    votes: [u8; D],
    n: u8,
}
impl Cell {
    fn new(x: Bits) -> Self {
        Self {
            votes: std::array::from_fn(|j| u8::from(bit(x, j))),
            n: 1,
        }
    }
    fn trace(&self) -> Bits {
        let threshold = (u16::from(self.n) * 45).div_ceil(100).max(1) as u8;
        let mut x = [0; 3];
        for (j, &v) in self.votes.iter().enumerate() {
            if v >= threshold {
                x[j / 64] |= 1 << (j % 64);
            }
        }
        x
    }
    fn update(&mut self, x: Bits) {
        if self.n >= 200 {
            self.votes.iter_mut().for_each(|v| *v /= 2);
            self.n /= 2;
        }
        for (j, v) in self.votes.iter_mut().enumerate() {
            *v += u8::from(bit(x, j));
        }
        self.n += 1;
    }
}
#[derive(Default)]
struct Tissue {
    cells: Vec<Cell>,
}
impl Tissue {
    fn event(&mut self, x: Bits) {
        if count(x) < 3 {
            return;
        }
        let mut best = None;
        for (i, c) in self.cells.iter().enumerate() {
            let s = jaccard(c.trace(), x);
            if best.is_none_or(|(_, v)| s > v) {
                best = Some((i, s));
            }
        }
        if let Some((i, s)) = best
            && s >= 0.38
        {
            self.cells[i].update(x);
            return;
        }
        if self.cells.len() < 64 {
            self.cells.push(Cell::new(x));
        }
    }
    fn observe(&mut self, a: Bits, b: Bits) {
        self.event(diff(b, a));
        self.event(diff(a, b));
    }
    fn consolidate(&self) -> Vec<Bits> {
        let mut order: Vec<_> = (0..self.cells.len()).collect();
        order.sort_by_key(|&i| std::cmp::Reverse(self.cells[i].n));
        let mut out = Vec::new();
        for i in order {
            let c = &self.cells[i];
            let x = c.trace();
            if c.n >= 3 && count(x) >= 3 && !out.iter().any(|&v| jaccard(x, v) > 0.7) {
                out.push(x);
            }
        }
        out
    }
}
fn decode(x: Bits, p: &[Bits]) -> u64 {
    let mut covered = [0; 3];
    let mut active = 0u64;
    for _ in 0..16 {
        let mut best = None;
        for (j, &a) in p.iter().enumerate() {
            if active & (1 << j) != 0 {
                continue;
            }
            let gain =
                2 * count(diff(and(a, x), covered)) as i32 - 3 * count(diff(a, x)) as i32 - 3;
            if gain > 0 && best.is_none_or(|(_, v)| gain > v) {
                best = Some((j, gain));
            }
        }
        let Some((j, _)) = best else {
            break;
        };
        active |= 1 << j;
        covered = or(covered, p[j]);
    }
    active
}
fn analogy(a: Bits, b: Bits, c: Bits, p: &[Bits]) -> Bits {
    let x = decode(a, p);
    let y = decode(b, p);
    let z = decode(c, p);
    let active = (z & !(x & !y)) | (y & !x);
    p.iter()
        .enumerate()
        .filter(|(i, _)| active & (1 << i) != 0)
        .fold([0; 3], |v, (_, b)| or(v, *b))
}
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
    if take(&mut b, 8)? != b"AXEV0001" || integer(&mut b)? != 8 {
        return Err("fixture header".into());
    }
    let mut exact = 0;
    let mut parity = 0;
    let mut max_plastic = 0;
    let mut max_packed = 0;
    let mut time = 0.;
    let mut motif_parity = 0;
    for _ in 0..8 {
        if integer(&mut b)? != 192 {
            return Err("training count".into());
        }
        let mut t = Tissue::default();
        let start = Instant::now();
        for _ in 0..192 {
            let a = vector(&mut b)?;
            let c = vector(&mut b)?;
            t.observe(a, c);
        }
        let p = t.consolidate();
        time += start.elapsed().as_secs_f64();
        max_plastic = max_plastic.max(t.cells.len() * std::mem::size_of::<Cell>());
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
