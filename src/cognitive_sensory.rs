//! Shared local sensory development extracted from the parity probe.
pub type Bits = [u64; 3];
pub const D: usize = 192;
pub fn and(a: Bits, b: Bits) -> Bits {
    std::array::from_fn(|i| a[i] & b[i])
}
pub fn or(a: Bits, b: Bits) -> Bits {
    std::array::from_fn(|i| a[i] | b[i])
}
pub fn diff(a: Bits, b: Bits) -> Bits {
    std::array::from_fn(|i| a[i] & !b[i])
}
pub fn count(a: Bits) -> u32 {
    a.iter().map(|v| v.count_ones()).sum()
}
pub fn bit(a: Bits, j: usize) -> bool {
    a.get(j / 64).is_some_and(|v| v & (1 << (j % 64)) != 0)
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
pub struct Tissue {
    cells: Vec<Cell>,
}
impl Tissue {
    pub fn plastic_bytes(&self) -> usize {
        self.cells.len() * std::mem::size_of::<Cell>()
    }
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
    pub fn observe(&mut self, a: Bits, b: Bits) {
        self.event(diff(b, a));
        self.event(diff(a, b));
    }
    pub fn consolidate(&self) -> Vec<Bits> {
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
pub fn decode(x: Bits, p: &[Bits]) -> u64 {
    decode_limit(x, p, 16)
}
pub fn decode_limit(x: Bits, p: &[Bits], limit: usize) -> u64 {
    let mut covered = [0; 3];
    let mut active = 0u64;
    for _ in 0..limit.min(p.len()).min(64) {
        let mut best = None;
        for (j, &a) in p.iter().take(64).enumerate() {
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
pub fn analogy(a: Bits, b: Bits, c: Bits, p: &[Bits]) -> Bits {
    let x = decode(a, p);
    let y = decode(b, p);
    let z = decode(c, p);
    let active = (z & !(x & !y)) | (y & !x);
    p.iter()
        .take(64)
        .enumerate()
        .filter(|(i, _)| active & (1 << i) != 0)
        .fold([0; 3], |v, (_, b)| or(v, *b))
}
