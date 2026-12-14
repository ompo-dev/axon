//! Bounded autonomous discovery of affine Boolean laws over GF(2).
//! Walsh-Hadamard correlation identifies candidate masks from noisy
//! observations; a disjoint online validation phase precedes admission.
//! This specialist complements, rather than replaces, arbitrary tables.
use crate::cognitive_hierarchy::Failure;
const FIT: u32 = 256;
const VALIDATE: u32 = 128;
const DOMAIN: usize = 1 << 16;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine {
    pub mask: u16,
    pub offset: bool,
}
impl Affine {
    pub fn apply(self, x: u16) -> bool {
        ((x & self.mask).count_ones() & 1 != 0) ^ self.offset
    }
}
#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub observations: u64,
    pub fits: u64,
    pub admitted: u64,
    pub reused: u64,
    pub rejected: u64,
    pub drift: u64,
}
struct Trial {
    law: Affine,
    n: u32,
    errors: u32,
}
pub struct ParityGrowth {
    hist: Box<[i32]>,
    n: u32,
    active: Option<Affine>,
    trial: Option<Trial>,
    archive: Vec<Affine>,
    recent: u32,
    stats: Stats,
}
impl Default for ParityGrowth {
    fn default() -> Self {
        Self {
            hist: vec![0; DOMAIN].into_boxed_slice(),
            n: 0,
            active: None,
            trial: None,
            archive: Vec::new(),
            recent: 0,
            stats: Stats::default(),
        }
    }
}
fn transform(v: &mut [i32]) {
    let mut h = 1;
    while h < v.len() {
        for block in v.chunks_exact_mut(2 * h) {
            let (a, b) = block.split_at_mut(h);
            for (x, y) in a.iter_mut().zip(b) {
                let p = *x;
                let q = *y;
                *x = p + q;
                *y = p - q;
            }
        }
        h *= 2;
    }
}
impl ParityGrowth {
    pub fn predict(&self, x: u16) -> Option<bool> {
        self.active.map(|r| r.apply(x))
    }
    pub fn active(&self) -> Option<Affine> {
        self.active
    }
    pub fn stats(&self) -> Stats {
        self.stats
    }
    fn reset(&mut self) {
        self.hist.fill(0);
        self.n = 0;
        self.trial = None;
        self.recent = 0;
    }
    fn admit(&mut self, law: Affine) {
        if self.archive.contains(&law) {
            self.stats.reused += 1;
        } else {
            self.stats.admitted += 1;
        }
        self.archive.retain(|x| *x != law);
        self.archive.push(law);
        if self.archive.len() > 4 {
            self.archive.remove(0);
        }
        self.active = Some(law);
        self.reset();
    }
    pub fn observe(&mut self, x: u16, y: bool) {
        self.stats.observations += 1;
        if let Some(law) = self.active {
            self.recent = (self.recent << 1) | u32::from(law.apply(x) != y);
            if self.recent.count_ones() >= 10 {
                self.stats.drift += 1;
                self.active = None;
                self.reset();
            }
            return;
        }
        if let Some(t) = &mut self.trial {
            t.n += 1;
            t.errors += u32::from(t.law.apply(x) != y);
            if t.errors > 10 {
                self.stats.rejected += 1;
                self.reset();
            } else if t.n == VALIDATE {
                let law = t.law;
                self.admit(law);
            }
            return;
        }
        self.hist[x as usize] += if y { -1 } else { 1 };
        self.n += 1;
        if self.n == FIT {
            self.stats.fits += 1;
            transform(&mut self.hist);
            let mut best = (0i32, 0usize);
            let mut runner = 0;
            for (i, &v) in self.hist.iter().enumerate() {
                let a = v.abs();
                if a > best.0 {
                    runner = best.0;
                    best = (a, i);
                } else {
                    runner = runner.max(a);
                }
            }
            let law = Affine {
                mask: best.1 as u16,
                offset: self.hist[best.1] < 0,
            };
            let plausible = best.0 * 5 >= 4 * FIT as i32 && (best.0 - runner) * 5 >= FIT as i32;
            self.reset();
            if plausible {
                self.trial = Some(Trial {
                    law,
                    n: 0,
                    errors: 0,
                });
            } else {
                self.stats.rejected += 1;
            }
        }
    }
    /// Exact resumable state including acquisition histogram, validation,
    /// drift window and archived laws; no teacher or future examples.
    pub fn snapshot(&self) -> Vec<u8> {
        let mut b = b"AXPG0001".to_vec();
        let put = |b: &mut Vec<u8>, r: Affine| {
            b.extend(r.mask.to_le_bytes());
            b.push(u8::from(r.offset));
        };
        b.extend(self.n.to_le_bytes());
        b.extend(self.recent.to_le_bytes());
        for n in [
            self.stats.observations,
            self.stats.fits,
            self.stats.admitted,
            self.stats.reused,
            self.stats.rejected,
            self.stats.drift,
        ] {
            b.extend(n.to_le_bytes());
        }
        b.push(self.archive.len() as u8);
        for &r in &self.archive {
            put(&mut b, r);
        }
        b.push(u8::from(self.active.is_some()));
        if let Some(r) = self.active {
            put(&mut b, r);
        }
        b.push(u8::from(self.trial.is_some()));
        if let Some(t) = &self.trial {
            put(&mut b, t.law);
            b.extend(t.n.to_le_bytes());
            b.extend(t.errors.to_le_bytes());
        }
        let occupied = self.hist.iter().filter(|v| **v != 0).count();
        b.extend((occupied as u16).to_le_bytes());
        for (i, &v) in self.hist.iter().enumerate() {
            if v != 0 {
                b.extend((i as u16).to_le_bytes());
                b.extend((v as i16).to_le_bytes());
            }
        }
        b
    }
    pub fn restore(mut b: &[u8]) -> Result<Self, Failure> {
        fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8], Failure> {
            if b.len() < n {
                return Err(Failure::Invalid);
            }
            let (v, r) = b.split_at(n);
            *b = r;
            Ok(v)
        }
        fn byte(b: &mut &[u8]) -> Result<u8, Failure> {
            Ok(take(b, 1)?[0])
        }
        fn flag(b: &mut &[u8]) -> Result<bool, Failure> {
            match byte(b)? {
                0 => Ok(false),
                1 => Ok(true),
                _ => Err(Failure::Invalid),
            }
        }
        fn u16v(b: &mut &[u8]) -> Result<u16, Failure> {
            Ok(u16::from_le_bytes(take(b, 2)?.try_into().unwrap()))
        }
        fn u32v(b: &mut &[u8]) -> Result<u32, Failure> {
            Ok(u32::from_le_bytes(take(b, 4)?.try_into().unwrap()))
        }
        fn u64v(b: &mut &[u8]) -> Result<u64, Failure> {
            Ok(u64::from_le_bytes(take(b, 8)?.try_into().unwrap()))
        }
        fn law(b: &mut &[u8]) -> Result<Affine, Failure> {
            Ok(Affine {
                mask: u16v(b)?,
                offset: flag(b)?,
            })
        }
        if b.len() > 2048 || take(&mut b, 8)? != b"AXPG0001" {
            return Err(Failure::Invalid);
        }
        let mut g = Self {
            n: u32v(&mut b)?,
            recent: u32v(&mut b)?,
            stats: Stats {
                observations: u64v(&mut b)?,
                fits: u64v(&mut b)?,
                admitted: u64v(&mut b)?,
                reused: u64v(&mut b)?,
                rejected: u64v(&mut b)?,
                drift: u64v(&mut b)?,
            },
            ..Self::default()
        };
        let s = g.stats;
        if g.n >= FIT
            || s.observations > u64::MAX / 2
            || [s.fits, s.admitted, s.reused, s.rejected, s.drift]
                .iter()
                .any(|&v| v > s.observations)
        {
            return Err(Failure::Invalid);
        }
        let n = byte(&mut b)?;
        if n > 4 {
            return Err(Failure::Invalid);
        }
        for _ in 0..n {
            let r = law(&mut b)?;
            if g.archive.contains(&r) {
                return Err(Failure::Invalid);
            }
            g.archive.push(r);
        }
        if flag(&mut b)? {
            let r = law(&mut b)?;
            if g.archive.last() != Some(&r) || g.n != 0 || g.recent.count_ones() >= 10 {
                return Err(Failure::Invalid);
            }
            g.active = Some(r);
        } else if g.recent != 0 {
            return Err(Failure::Invalid);
        }
        if flag(&mut b)? {
            let r = law(&mut b)?;
            let n = u32v(&mut b)?;
            let errors = u32v(&mut b)?;
            if g.active.is_some() || g.n != 0 || n >= VALIDATE || errors > n || errors > 10 {
                return Err(Failure::Invalid);
            }
            g.trial = Some(Trial { law: r, n, errors });
        }
        let count = u16v(&mut b)? as usize;
        if count > g.n as usize {
            return Err(Failure::Invalid);
        }
        let mut sum = 0;
        let mut last = None;
        for _ in 0..count {
            let i = u16v(&mut b)? as usize;
            let v = i32::from(u16v(&mut b)? as i16);
            if v == 0 || last.is_some_and(|p| p >= i) {
                return Err(Failure::Invalid);
            }
            last = Some(i);
            sum += v.unsigned_abs();
            g.hist[i] = v;
        }
        if !b.is_empty() || sum > g.n || !(g.n - sum).is_multiple_of(2) {
            return Err(Failure::Invalid);
        }
        Ok(g)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn exact_transform_and_resume() {
        let mut v = [1, 2, 3, 4];
        transform(&mut v);
        assert_eq!(v, [10, -2, -4, 0]);
        let mut g = ParityGrowth::default();
        let law = Affine {
            mask: 0xf3a9,
            offset: true,
        };
        let mut rng = 0x91837u32;
        for i in 0..768 {
            rng = rng.wrapping_mul(1664525).wrapping_add(1013904223);
            let x = (rng >> 8) as u16;
            g.observe(x, law.apply(x));
            if i % 31 == 0 {
                let b = g.snapshot();
                g = ParityGrowth::restore(&b).unwrap();
                assert_eq!(g.snapshot(), b);
            }
        }
        assert_eq!(g.active(), Some(law));
    }
}
