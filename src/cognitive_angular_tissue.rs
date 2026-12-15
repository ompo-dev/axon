//! Discrete semantic signatures. Hamming distance estimates angular
//! similarity, not truth or implication. The teacher is absent at runtime.
use crate::cognitive_hierarchy::Failure;
const BITS: usize = 512;
const MAX_BYTES: usize = 4 * 1024 * 1024;
const MAX_WORDS: usize = 256;
pub struct AngularTissue {
    words: Vec<String>,
    codes: Vec<[u64; 8]>,
}
impl AngularTissue {
    pub fn restore(mut b: &[u8]) -> Result<Self, Failure> {
        if b.len() > MAX_BYTES {
            return Err(Failure::Budget);
        }
        fn take<'a>(b: &mut &'a [u8], n: usize) -> Result<&'a [u8], Failure> {
            if b.len() < n {
                return Err(Failure::Invalid);
            }
            let (a, r) = b.split_at(n);
            *b = r;
            Ok(a)
        }
        if take(&mut b, 8)? != b"AXSG0001" {
            return Err(Failure::Invalid);
        }
        take(&mut b, 32)?;
        let n = u16::from_le_bytes(take(&mut b, 2)?.try_into().unwrap()) as usize;
        if n == 0 || n > b.len() / 66 {
            return Err(Failure::Invalid);
        }
        let mut words = Vec::<String>::with_capacity(n);
        let mut codes = Vec::with_capacity(n);
        for _ in 0..n {
            let len = take(&mut b, 1)?[0] as usize;
            if len == 0 || len > 160 {
                return Err(Failure::Invalid);
            }
            let w = std::str::from_utf8(take(&mut b, len)?).map_err(|_| Failure::Invalid)?;
            if !w.chars().all(char::is_alphabetic) || words.last().is_some_and(|v| v.as_str() >= w)
            {
                return Err(Failure::Invalid);
            }
            let mut code = [0u64; 8];
            for k in &mut code {
                *k = u64::from_le_bytes(take(&mut b, 8)?.try_into().unwrap());
            }
            words.push(w.to_owned());
            codes.push(code);
        }
        if !b.is_empty() {
            return Err(Failure::Invalid);
        }
        Ok(Self { words, codes })
    }
    pub fn len(&self) -> usize {
        self.words.len()
    }
    pub fn is_empty(&self) -> bool {
        self.words.is_empty()
    }
    fn code(&self, w: &str) -> Option<&[u64; 8]> {
        self.words
            .binary_search_by(|s| s.as_str().cmp(w))
            .ok()
            .map(|i| &self.codes[i])
    }
    pub fn distance(&self, a: &str, b: &str) -> Option<u32> {
        Some(
            self.code(a)?
                .iter()
                .zip(self.code(b)?)
                .map(|(x, y)| (x ^ y).count_ones())
                .sum(),
        )
    }
    fn compose(&self, s: &str) -> Result<Option<[i16; BITS]>, Failure> {
        if s.len() > 8192 {
            return Err(Failure::Budget);
        }
        let mut v = [0i16; BITS];
        let mut n = 0;
        let mut seen = 0;
        for w in s
            .split(|c: char| !c.is_alphabetic())
            .filter(|w| !w.is_empty())
        {
            seen += 1;
            if seen > MAX_WORDS {
                return Err(Failure::Budget);
            }
            if let Some(code) = self.code(&w.to_lowercase()) {
                n += 1;
                for (j, &c) in code.iter().enumerate() {
                    for k in 0..64 {
                        v[j * 64 + k] += if c & (1 << k) != 0 { 1 } else { -1 };
                    }
                }
            }
        }
        Ok((n > 0).then_some(v))
    }
    pub fn similarity(&self, a: &str, b: &str) -> Result<Option<f64>, Failure> {
        let (Some(a), Some(b)) = (self.compose(a)?, self.compose(b)?) else {
            return Ok(None);
        };
        let (mut xy, mut xx, mut yy) = (0i64, 0i64, 0i64);
        for (&x, &y) in a.iter().zip(&b) {
            let (x, y) = (i64::from(x), i64::from(y));
            xy += x * y;
            xx += x * x;
            yy += y * y;
        }
        Ok((xx > 0 && yy > 0).then(|| xy as f64 / ((xx as f64) * (yy as f64)).sqrt()))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn codec_distance_and_composition() {
        let mut b = b"AXSG0001".to_vec();
        b.extend([0u8; 32]);
        b.extend(2u16.to_le_bytes());
        for (w, c) in [(b'a', 0u8), (b'b', 255)] {
            b.push(1);
            b.push(w);
            b.extend([c; 64]);
        }
        let t = AngularTissue::restore(&b).unwrap();
        assert_eq!(t.len(), 2);
        assert_eq!(t.distance("a", "b"), Some(512));
        assert_eq!(t.distance("a", "a"), Some(0));
        assert_eq!(t.distance("a", "missing"), None);
        assert_eq!(t.similarity("A A", "b"), Ok(Some(-1.)));
        assert_eq!(t.similarity("a b", "b"), Ok(None));
        assert_eq!(t.similarity("none", "b"), Ok(None));
        assert!(t.similarity(&"a ".repeat(257), "b").is_err());
        assert!(AngularTissue::restore(&b[..b.len() - 1]).is_err());
    }
}
