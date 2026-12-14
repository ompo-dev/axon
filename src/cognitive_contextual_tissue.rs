//! Quantized map acquired from real teacher forward representations.
//! No teacher runtime or stored sentences. A bounded shallow approximation,
//! not a general contextual language model or certified inference engine.
use crate::cognitive_hierarchy::Failure;
const BINS: usize = 2048;
const DIM: usize = 64;
pub const ARTIFACT_BYTES: usize = 48 + BINS * DIM;
pub struct ContextualTissue {
    weights: Box<[i8]>,
}
impl ContextualTissue {
    pub fn restore(b: &[u8]) -> Result<Self, Failure> {
        if b.len() != ARTIFACT_BYTES
            || &b[..8] != b"AXCT0001"
            || u16::from_le_bytes(b[40..42].try_into().unwrap()) as usize != BINS
            || u16::from_le_bytes(b[42..44].try_into().unwrap()) as usize != DIM
        {
            return Err(Failure::Invalid);
        }
        let scale = f32::from_le_bytes(b[44..48].try_into().unwrap());
        if !scale.is_finite()
            || scale <= 0.
            || b[48..].contains(&128)
            || b[48..].iter().all(|v| *v == 0)
        {
            return Err(Failure::Invalid);
        }
        Ok(Self {
            weights: b[48..].iter().map(|&v| v as i8).collect(),
        })
    }
    fn encode(&self, s: &str) -> Result<Option<[i32; DIM]>, Failure> {
        if s.len() > 8192 {
            return Err(Failure::Budget);
        }
        let lower = s.to_ascii_lowercase();
        let words: Vec<_> = lower
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|v| !v.is_empty())
            .collect();
        if words.len() > 256 {
            return Err(Failure::Budget);
        }
        if words.is_empty() {
            return Ok(None);
        }
        let mut out = [0i32; DIM];
        let extend = |h: u32, b: u8| (h ^ u32::from(b)).wrapping_mul(16777619);
        let mut add = |h: u32| {
            let start = (h as usize % BINS) * DIM;
            let sign = if h & 0x80000000 != 0 { 1 } else { -1 };
            for (v, &weight) in out.iter_mut().zip(&self.weights[start..start + DIM]) {
                *v += sign * i32::from(weight);
            }
        };
        for (i, w) in words.iter().enumerate() {
            let h = w.bytes().fold(2166136261, extend);
            add(h);
            if let Some(next) = words.get(i + 1) {
                add(next.bytes().fold(extend(h, b' '), extend));
            }
        }
        Ok(Some(out))
    }
    /// Cosine in the transferred subspace. Positive global scale and input
    /// normalization cancel exactly, so the hot path uses integer sums.
    pub fn similarity(&self, a: &str, b: &str) -> Result<Option<f64>, Failure> {
        let (Some(x), Some(y)) = (self.encode(a)?, self.encode(b)?) else {
            return Ok(None);
        };
        let dot = |a: &[i32; DIM], b: &[i32; DIM]| {
            a.iter()
                .zip(b)
                .map(|(&x, &y)| i64::from(x) * i64::from(y))
                .sum::<i64>()
        };
        let nx = dot(&x, &x);
        let ny = dot(&y, &y);
        if nx == 0 || ny == 0 {
            return Ok(None);
        }
        Ok(Some(
            dot(&x, &y) as f64 / ((nx as f64) * (ny as f64)).sqrt(),
        ))
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_and_nonzero() {
        let mut b = vec![1; ARTIFACT_BYTES];
        b[..8].copy_from_slice(b"AXCT0001");
        b[40..42].copy_from_slice(&(BINS as u16).to_le_bytes());
        b[42..44].copy_from_slice(&(DIM as u16).to_le_bytes());
        b[44..48].copy_from_slice(&0.01f32.to_le_bytes());
        let t = ContextualTissue::restore(&b).unwrap();
        assert_eq!(t.similarity("a", "a").unwrap(), Some(1.));
        assert_eq!(t.similarity("!", "a").unwrap(), None);
        assert!(t.similarity(&"a ".repeat(257), "a").is_err());
        assert!(ContextualTissue::restore(&b[..b.len() - 1]).is_err());
    }
}
