//! Experimental native byte-neuron inference, not an admitted AXON module.
use std::{
    env, fs,
    io::{self, Read},
    path::Path,
};

struct Model {
    n: usize,
    e: Vec<f32>,
    r: Vec<f32>,
    o: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    leak: Vec<f32>,
}

fn invalid() -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, "invalid AXNL payload")
}
fn checksum(data: &[u8]) -> u64 {
    data.iter().fold(14695981039346656037, |h, &b| {
        (h ^ u64::from(b)).wrapping_mul(1099511628211)
    })
}
impl Model {
    fn load(path: &Path) -> io::Result<Self> {
        const MAX: u64 = 4 * (512 * 512 + 769 * 512 + 256) + 20;
        let mut data = Vec::new();
        fs::File::open(path)?.take(MAX + 1).read_to_end(&mut data)?;
        if data.len() < 20 || data.len() as u64 > MAX || &data[..8] != b"AXNL0001" {
            return Err(invalid());
        }
        let n = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        if !(1..=512).contains(&n) || data.len() != 20 + 4 * (n * n + 769 * n + 256) {
            return Err(invalid());
        }
        let end = data.len() - 8;
        if checksum(&data[..end]) != u64::from_le_bytes(data[end..].try_into().unwrap()) {
            return Err(invalid());
        }
        let mut it = data[12..end]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes);
        let mut take = |count| it.by_ref().take(count).collect::<Vec<_>>();
        let m = Self {
            n,
            e: take(256 * n),
            r: take(n * n),
            o: take(n * 256),
            b: take(256),
            c: take(256 * n),
            leak: take(n),
        };
        if [&m.e, &m.r, &m.o, &m.b, &m.c, &m.leak]
            .into_iter()
            .flatten()
            .any(|v| !v.is_finite() || v.abs() > 1e4)
            || m.leak.iter().any(|&v| !(0.0 < v && v <= 1.0))
        {
            return Err(invalid());
        }
        Ok(m)
    }
    fn context(&self, prompt: &str) -> Vec<f32> {
        let s = prompt.to_lowercase();
        let b = &s.as_bytes()[..s.len().min(2048)];
        let mut v = [0f32; 256];
        for &x in b {
            v[usize::from(x)] += 1.;
        }
        for p in b.windows(2) {
            v[(usize::from(p[0]) * 31 + usize::from(p[1]) * 131 + 97) % 256] += 1.;
        }
        let norm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-8);
        let mut c = vec![0.; self.n];
        for (i, x) in v.iter().enumerate() {
            for (j, y) in c.iter_mut().enumerate() {
                *y += x / norm * self.c[i * self.n + j];
            }
        }
        c
    }
    fn step(&self, h: &mut [f32], scratch: &mut [f32], context: &[f32], b: u8) {
        for (j, a) in scratch.iter_mut().enumerate() {
            *a = self.e[b as usize * self.n + j] + context[j];
        }
        for (i, &x) in h.iter().enumerate() {
            for (j, a) in scratch.iter_mut().enumerate() {
                *a += x * self.r[i * self.n + j];
            }
        }
        for (j, x) in h.iter_mut().enumerate() {
            *x += self.leak[j] * (scratch[j].tanh() - *x);
        }
    }
    fn logits(&self, h: &[f32]) -> [f32; 256] {
        let mut z = [0.; 256];
        z.copy_from_slice(&self.b);
        for (i, &x) in h.iter().enumerate() {
            for (j, y) in z.iter_mut().enumerate() {
                *y += x * self.o[i * 256 + j];
            }
        }
        z
    }
    fn start(&self, prompt: &str) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let c = self.context(prompt);
        let mut h = vec![0.; self.n];
        let mut scratch = h.clone();
        for b in b"AXON: " {
            self.step(&mut h, &mut scratch, &c, *b);
        }
        (h, scratch, c)
    }
    fn generate(&self, prompt: &str, count: usize) -> String {
        let (mut h, mut scratch, c) = self.start(prompt);
        let mut out = Vec::with_capacity(count);
        let mut rng = 20261211u64;
        for _ in 0..count {
            let z = self.logits(&h);
            let max = z.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let p = z.map(|x| ((x - max) / 0.7).exp() as f64);
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            let mut target = (rng >> 11) as f64 / (1u64 << 53) as f64 * p.iter().sum::<f64>();
            let mut b = 255u8;
            for (i, v) in p.iter().enumerate() {
                target -= v;
                if target <= 0. {
                    b = i as u8;
                    break;
                }
            }
            out.push(b);
            self.step(&mut h, &mut scratch, &c, b);
        }
        String::from_utf8_lossy(&out).into_owned()
    }
}

fn verify(m: &Model, path: &Path) -> io::Result<()> {
    let data = fs::read(path)?;
    let mut pos = 0;
    let mut count = 0;
    let mut max = 0f32;
    while pos < data.len() {
        let len = u32::from_le_bytes(
            data.get(pos..pos + 4)
                .ok_or_else(invalid)?
                .try_into()
                .unwrap(),
        ) as usize;
        pos += 4;
        if len > 2048 {
            return Err(invalid());
        }
        let p = std::str::from_utf8(data.get(pos..pos + len).ok_or_else(invalid)?)
            .map_err(|_| invalid())?;
        pos += len;
        let (h, _, _) = m.start(p);
        for (z, &b) in m.logits(&h).iter().zip(
            data.get(pos..pos + 1024)
                .ok_or_else(invalid)?
                .as_chunks::<4>()
                .0,
        ) {
            let expected = f32::from_le_bytes(b);
            if !expected.is_finite() {
                return Err(invalid());
            }
            max = max.max((z - expected).abs());
            count += 1;
        }
        pos += 1024;
    }
    if count == 0 || max > 1e-3 {
        return Err(invalid());
    }
    println!("native parity: {count} logits, max absolute error {max:.8}");
    Ok(())
}

fn main() -> io::Result<()> {
    let args: Vec<_> = env::args().collect();
    if args.len() != 4 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "neural_language_probe MODEL --verify FIXTURE | MODEL PROMPT BYTE_COUNT",
        ));
    }
    let model = Model::load(Path::new(&args[1]))?;
    if args[2] == "--verify" {
        return verify(&model, Path::new(&args[3]));
    }
    let count = args[3].parse::<usize>().map_err(|_| invalid())?;
    if !(1..=4096).contains(&count) || args[2].len() > 2048 {
        return Err(invalid());
    }
    println!("{}", model.generate(&args[2], count));
    Ok(())
}
