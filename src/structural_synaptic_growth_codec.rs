//! Separate explicit topology and individual checkpoint wire formats.
//! Checksums detect corruption, not maliciously authenticated identities.
use super::{Error, Graph, GrowthGenes, Link, Op, Structure};
use crate::live_store::checksum;

const STRUCTURE_MAGIC: &[u8; 8] = b"AXGS0001";
const INDIVIDUAL_MAGIC: &[u8; 8] = b"AXGI0001";
const MAX_BYTES: usize = 16_384;

pub(super) fn pack(magic: &[u8; 8], payload: &[u8]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(16 + payload.len());
    bytes.extend(magic);
    bytes.extend(payload);
    bytes.extend(checksum(&bytes).to_le_bytes());
    bytes
}

pub(super) fn unpack<'a>(bytes: &'a [u8], magic: &[u8; 8]) -> Result<&'a [u8], Error> {
    unpack_limited(bytes, magic, MAX_BYTES)
}

pub(super) fn unpack_limited<'a>(
    bytes: &'a [u8],
    magic: &[u8; 8],
    limit: usize,
) -> Result<&'a [u8], Error> {
    if bytes.len() < 16 || bytes.len() > limit || &bytes[..8] != magic {
        return Err(Error::Invalid("growth wire header"));
    }
    let end = bytes.len() - 8;
    if u64::from_le_bytes(bytes[end..].try_into().unwrap()) != checksum(&bytes[..end]) {
        return Err(Error::Invalid("growth wire checksum"));
    }
    Ok(&bytes[8..end])
}

pub(super) fn take<const N: usize>(input: &mut &[u8]) -> Result<[u8; N], Error> {
    let (head, tail) = input
        .split_at_checked(N)
        .ok_or(Error::Invalid("growth wire length"))?;
    *input = tail;
    Ok(head.try_into().unwrap())
}

fn put_links(out: &mut Vec<u8>, structure: &Structure) {
    out.push(structure.dimensions as u8);
    out.push(structure.links.len() as u8);
    for l in &structure.links {
        out.extend([
            match l.op {
                Op::Add => 0,
                Op::Multiply => 1,
                Op::Softsign => 2,
            },
            l.left as u8,
            l.right as u8,
        ]);
    }
}

fn get_links(input: &mut &[u8]) -> Result<Structure, Error> {
    let [d, n] = take::<2>(input)?;
    if n as usize > super::MAX_NODES {
        return Err(Error::Invalid("growth wire links"));
    }
    let mut links = Vec::with_capacity(n as usize);
    for _ in 0..n {
        let [op, left, right] = take::<3>(input)?;
        let op = match op {
            0 => Op::Add,
            1 => Op::Multiply,
            2 => Op::Softsign,
            _ => return Err(Error::Invalid("growth wire op")),
        };
        links.push(Link {
            op,
            left: left as usize,
            right: right as usize,
        });
    }
    Structure::new(d as usize, links)
}

pub(super) fn read_real(input: &mut &[u8]) -> Result<f64, Error> {
    let v = f64::from_le_bytes(take(input)?);
    if !v.is_finite() {
        return Err(Error::Invalid("growth wire real"));
    }
    Ok(v)
}

impl Structure {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut body = Vec::new();
        put_links(&mut body, self);
        pack(STRUCTURE_MAGIC, &body)
    }
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, Error> {
        let mut input = unpack(bytes, STRUCTURE_MAGIC)?;
        let s = get_links(&mut input)?;
        if !input.is_empty() {
            return Err(Error::Invalid("growth wire tail"));
        }
        Ok(s)
    }
}

impl Graph {
    /// Lossless individual state, including RNG, readout and learned ranges.
    /// Never use this as the default hereditary export.
    pub fn checkpoint(&self) -> Vec<u8> {
        let mut body = Vec::new();
        body.extend(self.genes.seed.to_le_bytes());
        body.extend(self.rng.to_le_bytes());
        body.extend([
            self.genes.max_links as u8,
            self.genes.proposals as u8,
            u8::from(!self.basis.is_empty()),
        ]);
        put_links(&mut body, &self.structure());
        for i in 0..self.basis.len() {
            for &v in self.basis[i].iter().chain(&self.weights[i]).chain([
                &self.norm[i],
                &self.raw_ranges[i].0,
                &self.raw_ranges[i].1,
                &self.basis_ranges[i].0,
                &self.basis_ranges[i].1,
            ]) {
                body.extend(v.to_le_bytes());
            }
        }
        pack(INDIVIDUAL_MAGIC, &body)
    }

    pub fn restore(bytes: &[u8]) -> Result<Self, Error> {
        let mut input = unpack(bytes, INDIVIDUAL_MAGIC)?;
        let seed = u64::from_le_bytes(take(&mut input)?);
        let rng = u64::from_le_bytes(take(&mut input)?);
        let [max_links, proposals, trained] = take::<3>(&mut input)?;
        if trained > 1 || rng == 0 {
            return Err(Error::Invalid("growth wire state"));
        }
        let structure = get_links(&mut input)?;
        let genes = GrowthGenes {
            seed,
            dimensions: structure.dimensions,
            max_links: max_links as usize,
            proposals: proposals as usize,
        };
        let mut graph = Self::birth_from_structure(genes, &structure)?;
        graph.rng = rng;
        if trained == 1 {
            let width = genes.dimensions + 1 + structure.links.len();
            for i in 0..width {
                let projection = (0..i)
                    .map(|_| read_real(&mut input))
                    .collect::<Result<Vec<_>, _>>()?;
                let weights = (0..genes.dimensions)
                    .map(|_| read_real(&mut input))
                    .collect::<Result<Vec<_>, _>>()?;
                let norm = read_real(&mut input)?;
                let raw = (read_real(&mut input)?, read_real(&mut input)?);
                let basis = (read_real(&mut input)?, read_real(&mut input)?);
                if norm < 0.0
                    || raw.0 > raw.1
                    || basis.0 > basis.1
                    || [raw.0, raw.1].iter().any(|x| x.abs() > 1e9)
                    || [basis.0, basis.1].iter().any(|x| x.abs() > 1.000001)
                    || norm > 1e12
                    || projection.iter().any(|x| x.abs() > 1e12)
                    || weights.iter().any(|x| x.abs() > 1e9)
                {
                    return Err(Error::Invalid("growth wire bounds"));
                }
                graph.basis.push(projection);
                graph.weights.push(weights);
                graph.norm.push(norm);
                graph.raw_ranges.push(raw);
                graph.basis_ranges.push(basis);
            }
        }
        if !input.is_empty() {
            return Err(Error::Invalid("growth wire tail"));
        }
        Ok(graph)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::structural::sequence::lexical_encoder::synaptic::growth::GrowthPolicy;

    #[test]
    fn checkpoint_continues_and_inheritance_does_not_copy_readout() {
        let genes = GrowthGenes {
            seed: 907,
            dimensions: 2,
            max_links: 8,
            proposals: 32,
        };
        let samples: Vec<_> = [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
            .into_iter()
            .flat_map(|a| {
                [-1.0_f32, -0.5, 0.0, 0.5, 1.0]
                    .into_iter()
                    .map(move |b| ([a, b], [a * b, a * a * b]))
            })
            .collect();
        let data: Vec<_> = samples
            .iter()
            .map(|(x, y)| (x.as_slice(), y.as_slice()))
            .collect();
        let mut graph = Graph::birth(genes).unwrap();
        assert_eq!(
            Graph::restore(&graph.checkpoint()).unwrap().checkpoint(),
            graph.checkpoint()
        );
        graph
            .develop(&data, 4, GrowthPolicy::Experience, 100_000_000, 1_000_000)
            .unwrap();
        let bytes = graph.checkpoint();
        let mut restored = Graph::restore(&bytes).unwrap();
        assert_eq!(restored.checkpoint(), bytes);
        assert_eq!(
            restored.predict(&[0.23, -0.83]).unwrap(),
            graph.predict(&[0.23, -0.83]).unwrap()
        );
        let structure = Structure::from_bytes(&graph.structure().to_bytes()).unwrap();
        let child =
            Graph::birth_from_structure(GrowthGenes { seed: 911, ..genes }, &structure).unwrap();
        assert_eq!(child.links(), graph.links());
        assert_eq!(child.predict(&[0.23, -0.83]).unwrap(), vec![0.0; 2]);
        assert!(Graph::restore(&structure.to_bytes()).is_err());
        assert!(Structure::from_bytes(&bytes).is_err());
        let mut broken = bytes.clone();
        broken[20] ^= 1;
        assert!(Graph::restore(&broken).is_err());
        assert!(Graph::restore(&bytes[..bytes.len() - 1]).is_err());
        assert!(
            Structure::new(
                2,
                vec![Link {
                    op: Op::Multiply,
                    left: 1,
                    right: 3
                }]
            )
            .is_err()
        );
        graph
            .develop(&data, 2, GrowthPolicy::Experience, 100_000_000, 1_000_000)
            .unwrap();
        restored
            .develop(&data, 2, GrowthPolicy::Experience, 100_000_000, 1_000_000)
            .unwrap();
        assert_eq!(restored.checkpoint(), graph.checkpoint());
    }
}
