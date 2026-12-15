//! Bounded verification and execution of a small bilinear matrix program.
use super::{Error, Meter};
use serde::{Deserialize, Serialize};

type Linear = Vec<(usize, i8)>;
pub type Factor = [Vec<i8>; 3];

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Domain {
    Integers,
    F2,
}

impl Domain {
    fn reduce(self, value: i128) -> i128 {
        match self {
            Self::Integers => value,
            Self::F2 => value.rem_euclid(2),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Witness {
    pub a: usize,
    pub b: usize,
    pub output: usize,
    pub expected: i64,
    pub actual: i64,
}

pub enum Admission {
    Certified(MatrixProgram),
    Refuted(Witness),
}

pub struct MatrixProgram {
    sizes: [usize; 3],
    domain: Domain,
    terms: Vec<[Linear; 3]>,
    certificate_work: u64,
}

pub(super) fn sizes([m, k, n]: [usize; 3]) -> Result<[usize; 3], Error> {
    if [m, k, n].iter().any(|d| !(1..=8).contains(d)) {
        return Err(Error::Invalid("bilinear matrix dimensions"));
    }
    Ok([m * k, k * n, m * n])
}

impl MatrixProgram {
    pub fn certify(
        shape: [usize; 3],
        domain: Domain,
        factors: &[Factor],
        budget: u64,
    ) -> Result<Admission, Error> {
        let sizes @ [a_len, b_len, c_len] = sizes(shape)?;
        if factors.is_empty() || factors.len() > 512 || budget > 10_000_000 {
            return Err(Error::Invalid("bilinear matrix program bounds"));
        }

        let mut meter = Meter::new(budget);
        let table_len = a_len * b_len * c_len;
        meter.charge(table_len as u64)?;
        let mut coefficients = vec![0i64; table_len];
        let mut terms = Vec::with_capacity(factors.len());
        for factor in factors {
            if factor.each_ref().map(Vec::len) != sizes {
                return Err(Error::Invalid("bilinear factor shape"));
            }
            meter.charge(sizes.iter().sum::<usize>() as u64)?;
            let term = factor.each_ref().map(|coefficients| {
                coefficients
                    .iter()
                    .enumerate()
                    .filter_map(|(i, &w)| {
                        let w = domain.reduce(i128::from(w)) as i8;
                        (w != 0).then_some((i, w))
                    })
                    .collect::<Linear>()
            });
            let [left, right, output] = &term;
            if [left, right, output].iter().any(|part| part.is_empty()) {
                return Err(Error::Invalid("zero bilinear factor"));
            }
            meter.charge((left.len() * right.len() * output.len()) as u64)?;
            for &(i, u) in left {
                for &(j, v) in right {
                    let offset = (i * b_len + j) * c_len;
                    let uv = i64::from(u) * i64::from(v);
                    for &(p, w) in output {
                        coefficients[offset + p] += uv * i64::from(w);
                    }
                }
            }
            terms.push(term);
        }
        let [_, k, n] = shape;
        meter.charge(table_len as u64)?;
        for (offset, coefficient) in coefficients.into_iter().enumerate() {
            let output = offset % c_len;
            let a = offset / c_len / b_len;
            let b = offset / c_len % b_len;
            let expected = i64::from(a % k == b / n && output == a / k * n + b % n);
            let actual = domain.reduce(i128::from(coefficient)) as i64;
            if actual != expected {
                return Ok(Admission::Refuted(Witness {
                    a,
                    b,
                    output,
                    expected,
                    actual,
                }));
            }
        }
        Ok(Admission::Certified(Self {
            sizes,
            domain,
            terms,
            certificate_work: meter.work,
        }))
    }

    pub fn multiplication_count(&self) -> usize {
        self.terms.len()
    }

    pub fn certificate_work(&self) -> u64 {
        self.certificate_work
    }

    pub fn evaluate(&self, left: &[i32], right: &[i32]) -> Result<Vec<i64>, Error> {
        let [a_len, b_len, c_len] = self.sizes;
        if left.len() != a_len || right.len() != b_len {
            return Err(Error::Invalid("bilinear matrix input shape"));
        }

        // With the admitted dimensions, rank and i8 coefficients, intermediate
        // values from i32 inputs fit in i128, even when cancellation is delayed.
        let linear = |coefficients: &Linear, input: &[i32]| {
            coefficients
                .iter()
                .map(|&(i, w)| i128::from(w) * i128::from(input[i]))
                .sum::<i128>()
        };
        let mut result = vec![0i128; c_len];
        for [u, v, w] in &self.terms {
            let product = linear(u, left) * linear(v, right);
            for &(p, coeff) in w {
                result[p] += product * i128::from(coeff);
            }
        }
        finish(result, self.domain)
    }
}

pub fn multiply(
    shape: [usize; 3],
    domain: Domain,
    left: &[i32],
    right: &[i32],
) -> Result<Vec<i64>, Error> {
    let [a_len, b_len, c_len] = sizes(shape)?;
    if left.len() != a_len || right.len() != b_len {
        return Err(Error::Invalid("bilinear matrix input shape"));
    }
    let [m, k, n] = shape;
    let mut result = vec![0i128; c_len];
    for i in 0..m {
        for j in 0..k {
            let a = i128::from(left[i * k + j]);
            for p in 0..n {
                result[i * n + p] += a * i128::from(right[j * n + p]);
            }
        }
    }
    finish(result, domain)
}

fn finish(values: Vec<i128>, domain: Domain) -> Result<Vec<i64>, Error> {
    values
        .into_iter()
        .map(|v| {
            i64::try_from(domain.reduce(v)).map_err(|_| Error::Invalid("matrix result overflow"))
        })
        .collect()
}
