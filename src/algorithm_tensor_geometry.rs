//! First Koszul flattening of the matrix multiplication tensor after
//! a linear projection of its first factor to three dimensions.
use super::{Error, Meter, matrix::sizes};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RankField {
    F2,
    Prime65521,
}

impl RankField {
    fn modulus(self) -> i64 {
        match self {
            Self::F2 => 2,
            Self::Prime65521 => 65521,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct GeometryReceipt {
    pub coefficient_field: RankField,
    pub ordinary_flattening_ranks: [usize; 3],
    pub koszul_shape: [usize; 2],
    pub koszul_rank: usize,
    pub border_rank_at_least: usize,
    pub work: u64,
}

pub fn matrix_geometry(
    shape: [usize; 3],
    projection: &[Vec<i8>; 3],
    field: RankField,
    budget: u64,
) -> Result<GeometryReceipt, Error> {
    let ordinary @ [a_len, b_len, c_len] = sizes(shape)?;
    if projection.each_ref().map(Vec::len) != [a_len; 3] || budget > 10_000_000 {
        return Err(Error::Invalid("Koszul projection bounds"));
    }
    let [m, k, n] = shape;
    let mut meter = Meter::new(budget);
    let (height, width) = (3 * c_len, 3 * b_len);
    meter.charge((height * width + 6 * m * k * n) as u64)?;
    let mut matrix = vec![0; height * width];
    let p = field.modulus();
    let wedge = [(0, 1), (0, 2), (1, 2)];
    // Each support entry of M contracts one coefficient of the projection
    // with e_i wedge e_j. The order (01, 02, 12) fixes the signs.
    for i in 0..m {
        for j in 0..k {
            let a = i * k + j;
            for t in 0..n {
                let b = j * n + t;
                let c = i * n + t;
                for (r, &(u, v)) in wedge.iter().enumerate() {
                    let offset = (r * c_len + c) * width + b;
                    matrix[offset + v * b_len] += i64::from(projection[u][a]);
                    matrix[offset + u * b_len] -= i64::from(projection[v][a]);
                }
            }
        }
    }
    for x in &mut matrix {
        *x = x.rem_euclid(p);
    }
    let rank = rank(matrix, width, height, p, &mut meter)?;
    Ok(GeometryReceipt {
        coefficient_field: field,
        // In each ordinary flattening, the tensor's nonempty rows have
        // disjoint support and a unit pivot, over either coefficient field.
        ordinary_flattening_ranks: ordinary,
        koszul_shape: [height, width],
        koszul_rank: rank,
        // A decomposable term maps to a matrix of rank at most two.
        border_rank_at_least: rank.div_ceil(2).max(*ordinary.iter().max().unwrap()),
        work: meter.work,
    })
}

fn rank(
    mut matrix: Vec<i64>,
    width: usize,
    height: usize,
    prime: i64,
    meter: &mut Meter,
) -> Result<usize, Error> {
    let mut used = 0;
    for col in 0..width {
        meter.charge((height - used) as u64)?;
        let Some(pivot_row) = (used..height).find(|&r| matrix[r * width + col] != 0) else {
            continue;
        };
        for j in col..width {
            matrix.swap(pivot_row * width + j, used * width + j);
        }
        let (upper, rest) = matrix.split_at_mut((used + 1) * width);
        let pivot = &upper[used * width + col..];
        for row in rest.chunks_exact_mut(width) {
            let factor = row[col];
            if factor != 0 {
                meter.charge((width - col) as u64)?;
                for (v, &u) in row[col..].iter_mut().zip(pivot) {
                    *v = (pivot[0] * *v - factor * u).rem_euclid(prime);
                }
            }
        }
        used += 1;
        if used == height {
            return Ok(used);
        }
    }
    Ok(used)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn koszul_bound_detects_noncommutation_and_respects_characteristic() {
        let identity = vec![1, 0, 0, 1];
        let swap = vec![0, 1, 1, 0];
        let distinct = [identity.clone(), vec![0, 0, 0, 1], swap.clone()];
        let even = [identity, vec![0, 0, 0, 2], swap];
        for (field, expected) in [(RankField::F2, 8), (RankField::Prime65521, 12)] {
            let r = matrix_geometry([2; 3], &even, field, 500_000).unwrap();
            assert_eq!(r.koszul_rank, expected);
        }
        let r = matrix_geometry([2; 3], &distinct, RankField::F2, 500_000).unwrap();
        assert_eq!(r.koszul_rank, 12);
        assert_eq!(r.border_rank_at_least, 6);
        assert!(matrix_geometry([2; 3], &distinct, RankField::F2, 1).is_err());
    }
}
