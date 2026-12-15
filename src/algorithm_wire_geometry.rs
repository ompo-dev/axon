//! Planar cost of independent shared indices as in Arithmetic tensor geometry.
use super::Error;
use serde::{Deserialize, Serialize};

type Point = [i32; 2];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SharedIndex {
    pub sites: Vec<Point>,
    pub cardinality: u64,
}

#[derive(Serialize)]
pub struct IndexCost {
    pub hull: Vec<Point>,
    pub edge_squares: Vec<String>,
    pub cost: f64,
}

#[derive(Serialize)]
pub struct DyadicInterval {
    #[serde(serialize_with = "decimal")]
    pub lower: u128,
    #[serde(serialize_with = "decimal")]
    pub upper: u128,
    pub fractional_bits: u32,
}

fn decimal<S: serde::Serializer>(value: &u128, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.serialize_str(&value.to_string())
}

#[derive(Serialize)]
pub struct GeometryCost {
    pub total: f64,
    pub twice_exact: Option<u64>,
    pub bounds: DyadicInterval,
    pub indices: Vec<IndexCost>,
}

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Restriction {
    Obstructed,
    Inconclusive,
}

#[derive(Serialize)]
pub struct RestrictionReceipt {
    pub source: GeometryCost,
    pub target: GeometryCost,
    pub verdict: Restriction,
}

fn turn(a: Point, b: Point, c: Point) -> i128 {
    let dx = |p: Point| i128::from(p[0]) - i128::from(a[0]);
    let dy = |p: Point| i128::from(p[1]) - i128::from(a[1]);
    dx(b) * dy(c) - dy(b) * dx(c)
}

fn hull(points: &[Point]) -> Vec<Point> {
    fn chain(points: impl Iterator<Item = Point>) -> Vec<Point> {
        let mut chain: Vec<Point> = Vec::new();
        for point in points {
            while chain.len() >= 2
                && turn(chain[chain.len() - 2], chain[chain.len() - 1], point) <= 0
            {
                chain.pop();
            }
            chain.push(point);
        }
        chain
    }
    let mut sorted = points.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    if sorted.len() <= 1 {
        return sorted;
    }
    let mut lower = chain(sorted.iter().copied());
    let mut upper = chain(sorted.iter().rev().copied());
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

const BITS: u32 = 24;

/// Integer inclusion bounds for log2(d), in units of 2^-BITS.
/// The normalized interval is squared outward to extract each binary digit.
fn log_interval(d: u64) -> [u128; 2] {
    let integer = d.ilog2();
    let mut prefix = u128::from(integer) << BITS;
    if d.is_power_of_two() {
        return [prefix, prefix];
    }
    const UNIT: u128 = 1 << 60;
    let numerator = u128::from(d) * UNIT;
    let divisor = 1 << integer;
    let mut low = numerator / divisor;
    let mut high = numerator.div_ceil(divisor);
    for bit in (0..BITS).rev() {
        low = low * low / UNIT;
        high = (high * high).div_ceil(UNIT);
        if low >= 2 * UNIT {
            prefix += 1 << bit;
            low /= 2;
            high = high.div_ceil(2);
        } else if high >= 2 * UNIT {
            return [prefix, prefix + (2 << bit)];
        }
    }
    [prefix, prefix + 1]
}

pub fn shared_index_cost(indices: &[SharedIndex]) -> Result<GeometryCost, Error> {
    if indices.len() > 128
        || indices
            .iter()
            .any(|s| s.sites.is_empty() || s.sites.len() > 128 || s.cardinality == 0)
    {
        return Err(Error::Invalid("shared index geometry bounds"));
    }
    let mut receipt = GeometryCost {
        total: 0.0,
        twice_exact: Some(0),
        bounds: DyadicInterval {
            lower: 0,
            upper: 0,
            fractional_bits: 2 * BITS + 1,
        },
        indices: Vec::with_capacity(indices.len()),
    };
    for index in indices {
        let hull = hull(&index.sites);
        // A segment has two directed boundary edges. A point has length zero.
        let squares: Vec<u128> = hull
            .iter()
            .zip(hull.iter().cycle().skip(1))
            .map(|(a, b)| {
                let dx = i128::from(a[0]) - i128::from(b[0]);
                let dy = i128::from(a[1]) - i128::from(b[1]);
                (dx * dx + dy * dy) as u128
            })
            .collect();

        let bits = (index.cardinality as f64).log2();
        let cost = squares.iter().map(|&s| (s as f64).sqrt()).sum::<f64>() * bits / 2.0;
        let [bits_lo, bits_hi] = log_interval(index.cardinality);
        for &square in &squares {
            // Squared distances have at most 65 bits for i32 coordinates.
            let scaled = square << (2 * BITS);
            let lower = scaled.isqrt();
            let upper = lower + u128::from(lower * lower < scaled);
            receipt.bounds.lower += lower * bits_lo;
            receipt.bounds.upper += upper * bits_hi;
        }
        if let Some(acc) = receipt.twice_exact {
            let twice = if hull.len() < 2 || index.cardinality == 1 {
                Some(0)
            } else if index.cardinality.is_power_of_two() {
                squares
                    .iter()
                    .try_fold(0u64, |length, &square| {
                        let root = square.isqrt();
                        (root * root == square).then_some(length + root as u64)
                    })
                    .map(|length| length * u64::from(index.cardinality.ilog2()))
            } else {
                None
            };
            receipt.twice_exact = twice.map(|v| v + acc);
        }
        receipt.total += cost;
        receipt.indices.push(IndexCost {
            hull,
            edge_squares: squares.iter().map(u128::to_string).collect(),
            cost,
        });
    }
    Ok(receipt)
}

/// Applies the monotonicity obstruction to local linear restrictions at
/// fixed sites. Rounded costs never determine the verdict.
pub fn local_restriction(
    source: &[SharedIndex],
    target: &[SharedIndex],
) -> Result<RestrictionReceipt, Error> {
    let source = shared_index_cost(source)?;
    let target = shared_index_cost(target)?;
    let verdict = if target.bounds.lower > source.bounds.upper {
        Restriction::Obstructed
    } else {
        Restriction::Inconclusive
    };
    Ok(RestrictionReceipt {
        source,
        target,
        verdict,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cost_uses_hull_and_never_certifies_from_rounded_comparison() {
        let rectangle = SharedIndex {
            sites: vec![[4, 0], [0, 3], [0, 0], [4, 3], [1, 1], [4, 0]],
            cardinality: 8,
        };
        let line = SharedIndex {
            sites: vec![[0, 0], [4, 3], [8, 6]],
            cardinality: 4,
        };
        let irrational = || SharedIndex {
            sites: vec![[0, 0], [3, 3]],
            cardinality: 3,
        };
        let result = local_restriction(&[line], &[rectangle]).unwrap();
        assert_eq!(result.source.twice_exact, Some(40));
        assert_eq!(result.target.twice_exact, Some(42));
        assert_eq!(result.verdict, Restriction::Obstructed);
        let bounds = local_restriction(&[], &[irrational()]).unwrap();
        assert_eq!(bounds.target.twice_exact, None);
        assert_eq!(bounds.verdict, Restriction::Obstructed);
        assert_eq!(
            local_restriction(&[irrational()], &[irrational()])
                .unwrap()
                .verdict,
            Restriction::Inconclusive
        );
        for d in (1..=1024).chain([1 << 63, u64::MAX]) {
            let [lo, hi] = log_interval(d);
            let actual = (d as f64).log2() * ((1u64 << BITS) as f64);
            assert!(lo as f64 <= actual && actual <= hi as f64);
            assert!(hi - lo <= 2);
        }
    }

    #[test]
    fn extreme_integer_coordinates_keep_exact_distances() {
        let index = SharedIndex {
            sites: vec![
                [i32::MIN, i32::MIN],
                [i32::MAX, i32::MIN],
                [i32::MAX, i32::MAX],
            ],
            cardinality: u64::MAX,
        };
        let result = shared_index_cost(&[index]).unwrap();
        assert_eq!(result.indices[0].hull.len(), 3);
        assert!(result.total.is_finite());
        assert_eq!(result.twice_exact, None);
    }
}
