//! Experimental bounded interpreter for inherited executable expressions.
//! Not the production integer/numeric VM. No external calls or mutation.
use serde::Deserialize;
use std::{error::Error, fs::File, io::Read, time::Instant};

#[derive(Clone, Copy, Deserialize)]
#[serde(tag = "op", rename_all = "lowercase", deny_unknown_fields)]
enum Node {
    Input { index: usize },
    Sin { a: usize },
    Cos { a: usize },
    Tanh { a: usize },
    Softsign { a: usize },
    Square { a: usize },
    Add { a: usize, b: usize },
    Mul { a: usize, b: usize },
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Term {
    node: usize,
    weight: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Model {
    nodes: Vec<Node>,
    terms: Vec<Term>,
    bias: f64,
}
impl Model {
    fn validate(&self) -> Result<(), &'static str> {
        if self.nodes.len() > 128 || self.terms.len() > 16 || !self.bias.is_finite() {
            return Err("model budget or bias");
        }
        for (i, n) in self.nodes.iter().enumerate() {
            let ok = match *n {
                Node::Input { index } => index < 4,
                Node::Sin { a }
                | Node::Cos { a }
                | Node::Tanh { a }
                | Node::Softsign { a }
                | Node::Square { a } => a < i,
                Node::Add { a, b } | Node::Mul { a, b } => a < i && b < i,
            };
            if !ok {
                return Err("invalid node dependency");
            }
        }
        if self
            .terms
            .iter()
            .any(|t| t.node >= self.nodes.len() || !t.weight.is_finite())
        {
            return Err("invalid readout");
        }
        Ok(())
    }
    fn evaluate(&self, x: [f64; 4]) -> Result<f64, &'static str> {
        if x.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite input");
        }
        let mut v = [0_f64; 128];
        for (i, n) in self.nodes.iter().enumerate() {
            v[i] = match *n {
                Node::Input { index } => x[index],
                Node::Sin { a } => v[a].sin(),
                Node::Cos { a } => v[a].cos(),
                Node::Tanh { a } => v[a].tanh(),
                Node::Softsign { a } => v[a] / (1. + v[a].abs()),
                Node::Square { a } => v[a] * v[a],
                Node::Add { a, b } => v[a] + v[b],
                Node::Mul { a, b } => v[a] * v[b],
            };
            if !v[i].is_finite() {
                return Err("nonfinite intermediate");
            }
        }
        let y = self
            .terms
            .iter()
            .fold(self.bias, |s, t| s + t.weight * v[t.node]);
        if !y.is_finite() {
            return Err("nonfinite output");
        }
        Ok(y)
    }
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    model: Model,
    inputs: Vec<[f64; 4]>,
    reference: Vec<f64>,
}
fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).ok_or("fixture required")?;
    let f = File::open(path)?;
    if f.metadata()?.len() > 4 * 1024 * 1024 {
        return Err("fixture budget".into());
    }
    let rows: Vec<Fixture> = serde_json::from_reader(f.take(4 * 1024 * 1024 + 1))?;
    if rows.len() != 70 {
        return Err("fixture model count".into());
    }
    let start = Instant::now();
    let mut count = 0;
    let mut max = 0_f64;
    let mut max_nodes = 0;
    for row in &rows {
        row.model.validate()?;
        max_nodes = max_nodes.max(row.model.nodes.len());
        if row.inputs.len() != 64 || row.reference.len() != 64 {
            return Err("fixture observation count".into());
        }
        for (&x, &y) in row.inputs.iter().zip(&row.reference) {
            if !y.is_finite() {
                return Err("nonfinite reference".into());
            }
            let p = row.model.evaluate(x)?;
            max = max.max((p - y).abs());
            count += 1;
        }
    }
    if max > 1e-7 {
        return Err("numerical parity failed".into());
    }
    // Negative contracts: self/future dependencies, invalid input, infinity.
    let bad = Model {
        nodes: vec![Node::Square { a: 0 }],
        terms: vec![],
        bias: 0.,
    };
    assert!(bad.validate().is_err());
    let bad = Model {
        nodes: vec![Node::Input { index: 4 }],
        terms: vec![],
        bias: 0.,
    };
    assert!(bad.validate().is_err());
    assert!(rows[0].model.evaluate([f64::INFINITY, 0., 0., 0.]).is_err());
    println!(
        "{}",
        serde_json::json!({"models":rows.len(),"evaluations":count,"max_nodes":max_nodes,"max_delta":max,"elapsed_ms":start.elapsed().as_secs_f64()*1000.,"negative_contracts":3})
    );
    Ok(())
}
