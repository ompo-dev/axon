//! JSON-lines adapter for the native bilinear matrix verifier.
use axon_uic::structural::algorithm::matrix::{Admission, Domain, Factor, MatrixProgram, multiply};
use axon_uic::structural::algorithm::tensor_geometry::{RankField, matrix_geometry};
use axon_uic::structural::algorithm::wire_geometry::{
    SharedIndex, local_restriction, shared_index_cost,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::io::{self, BufRead, Read, Write};

#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    WireCost {
        indices: Vec<SharedIndex>,
    },
    Restriction {
        source: Vec<SharedIndex>,
        target: Vec<SharedIndex>,
    },
    Geometry {
        shape: [usize; 3],
        projection: [Vec<i8>; 3],
        field: RankField,
        budget: u64,
    },
    Multiply {
        shape: [usize; 3],
        domain: Domain,
        left: Vec<i32>,
        right: Vec<i32>,
    },
    Certify {
        shape: [usize; 3],
        domain: Domain,
        factors: Vec<Factor>,
        budget: u64,
    },
    Evaluate {
        left: Vec<i32>,
        right: Vec<i32>,
    },
}

fn run(command: Command, slot: &mut Option<MatrixProgram>) -> Value {
    match command {
        Command::WireCost { indices } => match shared_index_cost(&indices) {
            Ok(receipt) => serde_json::to_value(receipt).expect("serializable receipt"),
            Err(err) => json!({"error":err.to_string()}),
        },
        Command::Restriction { source, target } => match local_restriction(&source, &target) {
            Ok(receipt) => serde_json::to_value(receipt).expect("serializable receipt"),
            Err(err) => json!({"error":err.to_string()}),
        },
        Command::Geometry {
            shape,
            projection,
            field,
            budget,
        } => match matrix_geometry(shape, &projection, field, budget) {
            Ok(receipt) => serde_json::to_value(receipt).expect("serializable receipt"),
            Err(err) => json!({"error":err.to_string()}),
        },
        Command::Multiply {
            shape,
            domain,
            left,
            right,
        } => match multiply(shape, domain, &left, &right) {
            Ok(values) => json!({"values": values}),
            Err(err) => json!({"error": err.to_string()}),
        },
        Command::Certify {
            shape,
            domain,
            factors,
            budget,
        } => match MatrixProgram::certify(shape, domain, &factors, budget) {
            Ok(Admission::Certified(program)) => {
                let reply = json!({"valid": true, "products": program.multiplication_count(),
                                       "certificate_work": program.certificate_work()});
                *slot = Some(program);
                reply
            }
            Ok(Admission::Refuted(witness)) => json!({"valid": false, "witness": witness}),
            Err(err) => json!({"error": err.to_string()}),
        },
        Command::Evaluate { left, right } => match slot {
            Some(program) => match program.evaluate(&left, &right) {
                Ok(values) => json!({"values": values}),
                Err(err) => json!({"error": err.to_string()}),
            },
            None => json!({"error": "no certified program"}),
        },
    }
}

fn main() -> io::Result<()> {
    let mut output = io::stdout().lock();
    let mut input = io::stdin().lock();
    let mut line = String::new();
    let mut slot = None;
    writeln!(output, "READY")?;
    output.flush()?;
    loop {
        line.clear();
        let size = input.by_ref().take(524289).read_line(&mut line)?;
        if size == 0 {
            return Ok(());
        }
        if size > 524288 {
            return Err(io::Error::other("input budget"));
        }
        let reply = match serde_json::from_str::<Command>(&line) {
            Ok(command) => run(command, &mut slot),
            Err(err) => json!({"error": err.to_string()}),
        };
        writeln!(output, "{reply}")?;
        output.flush()?;
    }
}
