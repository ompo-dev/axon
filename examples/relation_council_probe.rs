use axon_uic::cognitive_entailment::{Learner, RelationCouncil};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
};
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Predict { premise: String, hypothesis: String },
    Feedback { ticket: u64, label: u8 },
    Snapshot,
    Exit,
}
fn read(path: &str, max: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut b = Vec::new();
    File::open(path)?.take(max + 1).read_to_end(&mut b)?;
    if b.len() as u64 > max {
        return Err("budget".into());
    }
    Ok(b)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if !(5..=6).contains(&a.len()) {
        return Err("global/contextual lexical ordered aligned [snapshot]".into());
    }
    let contextual = match a[1].as_str() {
        "global" => false,
        "contextual" => true,
        _ => return Err("mode".into()),
    };
    let load = |p: &str| -> Result<Learner, Box<dyn std::error::Error>> {
        Learner::restore(&read(p, 65536)?).map_err(|_| "model".into())
    };
    let models = [load(&a[2])?, load(&a[3])?, load(&a[4])?];
    let mut c = if a.len() == 6 {
        RelationCouncil::restore(models.each_ref(), contextual, &read(&a[5], 4096)?)
    } else {
        RelationCouncil::new(models.each_ref(), contextual)
    }
    .map_err(|_| "council")?;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    println!("READY");
    io::stdout().flush()?;
    loop {
        line.clear();
        let n = input.by_ref().take(65537).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n > 65536 {
            return Err("input budget".into());
        }
        let v = match serde_json::from_str::<Command>(&line) {
            Ok(Command::Exit) => break,
            Ok(Command::Predict {
                premise,
                hypothesis,
            }) => match c.predict(premise, hypothesis) {
                Ok(v) => json!(v),
                Err(_) => json!({"error":"prediction rejected"}),
            },
            Ok(Command::Feedback { ticket, label }) => match c.feedback(ticket, label) {
                Ok(v) => json!(v),
                Err(_) => json!({"error":"feedback rejected"}),
            },
            Ok(Command::Snapshot) => match c.snapshot() {
                Ok(v) => json!(v),
                Err(_) => json!({"error":"snapshot rejected"}),
            },
            Err(_) => json!({"error":"invalid command"}),
        };
        println!("{}", serde_json::to_string(&v)?);
        io::stdout().flush()?;
    }
    Ok(())
}
