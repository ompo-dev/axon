use axon_uic::cognitive_semantic_graph::{GraphBank, MAX_BYTES};
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("graph artifact path")?;
    let bind = std::env::args().any(|v| v == "--bind");
    let mut b = Vec::new();
    File::open(path)?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut b)?;
    let bank = GraphBank::restore(&b).map_err(|_| "invalid graph artifact")?;
    drop(b);
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = input.by_ref().take(8193).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n > 8192 {
            return Err("budget".into());
        }
        let text = line.trim_end_matches(['\r', '\n']);
        if text == "/exit" {
            break;
        }
        if bind {
            let response = (|| {
                let input: serde_json::Value = serde_json::from_str(text).ok()?;
                let source = input.get("statement")?.as_str()?;
                let query = input.get("question")?.as_str()?;
                let s = bank.parse(source).ok()??;
                let q = bank.parse(query).ok()??;
                let answer = s.bind_unique(&q).ok()??;
                Some(
                    serde_json::json!({"position":answer.source_position,"lemma":answer.lemma,"surface":source.split_whitespace().nth(answer.source_position)?}),
                )
            })();
            println!("{}", serde_json::to_string(&response)?);
        } else {
            match bank.parse(text) {
                Ok(v) => println!("{}", serde_json::to_string(&v)?),
                Err(_) => println!("null"),
            }
        };
        io::stdout().flush()?;
    }
    Ok(())
}
