use axon_uic::cognitive_semantic_graph::{GraphBank, MAX_BYTES};
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("graph artifact path")?;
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
        match bank.parse(text) {
            Ok(v) => println!("{}", serde_json::to_string(&v)?),
            Err(_) => println!("null"),
        };
        io::stdout().flush()?;
    }
    Ok(())
}
