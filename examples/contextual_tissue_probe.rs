use axon_uic::cognitive_contextual_tissue::{ARTIFACT_BYTES, ContextualTissue};
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("artifact")?;
    let mut b = Vec::new();
    File::open(path)?
        .take(ARTIFACT_BYTES as u64 + 1)
        .read_to_end(&mut b)?;
    let tissue = ContextualTissue::restore(&b).map_err(|_| "invalid artifact")?;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    println!("READY");
    io::stdout().flush()?;
    loop {
        line.clear();
        let n = input.by_ref().take(32769).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n > 32768 {
            return Err("budget".into());
        }
        let line = line.trim_end_matches(['\r', '\n']);
        if line == "/exit" {
            break;
        }
        let out = (|| {
            let (a, b): (String, String) = serde_json::from_str(line).ok()?;
            tissue.similarity(&a, &b).ok()?
        })();
        println!("{}", serde_json::to_string(&out)?);
        io::stdout().flush()?;
    }
    Ok(())
}
