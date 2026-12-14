use axon_uic::{
    cognitive_realization::{MAX_BYTES, Realizer},
    cognitive_semantic_graph::{Graph, GraphBank},
};
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("artifact")?;
    let mut b = Vec::new();
    File::open(path)?
        .take(MAX_BYTES as u64 + 1)
        .read_to_end(&mut b)?;
    let model = Realizer::restore(&b).map_err(|_| "artifact invalid")?;
    let parser = if let Some(path) = std::env::args().nth(2) {
        let mut bytes = Vec::new();
        File::open(path)?
            .take(axon_uic::cognitive_semantic_graph::MAX_BYTES as u64 + 1)
            .read_to_end(&mut bytes)?;
        Some(GraphBank::restore(&bytes).map_err(|_| "parser artifact invalid")?)
    } else {
        None
    };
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
        if line.trim() == "/exit" {
            break;
        }
        let value = if let Some(parser) = &parser {
            model
                .paraphrase(line.trim_end_matches(['\r', '\n']), parser)
                .ok()
                .flatten()
        } else {
            serde_json::from_str::<Graph>(&line)
                .ok()
                .and_then(|g| model.realize(&g).ok().flatten())
        };
        println!("{}", serde_json::to_string(&value)?);
        io::stdout().flush()?;
    }
    Ok(())
}
