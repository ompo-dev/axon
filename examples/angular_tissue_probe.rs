use axon_uic::cognitive_angular_tissue::AngularTissue;
use serde::Deserialize;
use serde_json::json;
use std::{
    fs::File,
    io::{self, BufRead, Read, Write},
};
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Query {
    Word { left: String, right: String },
    Sentence { left: String, right: String },
    Exit,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 2 {
        return Err("angular tissue file".into());
    }
    let mut b = Vec::new();
    File::open(&args[1])?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut b)?;
    let t = AngularTissue::restore(&b).map_err(|_| "invalid tissue")?;
    drop(b);
    println!("READY\t{}", t.len());
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = input.by_ref().take(65537).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n > 65536 {
            return Err("input budget".into());
        }
        let r = match serde_json::from_str::<Query>(&line) {
            Ok(Query::Exit) => break,
            Ok(Query::Word { left, right }) => json!({"distance":t.distance(&left,&right)}),
            Ok(Query::Sentence { left, right }) => match t.similarity(&left, &right) {
                Ok(v) => json!({"similarity":v}),
                Err(_) => json!({"error":"budget"}),
            },
            Err(_) => json!({"error":"invalid request"}),
        };
        println!("{r}");
        io::stdout().flush()?;
    }
    Ok(())
}
