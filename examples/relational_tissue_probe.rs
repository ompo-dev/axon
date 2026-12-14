use axon_uic::cognitive_relational_tissue::{Demonstrations, Tissue};
use std::{
    collections::BTreeMap,
    fs,
    io::{self, BufRead, Read, Write},
};
fn read(path: &str, limit: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut b = Vec::new();
    fs::File::open(path)?.take(limit + 1).read_to_end(&mut b)?;
    if b.len() as u64 > limit {
        return Err("input budget".into());
    }
    Ok(b)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("tissue and programs path".into());
    }
    let t = Tissue::restore(&read(&args[1], 4 * 1024 * 1024)?).map_err(|_| "invalid tissue")?;
    let specs: BTreeMap<String, Demonstrations> =
        serde_json::from_slice(&read(&args[2], 1024 * 1024)?)?;
    if specs.len() > 128 {
        return Err("program budget".into());
    }
    let mut programs = BTreeMap::new();
    for (name, d) in specs {
        programs.insert(name, t.learn(d).map_err(|_| "invalid examples")?);
    }
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
    let mut focus = None;
    loop {
        line.clear();
        let n = r.by_ref().take(514).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n >= 514 && !line.ends_with('\n') {
            return Err("input budget".into());
        }
        let s = line.trim_end_matches(['\r', '\n']);
        if s == "/exit" {
            break;
        }
        if s == "/reset" {
            focus = None;
            println!("RESET");
        } else if let Some((name, w)) = s.split_once('\t') {
            if !name.is_empty() {
                focus = programs.get(name);
            }
            if let Some(v) = focus.and_then(|p| p.respond(w)) {
                println!("CANDIDATES\t{}", v.join(" "));
            } else {
                println!("UNKNOWN");
            }
        } else {
            println!("UNKNOWN");
        }
        io::stdout().flush()?;
    }
    Ok(())
}
