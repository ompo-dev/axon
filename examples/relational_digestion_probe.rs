use axon_uic::cognitive_digestion::Relations;
use std::{
    fs,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("snapshot path")?;
    let mut b = Vec::new();
    fs::File::open(path)?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut b)?;
    let graph = Relations::restore(&b).map_err(|_| "invalid snapshot")?;
    drop(b);
    let mut session = graph.session();
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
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
            session.reset();
            println!("RESET");
        } else if let Some((relation, subject)) = s.split_once('\t') {
            match session.query((!relation.is_empty()).then_some(relation), subject) {
                Some(v) => println!("CANDIDATES\t{}", v.join(" ")),
                None => println!("UNKNOWN"),
            }
        } else {
            println!("UNKNOWN");
        }
        io::stdout().flush()?;
    }
    Ok(())
}
