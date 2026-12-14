use axon_uic::cognitive_event_grammar::JoinProgram;
use std::{
    fs,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("program path")?;
    let mut b = Vec::new();
    fs::File::open(path)?.take(65537).read_to_end(&mut b)?;
    let p = JoinProgram::restore(&b).map_err(|_| "invalid program")?;
    let mut s = p.session();
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
    println!("READY");
    io::stdout().flush()?;
    loop {
        line.clear();
        let n = r.by_ref().take(4105).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n >= 4105 && !line.ends_with('\n') {
            return Err("input budget".into());
        }
        let q = line.trim_end_matches(['\r', '\n']);
        if q == "/exit" {
            break;
        }
        if q == "/reset" {
            s.reset();
            println!("RESET");
        } else if let Some(v) = q.strip_prefix("OBS\t") {
            match s.observe(v) {
                Ok(true) => println!("OK"),
                Ok(false) => println!("UNKNOWN"),
                Err(_) => println!("ERROR"),
            }
        } else if let Some(v) = q.strip_prefix("ASK\t") {
            match s.ask(v) {
                Ok(a) if !a.is_empty() => println!("CANDIDATES\t{}", a.join(" ")),
                Ok(_) => println!("UNKNOWN"),
                Err(_) => println!("ERROR"),
            }
        } else {
            println!("UNKNOWN");
        }
        io::stdout().flush()?;
    }
    Ok(())
}
