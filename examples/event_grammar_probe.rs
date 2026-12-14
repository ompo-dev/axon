use axon_uic::cognitive_event_grammar::Grammar;
use std::{
    fs,
    io::{self, BufRead, Read, Write},
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("grammar path")?;
    let mut bytes = Vec::new();
    fs::File::open(path)?.take(65537).read_to_end(&mut bytes)?;
    let g = Grammar::restore(&bytes).map_err(|_| "invalid grammar")?;
    let mut state = g.session();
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
        let s = line.trim_end_matches(['\r', '\n']);
        if s == "/exit" {
            break;
        }
        if s == "/reset" {
            state.reset();
            println!("RESET");
        } else if let Some(v) = s.strip_prefix("OBS\t") {
            match state.observe(v) {
                Ok(true) => println!("OK"),
                Ok(false) => println!("UNKNOWN"),
                Err(_) => println!("ERROR"),
            }
        } else if let Some(v) = s.strip_prefix("ASK\t") {
            match state.ask(v) {
                Ok(Some(a)) => println!("RESULT\t{a}"),
                Ok(None) => println!("UNKNOWN"),
                Err(_) => println!("ERROR"),
            }
        } else {
            println!("UNKNOWN");
        }
        io::stdout().flush()?;
    }
    Ok(())
}
