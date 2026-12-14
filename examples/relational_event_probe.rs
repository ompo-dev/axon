use axon_uic::cognitive_event_grammar::{Grammar, ProjectionProgram, RelationalProgram};
use std::{
    fs,
    io::{self, BufRead, Read, Write},
};
fn read(p: &str) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut b = Vec::new();
    fs::File::open(p)?.take(65537).read_to_end(&mut b)?;
    Ok(b)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if !(3..=4).contains(&a.len()) {
        return Err("parent and program paths".into());
    }
    let g = Grammar::restore(&read(&a[1])?).map_err(|_| "parent")?;
    let p = RelationalProgram::restore(&read(&a[2])?).map_err(|_| "program")?;
    let mut s = p.session(&g);
    let projections = if a.len() == 4 {
        Some(ProjectionProgram::restore(&read(&a[3])?).map_err(|_| "projection program")?)
    } else {
        None
    };
    if let Some(ref p) = projections {
        s = s.with_projections(p);
    }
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
        } else if let Some(v) = q.strip_prefix("PROJECT\t") {
            match s.projection(v) {
                Ok(Some((a, b))) => println!("PROJECT\t{}\t{a}", u8::from(b)),
                Ok(None) => println!("UNKNOWN"),
                Err(_) => println!("ERROR"),
            }
        } else if let Some(v) = q.strip_prefix("ASK\t") {
            match s.ask(v) {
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
