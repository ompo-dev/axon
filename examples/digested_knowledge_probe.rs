use axon_uic::cognitive_digestion::Digestion;
use std::{
    fs,
    io::{self, BufRead, Read, Write},
    time::Instant,
};
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let path = std::env::args().nth(1).ok_or("snapshot path")?;
    let mut b = Vec::new();
    fs::File::open(path)?
        .take(4 * 1024 * 1024 + 1)
        .read_to_end(&mut b)?;
    let n = b.len();
    let d = Digestion::restore(&b).map_err(|_| "invalid snapshot")?;
    drop(b);
    println!("READY\t{}\t{}", d.len(), n);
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
        let s = line.trim();
        if s == "/exit" {
            break;
        }
        let t = Instant::now();
        if let Some((a, b)) = s.split_once('\t') {
            if let Some(v) = d.association(a, b) {
                println!("SCORE\t{v:.12}");
            } else {
                println!("UNKNOWN");
            }
        } else if let Some(v) = d.related(s) {
            println!(
                "CANDIDATES\t{}\t{}",
                t.elapsed().as_nanos(),
                v.collect::<Vec<_>>().join(" ")
            );
        } else {
            println!("UNKNOWN");
        }
        io::stdout().flush()?;
    }
    Ok(())
}
