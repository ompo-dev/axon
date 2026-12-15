use axon_uic::{
    cognitive_conversation_memory::{DialogueMemory, EvidenceIndex},
    cognitive_relational_tissue::Tissue,
};
use std::{
    fs,
    io::{self, BufRead, Read, Write},
};
fn read(p: &str, max: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut b = Vec::new();
    fs::File::open(p)?.take(max + 1).read_to_end(&mut b)?;
    if b.len() as u64 > max {
        return Err("budget".into());
    }
    Ok(b)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if a.len() != 3 && !(a.len() == 4 && a[3] == "--contextual") {
        return Err("tissue and memory".into());
    }
    let t = Tissue::restore(&read(&a[1], 4 * 1024 * 1024)?).map_err(|_| "invalid tissue")?;
    let m =
        DialogueMemory::restore(&read(&a[2], 8 * 1024 * 1024)?).map_err(|_| "invalid memory")?;
    let idx = if a.len() == 4 {
        EvidenceIndex::build_contextual(&m, &t)
    } else {
        EvidenceIndex::build(&m, &t)
    };
    println!("READY\t{}", m.turns().len());
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.by_ref().take(8460).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n >= 8460 && !line.ends_with('\n') {
            return Err("input budget".into());
        }
        let q = line.trim_end_matches(['\r', '\n']);
        if q == "/exit" {
            break;
        }
        if let Some((speaker, question)) = q.split_once('\t') {
            match idx.recall(speaker, question, 10) {
                Ok(v) if !v.is_empty() => println!(
                    "EVIDENCE\t{}",
                    v.iter()
                        .map(|t| t.id.as_str())
                        .collect::<Vec<_>>()
                        .join(" ")
                ),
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
