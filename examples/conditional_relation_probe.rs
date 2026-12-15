use axon_uic::cognitive_relational_tissue::{ConditionalDemonstrations, Tissue};
use axon_uic::cognitive_semantic_frames::FrameBank;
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
    if !(3..=4).contains(&args.len()) {
        return Err("tissue and programs".into());
    }
    let t = Tissue::restore(&read(&args[1], 4 * 1024 * 1024)?).map_err(|_| "tissue")?;
    let ds: BTreeMap<String, ConditionalDemonstrations> =
        serde_json::from_slice(&read(&args[2], 1024 * 1024)?)?;
    if ds.len() > 128 {
        return Err("program budget".into());
    }
    let mut programs = BTreeMap::new();
    for (name, d) in ds {
        programs.insert(name, t.learn_conditional(d).map_err(|_| "demonstrations")?);
    }
    let frames = if args.len() == 4 {
        Some(FrameBank::restore(&read(&args[3], 1024 * 1024)?).map_err(|_| "frames")?)
    } else {
        None
    };
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.by_ref().take(8201).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n >= 8201 && !line.ends_with('\n') {
            return Err("input budget".into());
        }
        let s = line.trim_end_matches(['\r', '\n']);
        if s == "/exit" {
            break;
        }
        if let Some((mode, text)) = s.split_once('\t')
            && matches!(mode, "FRAME" | "ASK")
            && let Some(f) = &frames
            && let Ok(Some((relation, subject))) = f.parse(text)
        {
            if mode == "FRAME" {
                println!("FRAME\t{relation}\t{subject}");
                io::stdout().flush()?;
                continue;
            }
            if let Some(v) = programs.get(&relation).and_then(|p| p.rank(&subject, true)) {
                println!("PROPOSALS\t{relation}\t{subject}\t{}", v.join(" "));
                io::stdout().flush()?;
                continue;
            }
        }
        if let Some((name, word)) = s.split_once('\t')
            && let Some((mode, relation)) = name.split_once(':')
            && matches!(mode, "selected" | "conditional")
            && let Some(v) = programs
                .get(relation)
                .and_then(|p| p.rank(word, mode == "selected"))
        {
            println!("CANDIDATES\t{}", v.join(" "));
            io::stdout().flush()?;
            continue;
        }
        println!("UNKNOWN");
        io::stdout().flush()?;
    }
    Ok(())
}
