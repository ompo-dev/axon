//! Executes a frozen acquired language on an official SCAN test split.
use axon_uic::cognitive_language::Language;
use std::{
    fs,
    io::{self, BufRead, Read, Write},
    time::Instant,
};
fn serve(l: &Language) -> Result<(), Box<dyn std::error::Error>> {
    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut line = String::new();
    println!("READY");
    io::stdout().flush()?;
    loop {
        line.clear();
        let n = reader.by_ref().take(514).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if !line.ends_with('\n') && n >= 514 {
            return Err("input budget".into());
        }
        let cmd = line.trim_end_matches(['\r', '\n']);
        if cmd == "/exit" {
            break;
        }
        match l.parse(cmd) {
            Ok(Some(v)) => println!(
                "RESULT\t{}",
                v.iter()
                    .map(|&j| l.symbols()[j as usize].as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            ),
            Ok(None) => println!("ABSTAIN"),
            Err(_) => println!("ERROR"),
        };
        io::stdout().flush()?;
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 3 {
        return Err("model and test file or --serve required".into());
    }
    let model = fs::read(&args[1])?;
    let l = Language::restore(&model).map_err(|_| "invalid model")?;
    if args[2] == "--serve" {
        return serve(&l);
    }
    let mut data = String::new();
    fs::File::open(&args[2])?
        .take(8_000_001)
        .read_to_string(&mut data)?;
    if data.len() > 8_000_000 {
        return Err("dataset budget".into());
    }
    let (mut n, mut correct, mut accepted) = (0, 0, 0);
    let mut times = Vec::new();
    for line in data.lines() {
        let (a, b) = line.split_once(" OUT: ").ok_or("row")?;
        let a = a.strip_prefix("IN: ").ok_or("input")?.trim();
        let t = Instant::now();
        let p = l.parse(a).map_err(|_| "parse budget")?;
        times.push(t.elapsed().as_nanos());
        n += 1;
        if let Some(v) = p {
            accepted += 1;
            correct += usize::from(
                v.iter()
                    .map(|&j| l.symbols()[j as usize].as_str())
                    .eq(b.split_whitespace()),
            );
        }
    }
    times.sort_unstable();
    if n == 0 {
        return Err("empty dataset".into());
    }
    println!(
        "{{\"model_bytes\":{},\"test\":{n},\"correct\":{correct},\"accepted\":{accepted},\"median_ns\":{},\"p95_ns\":{}}}",
        model.len(),
        times[n / 2],
        times[n * 95 / 100]
    );
    Ok(())
}
