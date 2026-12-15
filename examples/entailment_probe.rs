use axon_uic::{
    cognitive_angular_tissue::AngularTissue,
    cognitive_entailment::{Learner, Mode},
};
use serde::Deserialize;
use serde_json::json;
use std::{
    fs,
    io::{self, BufRead, Read, Write},
    path::Path,
};
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Learn {
        premise: String,
        hypothesis: String,
        label: u8,
    },
    LearnDistribution {
        premise: String,
        hypothesis: String,
        target: [f32; 3],
    },
    Predict {
        premise: String,
        hypothesis: String,
    },
    Save,
    Exit,
}
fn read(p: &Path, max: u64) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    let mut b = Vec::new();
    fs::File::open(p)?.take(max + 1).read_to_end(&mut b)?;
    if b.len() as u64 > max {
        return Err("budget".into());
    }
    Ok(b)
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 4 {
        return Err("mode checkpoint tissue".into());
    }
    let mode = match args[1].as_str() {
        "lexical" => Mode::Lexical,
        "ordered" => Mode::Ordered,
        "angular" => Mode::Angular,
        "aligned" => Mode::Aligned,
        "scoped" => Mode::Scoped,
        "projected" => Mode::Projected,
        _ => return Err("mode".into()),
    };
    let path = Path::new(&args[2]);
    let t = if mode == Mode::Angular {
        Some(
            AngularTissue::restore(&read(Path::new(&args[3]), 4 * 1024 * 1024)?)
                .map_err(|_| "invalid tissue")?,
        )
    } else {
        None
    };
    let mut l = if path.exists() {
        Learner::restore(&read(path, 65536)?).map_err(|_| "invalid checkpoint")?
    } else {
        Learner::new(mode)
    };
    if l.mode() != mode {
        return Err("checkpoint mode mismatch".into());
    }
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = r.by_ref().take(65537).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n > 65536 {
            return Err("input budget".into());
        }
        let v = match serde_json::from_str::<Command>(&line) {
            Ok(Command::Exit) => break,
            Ok(Command::Learn {
                premise,
                hypothesis,
                label,
            }) => match l.learn(&premise, &hypothesis, label, t.as_ref()) {
                Ok(()) => json!({"ok":true}),
                Err(_) => json!({"error":"input"}),
            },
            Ok(Command::LearnDistribution {
                premise,
                hypothesis,
                target,
            }) => match l.learn_distribution(&premise, &hypothesis, target, t.as_ref()) {
                Ok(()) => json!({"ok":true}),
                Err(_) => json!({"error":"input"}),
            },
            Ok(Command::Predict {
                premise,
                hypothesis,
            }) => match l.propose(&premise, &hypothesis, t.as_ref()) {
                Ok(p) => json!({"proposal":p}),
                Err(_) => json!({"error":"input"}),
            },
            Ok(Command::Save) => {
                let mut f = fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(path)?;
                f.write_all(&l.checkpoint())?;
                f.sync_all()?;
                json!({"ok":true})
            }
            Err(_) => json!({"error":"command"}),
        };
        println!("{v}");
        io::stdout().flush()?;
    }
    Ok(())
}
