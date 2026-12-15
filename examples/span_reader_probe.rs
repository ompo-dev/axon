use axon_uic::cognitive_span_reader::{Reader, ReaderAverage};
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
        question: String,
        history: String,
        text: String,
        answer: Option<String>,
    },
    Read {
        question: String,
        history: String,
        text: String,
    },
    Save,
    Exit,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().collect();
    if args.len() != 2
        && !(args.len() == 3
            && matches!(
                args[2].as_str(),
                "--contextual" | "--anchored" | "--averaged" | "--extended" | "--extended-averaged"
            ))
    {
        return Err("checkpoint path".into());
    }
    let path = Path::new(&args[1]);
    let mut average = if args
        .get(2)
        .is_some_and(|v| matches!(v.as_str(), "--averaged" | "--extended-averaged"))
    {
        if path.exists() {
            return Err("average requires fresh training".into());
        }
        Some(ReaderAverage::default())
    } else {
        None
    };
    let mut r = if path.exists() {
        if fs::metadata(path)?.len() > 1024 * 1024 {
            return Err("budget".into());
        }
        Reader::restore(&fs::read(path)?).map_err(|_| "invalid reader")?
    } else if args
        .get(2)
        .is_some_and(|s| matches!(s.as_str(), "--extended" | "--extended-averaged"))
    {
        Reader::extended()
    } else if args
        .get(2)
        .is_some_and(|s| matches!(s.as_str(), "--anchored" | "--averaged"))
    {
        Reader::anchored()
    } else if args.len() == 3 {
        Reader::contextual()
    } else {
        Reader::default()
    };
    println!("READY");
    io::stdout().flush()?;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        let n = input.by_ref().take(256 * 1024 + 1).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n > 256 * 1024 {
            return Err("input budget".into());
        }
        let result = match serde_json::from_str::<Command>(&line) {
            Ok(Command::Exit) => break,
            Ok(Command::Learn {
                question,
                history,
                text,
                answer,
            }) => match if let Some(a) = &mut average {
                r.learn_averaged(&question, &history, &text, answer.as_deref(), a)
            } else {
                r.learn(&question, &history, &text, answer.as_deref())
            } {
                Ok(v) => json!({"learned":v}),
                Err(_) => json!({"error":"budget"}),
            },
            Ok(Command::Read {
                question,
                history,
                text,
            }) => match r.propose(&question, &history, &text) {
                Ok(v) => json!({"proposal":v}),
                Err(_) => json!({"error":"budget"}),
            },
            Ok(Command::Save) => {
                let checkpoint = if let Some(a) = &average {
                    a.finish(&r).map_err(|_| "empty average")?.checkpoint()
                } else {
                    r.checkpoint()
                };
                let mut f = fs::OpenOptions::new()
                    .create_new(true)
                    .write(true)
                    .open(path)?;
                f.write_all(&checkpoint)?;
                f.sync_all()?;
                json!({"ok":true})
            }
            Err(_) => json!({"error":"invalid command"}),
        };
        println!("{result}");
        io::stdout().flush()?;
    }
    Ok(())
}
