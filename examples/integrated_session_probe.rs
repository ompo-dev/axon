use axon_uic::{
    cognitive_conversation_memory::{DialogueMemory, Turn},
    cognitive_event_grammar::{Grammar, ProjectionProgram, RelationalProgram},
    cognitive_integrated_session::IntegratedSession,
    cognitive_pathways::PathMode,
    cognitive_realization::Realizer,
    cognitive_relational_tissue::Tissue,
    cognitive_semantic_frames::FrameBank,
    cognitive_semantic_graph::{GraphBank, MAX_BYTES},
    cognitive_span_reader::Reader,
};
use serde::Deserialize;
use serde_json::{Value, json};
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
#[derive(Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
enum Command {
    Observe {
        turn: Turn,
    },
    Revise {
        id: String,
        text: String,
    },
    Retract {
        id: String,
    },
    Ask {
        scope: u32,
        speaker: String,
        question: String,
        #[serde(default)]
        history: String,
        k: usize,
    },
    AskAt {
        cutoff: String,
        scope: u32,
        speaker: String,
        question: String,
        k: usize,
    },
    AskTraced {
        scope: u32,
        speaker: String,
        question: String,
        #[serde(default)]
        history: String,
        k: usize,
    },
    Review {
        scope: u32,
        speaker: String,
        question: String,
        #[serde(default)]
        history: String,
        k: usize,
    },
    Select {
        scope: u32,
        speaker: String,
        ticket: String,
        choice: usize,
    },
    Snapshot,
    Stats,
    PathStats,
    GraphStats,
    Reformulate {
        id: String,
        scope: u32,
        speaker: String,
    },
    Reset,
    Exit,
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let a: Vec<_> = std::env::args().collect();
    if !(6..=7).contains(&a.len()) {
        return Err("tissue grammar relational projection scope [snapshot]".into());
    }
    let t = Tissue::restore(&read(&a[1], 4 * 1024 * 1024)?).map_err(|_| "tissue")?;
    let g = Grammar::restore(&read(&a[2], 65536)?).map_err(|_| "grammar")?;
    let p = RelationalProgram::restore(&read(&a[3], 65536)?).map_err(|_| "relations")?;
    let j = ProjectionProgram::restore(&read(&a[4], 65536)?).map_err(|_| "projections")?;
    let scope: u32 = a[5].parse()?;
    let m = if a.len() == 7 {
        DialogueMemory::restore(&read(&a[6], 8 * 1024 * 1024)?).map_err(|_| "memory")?
    } else {
        DialogueMemory::default()
    };
    let mode = match std::env::var("AXON_PATH_MODE").as_deref() {
        Ok("adaptive") => PathMode::Adaptive,
        Ok("window") => PathMode::Window,
        Ok("lru") => PathMode::Lru,
        Ok("off") | Err(_) => PathMode::Off,
        _ => return Err("invalid path mode".into()),
    };
    let frames = match std::env::var("AXON_FRAME_PATH") {
        Ok(path) => Some(FrameBank::restore(&read(&path, 1024 * 1024)?).map_err(|_| "frames")?),
        Err(_) => None,
    };
    let graphs = match std::env::var("AXON_GRAPH_PATH") {
        Ok(path) => {
            Some(GraphBank::restore(&read(&path, MAX_BYTES as u64)?).map_err(|_| "graphs")?)
        }
        Err(_) => None,
    };
    let realizer = match std::env::var("AXON_REALIZER_PATH") {
        Ok(path) => Some(
            Realizer::restore(&read(
                &path,
                axon_uic::cognitive_realization::MAX_BYTES as u64,
            )?)
            .map_err(|_| "realizer")?,
        ),
        Err(_) => None,
    };
    let arbitration = std::env::var("AXON_EVIDENCE_ARBITRATION").as_deref() == Ok("1");
    let parallel = std::env::var("AXON_PARALLEL_HYPOTHESES").as_deref() == Ok("1");
    let reader = match std::env::var("AXON_SPAN_READER_PATH") {
        Ok(path) => Some((
            Reader::restore(&read(&path, 1024 * 1024)?).map_err(|_| "span reader")?,
            std::env::var("AXON_SPAN_MIN_MARGIN")?.parse::<i32>()?,
        )),
        Err(_) => None,
    };
    let contextual = std::env::var("AXON_CONTEXTUAL_MEMORY").as_deref() == Ok("1");
    let scoped_cache = std::env::var("AXON_SCOPED_RETRIEVAL_CACHE").as_deref() == Ok("1");
    let open = |m| -> Result<_, Box<dyn std::error::Error>> {
        let mut s = IntegratedSession::new(m, &t, &g, &p, Some(&j), scope)
            .map_err(|_| "session")?
            .with_paths(mode);
        if let Some(f) = &frames {
            s = s.with_frames(f);
            if std::env::var("AXON_INDEXED_FRAMES").as_deref() == Ok("1") {
                s = s.with_indexed_frames();
            }
        }
        if let Some(g) = &graphs {
            s = s.with_graphs(g);
        }
        if let Some(r) = &realizer {
            s = s.with_realizer(r);
        }
        if contextual {
            s = s.with_contextual_memory();
        }
        if scoped_cache {
            s = s.with_scoped_retrieval_cache();
        }
        if arbitration {
            s = s.with_evidence_arbitration();
        }
        if parallel {
            s = s.with_parallel_hypotheses();
        }
        if let Some((reader, margin)) = &reader {
            s = s.with_reader(reader, *margin);
        }
        Ok(s)
    };
    let mut s = open(m)?;
    let stdin = io::stdin();
    let mut r = stdin.lock();
    let mut line = String::new();
    println!("READY");
    io::stdout().flush()?;
    loop {
        line.clear();
        let n = r.by_ref().take(65537).read_line(&mut line)?;
        if n == 0 {
            break;
        }
        if n >= 65537 && !line.ends_with('\n') {
            return Err("input budget".into());
        }
        let response: Value = match serde_json::from_str::<Command>(&line) {
            Ok(Command::Exit) => break,
            Ok(Command::Observe { turn }) => json!({"ok":s.observe(turn).is_ok()}),
            Ok(Command::Revise { id, text }) => json!({"ok":s.revise(&id,text).is_ok()}),
            Ok(Command::Retract { id }) => json!({"ok":s.retract(&id)}),
            Ok(Command::Ask {
                scope,
                speaker,
                question,
                history,
                k,
            }) => match s.ask_with_history(scope, &speaker, &question, &history, k) {
                Ok(v) => serde_json::to_value(v)?,
                Err(_) => json!({"error":"query rejected"}),
            },
            Ok(Command::AskAt {
                cutoff,
                scope,
                speaker,
                question,
                k,
            }) => match s.ask_at(&cutoff, scope, &speaker, &question, k) {
                Ok(v) => serde_json::to_value(v)?,
                Err(_) => json!({"error":"query rejected"}),
            },
            Ok(Command::AskTraced {
                scope,
                speaker,
                question,
                history,
                k,
            }) => match s.ask_traced(scope, &speaker, &question, &history, k) {
                Ok(v) => serde_json::to_value(v)?,
                Err(_) => json!({"error":"query rejected"}),
            },
            Ok(Command::Review {
                scope,
                speaker,
                question,
                history,
                k,
            }) => match s.review(scope, &speaker, &question, &history, k) {
                Ok(v) => serde_json::to_value(v)?,
                Err(_) => json!({"error":"review rejected"}),
            },
            Ok(Command::Select {
                scope,
                speaker,
                ticket,
                choice,
            }) => match s.select(scope, &speaker, &ticket, choice) {
                Ok(v) => json!({"selected": v}),
                Err(_) => json!({"error":"selection rejected"}),
            },
            Ok(Command::Snapshot) => match s.snapshot() {
                Ok(v) => serde_json::from_slice(&v)?,
                Err(_) => json!({"error":"snapshot rejected"}),
            },
            Ok(Command::Stats) => {
                let (n, builds, replays) = s.stats();
                json!({"turns":n,"index_builds":builds,"reasoning_replays":replays})
            }
            Ok(Command::PathStats) => serde_json::to_value(s.path_stats())?,
            Ok(Command::GraphStats) => json!(s.graph_stats()),
            Ok(Command::Reformulate { id, scope, speaker }) => {
                match s.reformulate_report(&id, scope, &speaker) {
                    Ok(v) => json!({"text":v}),
                    Err(_) => json!({"error":"reformulation rejected"}),
                }
            }
            Ok(Command::Reset) => {
                s = open(DialogueMemory::default())?;
                json!({"ok":true})
            }
            Err(_) => json!({"error":"invalid command"}),
        };
        println!("{}", serde_json::to_string(&response)?);
        io::stdout().flush()?;
    }
    Ok(())
}
