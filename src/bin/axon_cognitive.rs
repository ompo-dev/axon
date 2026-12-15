//! Native experimental dialogue CLI. No Python or external model at inference.
use axon_uic::{
    EpisodeStamp,
    cognitive_dialogue::{Dialogue, Experience, Lesson, Policy},
};
use serde_json::{Value, json};
use std::{
    collections::HashSet,
    error::Error,
    fs::{self, File, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
};

const MAX_DATA: u64 = 64 * 1024 * 1024;
fn experiences(path: &str) -> Result<Vec<Experience>, Box<dyn Error>> {
    let file = File::open(path)?;
    if file.metadata()?.len() > MAX_DATA {
        return Err("dataset too large".into());
    }
    let mut rows = Vec::new();
    for line in BufReader::new(file.take(MAX_DATA + 1)).lines() {
        let line = line?;
        if line.len() > 256 * 1024 || rows.len() >= 50_000 {
            return Err("dataset row limit".into());
        }
        let e: Experience = serde_json::from_str(&line)?;
        Lesson::for_evaluation(&e)?;
        rows.push(e);
    }
    if rows.is_empty() {
        return Err("empty dataset".into());
    }
    Ok(rows)
}
fn lessons(path: &str, training: bool) -> Result<Vec<Lesson>, Box<dyn Error>> {
    experiences(path)?
        .iter()
        .map(|e| {
            Ok(if training {
                Lesson::from_experience(e)?
            } else {
                Lesson::for_evaluation(e)?
            })
        })
        .collect()
}
fn policy(path: &str) -> Result<Policy, Box<dyn Error>> {
    let file = File::open(path)?;
    if file.metadata()?.len() > 1024 * 1024 {
        return Err("policy size limit".into());
    }
    let p: Policy = serde_json::from_reader(file.take(1024 * 1024 + 1))?;
    p.validate()?;
    Ok(p)
}
fn write_policy(path: &str, p: &Policy) -> Result<(), Box<dyn Error>> {
    let mut f = OpenOptions::new().write(true).create_new(true).open(path)?;
    serde_json::to_writer(&mut f, p)?;
    f.flush()?;
    f.sync_all()?;
    Ok(())
}
fn campaign(mut p: Policy, paths: &[String], seed: u64) -> Result<(), Box<dyn Error>> {
    let groups = [
        experiences(&paths[0])?,
        experiences(&paths[1])?,
        experiences(&paths[2])?,
    ];
    // Reject identical experiences across partitions, including reordered candidates.
    // Corpus builders must additionally separate source documents and near duplicates.
    let mut seen = HashSet::new();
    for group in &groups {
        let mut keys = HashSet::new();
        for e in group {
            let normalize = |s: &str| {
                s.split_whitespace()
                    .collect::<Vec<_>>()
                    .join(" ")
                    .to_lowercase()
            };
            let mut candidates: Vec<_> = e.candidates.iter().map(|v| normalize(v)).collect();
            candidates.sort();
            let key = (normalize(&e.question), candidates);
            if seen.contains(&key) {
                return Err("experience shared between train/validation/retention".into());
            }
            keys.insert(key);
        }
        seen.extend(keys);
    }
    let convert = |g: &[Experience], train: bool| -> Result<Vec<Lesson>, Box<dyn Error>> {
        g.iter()
            .map(|e| {
                Ok(if train {
                    Lesson::from_experience(e)?
                } else {
                    Lesson::for_evaluation(e)?
                })
            })
            .collect()
    };
    let train = convert(&groups[0], true)?;
    let val = convert(&groups[1], false)?;
    let retention = convert(&groups[2], false)?;
    let initial = p.evaluate(&retention);
    let mut floor = initial.mrr;
    print(
        json!({"event":"baseline","validation":p.evaluate(&val),"retention":initial,"seed":seed}),
    )?;
    let stride = train.len().div_ceil(6);
    for (i, chunk) in train.chunks(stride).enumerate() {
        let mut exposure = chunk.to_vec();
        if i > 0 {
            let start = i * stride;
            exposure.extend(
                train[..start]
                    .iter()
                    .step_by((start / (stride / 2).max(1)).max(1))
                    .take(stride / 2)
                    .cloned(),
            );
        }
        let mut child = p.clone();
        let now = std::time::Instant::now();
        let r = child.evolve(
            &exposure,
            &val,
            &retention,
            seed.wrapping_add(i as u64).max(1),
        )?;
        let admitted = r.accepted && r.retention.mrr >= floor - 0.015;
        if admitted {
            floor = floor.max(r.retention.mrr);
            p = child;
        }
        print(
            json!({"event":"generation","generation":i,"receipt":r,"admitted":admitted,"active_validation":p.evaluate(&val),"active_retention":p.evaluate(&retention),"elapsed_ms":now.elapsed().as_millis(),"examples":exposure.len()}),
        )?;
    }
    write_policy(&paths[3], &p)?;
    print(json!({"event":"saved","bytes":fs::metadata(&paths[3])?.len(),"neurons":p.neurons()}))
}
fn print(v: Value) -> Result<(), Box<dyn Error>> {
    println!("{}", serde_json::to_string(&v)?);
    io::stdout().flush()?;
    Ok(())
}
fn field<'a>(v: &'a Value, k: &str) -> Result<&'a str, Box<dyn Error>> {
    v.get(k)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("missing {k}").into())
}
fn id(v: &Value, k: &str) -> Result<u64, Box<dyn Error>> {
    v.get(k)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("missing {k}").into())
}
fn session(p: Policy, path: &str) -> Result<(), Box<dyn Error>> {
    let mut m = Dialogue::open(path, p)?;
    let stdin = io::stdin();
    let mut input = stdin.lock();
    let mut line = String::new();
    loop {
        line.clear();
        if (&mut input).take(32 * 1024 + 1).read_line(&mut line)? == 0 {
            break;
        }
        if line.len() > 32 * 1024 {
            return Err("session request limit".into());
        }
        let result = (|| -> Result<Value, Box<dyn Error>> {
            let v: Value = serde_json::from_str(&line)?;
            let cmd = field(&v, "op")?;
            Ok(match cmd {
                "observe" => {
                    json!({"id":m.observe(EpisodeStamp::new(field(&v,"source")?,field(&v,"event")?,id(&v,"time")?),field(&v,"document")?,field(&v,"text")?)?})
                }
                "revise" => {
                    json!({"id":m.revise(id(&v,"id")?,field(&v,"source")?,field(&v,"event")?,field(&v,"text")?)?})
                }
                "retract" => {
                    json!({"id":m.retract(id(&v,"id")?,field(&v,"source")?,field(&v,"event")?)?})
                }
                "ask" => serde_json::to_value(m.answer(field(&v, "question")?)?)?,
                _ => return Err("unknown operation".into()),
            })
        })();
        print(result.unwrap_or_else(|e| json!({"status":"error","error":e.to_string()})))?;
    }
    Ok(())
}
fn main() -> Result<(), Box<dyn Error>> {
    let a: Vec<_> = std::env::args().collect();
    match a.get(1).map(String::as_str){
        Some("train") if a.len()==6=>campaign(Policy::new(2,20261211)?,&a[2..6],20261211)?,
        Some("resume") if a.len()==8=>campaign(policy(&a[2])?,&a[3..7],a[7].parse::<u64>()?)?,
        Some("evaluate") if a.len()==4=>{let p=policy(&a[2])?;let d=lessons(&a[3],false)?;print(json!({"baseline":Policy::new(2,20261211)?.evaluate(&d),"learned":p.evaluate(&d),"neurons":p.neurons()}))?;}
        Some("gate") if a.len()==6=>{let mut p=policy(&a[2])?;let r=p.train_gate(&experiences(&a[3])?,&experiences(&a[4])?)?;write_policy(&a[5],&p)?;print(json!({"event":"gate","receipt":r,"bytes":fs::metadata(&a[5])?.len()}))?;}
        Some("session") if a.len()==4=>session(policy(&a[2])?,&a[3])?,
        Some("init") if a.len()==3=>write_policy(&a[2],&Policy::new(2,20261211)?)?,
        _=>return Err("axon-cognitive init POLICY | train TRAIN VALID RETENTION POLICY | resume PARENT TRAIN VALID RETENTION OUTPUT SEED | gate POLICY TRAIN VALID OUTPUT | evaluate POLICY TEST | session POLICY JOURNAL".into()),
    }
    Ok(())
}
