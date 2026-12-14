//! Native transfer of local causal dynamics using AXON's existing QR substrate.
use axon_uic::structural::sequence::lexical_encoder::synaptic::growth::{
    GrowthGenes, Link, OnlineGenes, OnlineGraph, Op, Structure,
};
use serde::Deserialize;
use std::{error::Error, fs::File, io::Read, time::Instant};

#[derive(Deserialize)]
struct Observation {
    x: [f32; 4],
    y: f32,
    #[serde(default)]
    reference: Option<f64>,
}
#[derive(Deserialize)]
struct World {
    train: Vec<Observation>,
    test: Vec<Observation>,
}

fn main() -> Result<(), Box<dyn Error>> {
    let path = std::env::args().nth(1).ok_or("fixture path required")?;
    let file = File::open(path)?;
    if file.metadata()?.len() > 8 * 1024 * 1024 {
        return Err("fixture exceeds budget".into());
    }
    let worlds: Vec<World> = serde_json::from_reader(file.take(8 * 1024 * 1024 + 1))?;
    if worlds.len() != 12 {
        return Err("expected 12 worlds".into());
    }
    let structure = Structure::new(
        4,
        [
            (1, 2),
            (1, 3),
            (2, 2),
            (3, 3),
            (1, 4),
            (2, 4),
            (3, 4),
            (1, 1),
        ]
        .into_iter()
        .map(|(left, right)| Link {
            op: Op::Multiply,
            left,
            right,
        })
        .collect(),
    )?;
    let start = Instant::now();
    let mut mse = 0.;
    let mut max_parity = 0_f64;
    let mut max_restore = 0_f64;
    let mut count = 0;
    let mut checkpoint_bytes = 0;
    for (i, world) in worlds.iter().enumerate() {
        if world.train.len() != 192 || world.test.len() != 1024 {
            return Err("unexpected fixture dimensions".into());
        }
        let mut m = OnlineGraph::birth(
            GrowthGenes {
                seed: 20261214 + i as u64,
                dimensions: 4,
                max_links: 8,
                proposals: 1,
            },
            &structure,
            OnlineGenes {
                ridge: 0.01,
                retention: 1.,
                innovation_limit: None,
            },
        )?;
        for row in &world.train {
            m.observe(
                &row.x,
                &[row.y, 0., 0., 0.],
                m.work_bound(),
                m.payload_bound(),
            )?;
        }
        let checkpoint = m.checkpoint();
        checkpoint_bytes = checkpoint_bytes.max(checkpoint.len());
        let restored = OnlineGraph::restore(&checkpoint)?;
        assert_eq!(restored.observations(), 192);
        for row in &world.test {
            let p = m.predict(&row.x)?[0].clamp(-1., 1.);
            let r = restored.predict(&row.x)?[0].clamp(-1., 1.);
            let reference = row.reference.ok_or("missing reference")?;
            if !reference.is_finite() || !row.y.is_finite() {
                return Err("invalid fixture".into());
            }
            max_parity = max_parity.max((p - reference).abs());
            max_restore = max_restore.max((p - r).abs());
            mse += (p - f64::from(row.y)).powi(2);
            count += 1;
        }
    }
    assert!(max_parity < 1e-6 && max_restore < 1e-12);
    println!(
        "{}",
        serde_json::json!({"worlds":12,"train_rows_per_world":192,"test_rows":count,"mse":mse/count as f64,"max_numpy_delta":max_parity,"max_restore_delta":max_restore,"max_checkpoint_bytes":checkpoint_bytes,"elapsed_ms":start.elapsed().as_secs_f64()*1000.})
    );
    Ok(())
}
