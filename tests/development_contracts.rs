#![cfg(feature = "curriculum")]

use axon_uic::structural::sequence::lexical_encoder::synaptic::{Genes, Model, Position, Rule};
use axon_uic::{
    DevelopmentBudget, DevelopmentError, DevelopmentPlan, DevelopmentStop, DevelopmentTask,
    EpisodeStore, run_development, run_plan,
};
use std::{
    fs,
    path::PathBuf,
    sync::atomic::{AtomicU64, Ordering},
};

static NEXT_PATH: AtomicU64 = AtomicU64::new(1);

fn path(label: &str) -> PathBuf {
    let id = NEXT_PATH.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!(
        "axon-development-{label}-{}-{id}.axep",
        std::process::id()
    ))
}

fn model() -> Model {
    Model::new(Genes {
        seed: 907,
        dimensions: 8,
        neurons: 32,
        layers: 2,
        position: Position::None,
        rule: Rule::Delta,
        decay: 1.0,
        learning_rate: 0.5,
    })
    .unwrap()
}

fn task(id: &str, scale: f32, target: f32) -> DevelopmentTask {
    DevelopmentTask::new(
        id,
        vec![
            0.1 * scale,
            -0.2 * scale,
            0.3 * scale,
            -0.4 * scale,
            0.5 * scale,
            -0.6 * scale,
            0.7 * scale,
            -0.8 * scale,
        ],
        vec![
            target,
            -target,
            target * 0.5,
            -target * 0.5,
            target * 0.25,
            -target * 0.25,
            0.0,
            0.0,
        ],
    )
    .unwrap()
}

fn cleanup(path: &PathBuf) {
    let _ = fs::remove_file(path);
    let _ = fs::remove_file(path.with_extension("axep.lock"));
}

#[test]
fn active_development_converges_on_scale_invariant_reserve_without_leakage() {
    let file = path("converges");
    let (mut episodes, _) = EpisodeStore::open(&file).unwrap();
    let training = [task("family-a", 1.0, 0.8)];
    let reserve = [task("family-a-heldout", 3.0, 0.8)];
    let run = run_development(
        model(),
        "development-scope",
        "development/converges",
        &mut episodes,
        &training,
        &reserve,
        DevelopmentBudget {
            max_passes: 16,
            tolerance: 1e-4,
            ..DevelopmentBudget::default()
        },
    )
    .unwrap();

    assert_eq!(run.report().stop, DevelopmentStop::Converged);
    assert!(run.report().converged);
    assert_eq!(run.report().final_reserve_correct, 1);
    assert!(run.report().final_reserve_mse < run.report().initial_reserve_mse);
    assert_eq!(run.report().training_steps, run.report().passes);
    assert_eq!(episodes.len(), run.report().training_steps);
    cleanup(&file);
}

#[test]
fn reserve_is_never_trained_and_plateau_is_reported_without_false_success() {
    let file = path("plateau");
    let (mut episodes, _) = EpisodeStore::open(&file).unwrap();
    let training = [task("train", 1.0, 0.8)];
    let reserve = [task("unseen", 0.37, -0.8)];
    let run = run_development(
        model(),
        "development-scope",
        "development/plateau",
        &mut episodes,
        &training,
        &reserve,
        DevelopmentBudget {
            max_passes: 4,
            tolerance: 1e-4,
            ..DevelopmentBudget::default()
        },
    )
    .unwrap();

    assert_eq!(run.report().stop, DevelopmentStop::PassLimit);
    assert!(!run.report().converged);
    assert_eq!(run.report().reserve_checks, 5);
    assert_eq!(episodes.len(), 4);
    cleanup(&file);
}

#[test]
fn duplicate_keys_and_ids_are_rejected_before_training() {
    let file = path("rejects");
    let (mut episodes, _) = EpisodeStore::open(&file).unwrap();
    let same_key = task("same-a", 1.0, 0.8);
    let duplicate_id = task("same-a", 2.0, 0.8);
    let error = match run_development(
        model(),
        "development-scope",
        "development/rejects",
        &mut episodes,
        std::slice::from_ref(&same_key),
        &[duplicate_id],
        DevelopmentBudget::default(),
    ) {
        Ok(_) => panic!("duplicate task id was accepted"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        DevelopmentError::Invalid("duplicate task id")
    ));
    assert_eq!(episodes.len(), 0);

    let duplicate_key = task("different-id", 1.0, 0.8);
    let error = match run_development(
        model(),
        "development-scope",
        "development/rejects-key",
        &mut episodes,
        &[same_key],
        &[duplicate_key],
        DevelopmentBudget::default(),
    ) {
        Ok(_) => panic!("training/reserve key overlap was accepted"),
        Err(error) => error,
    };
    assert!(matches!(
        error,
        DevelopmentError::Invalid("training/reserve key overlap")
    ));
    assert_eq!(episodes.len(), 0);
    cleanup(&file);
}

#[test]
fn json_plan_keeps_genes_and_reserve_boundary_explicit() {
    let file = path("plan");
    let plan = DevelopmentPlan {
        schema: "axon-development/v1".into(),
        scope: "development-scope".into(),
        context: "development/plan".into(),
        genes: model().genes(),
        budget: DevelopmentBudget {
            max_passes: 16,
            tolerance: 1e-4,
            ..DevelopmentBudget::default()
        },
        training: vec![task("train", 1.0, 0.8)],
        reserve: vec![task("heldout", 3.0, 0.8)],
    };
    let encoded = serde_json::to_vec(&plan).unwrap();
    let decoded: DevelopmentPlan = serde_json::from_slice(&encoded).unwrap();
    assert_eq!(decoded, plan);
    let run = run_plan(&decoded, &file).unwrap();
    assert_eq!(run.report().stop, DevelopmentStop::Converged);
    assert_eq!(run.report().final_reserve_correct, 1);
    cleanup(&file);
}

#[test]
fn fixed_budget_final_evaluation_cannot_change_the_learned_state() {
    let first = path("fixed-first");
    let second = path("fixed-second");
    let mut plan = DevelopmentPlan {
        schema: "axon-development/v2".into(),
        scope: "fixed-scope".into(),
        context: "development/fixed".into(),
        genes: model().genes(),
        budget: DevelopmentBudget {
            max_passes: 8,
            ..DevelopmentBudget::default()
        },
        training: vec![task("train", 1.0, 0.8)],
        reserve: vec![task("unseen", 3.0, 0.0)],
    };
    let zero = run_plan(&plan, &first).unwrap();
    plan.reserve = vec![task("unseen", 3.0, 0.8)];
    let nonzero = run_plan(&plan, &second).unwrap();
    assert_eq!(zero.report().training_steps, 8);
    assert_eq!(nonzero.report().training_steps, 8);
    assert_eq!(zero.report().reserve_checks, 2);
    assert_eq!(nonzero.report().reserve_checks, 2);
    assert_eq!(
        zero.cycle().state_snapshot().unwrap(),
        nonzero.cycle().state_snapshot().unwrap()
    );
    let before = fs::read(&first).unwrap();
    assert!(run_plan(&plan, &first).is_err());
    assert_eq!(fs::read(&first).unwrap(), before);
    cleanup(&first);
    cleanup(&second);
}

#[test]
fn json_validation_rejects_bad_ids_values_and_signed_zero_aliases_before_journal() {
    let plan = DevelopmentPlan {
        schema: "axon-development/v2".into(),
        scope: "fixed-scope".into(),
        context: "development/fixed".into(),
        genes: model().genes(),
        budget: DevelopmentBudget::default(),
        training: vec![task("train", 1.0, 0.8)],
        reserve: vec![task("unseen", 3.0, 0.8)],
    };
    let original = serde_json::to_value(plan).unwrap();
    for kind in 0..3 {
        let mut raw = original.clone();
        match kind {
            0 => raw["training"][0]["id"] = serde_json::json!(""),
            1 => raw["reserve"][0]["value"][0] = serde_json::json!(10_000_000),
            _ => {
                raw["training"][0]["key"] = serde_json::json!(vec![0.0; 8]);
                raw["reserve"][0]["key"] = serde_json::json!(vec![-0.0; 8]);
            }
        }
        let file = path("malformed");
        let bad: DevelopmentPlan = serde_json::from_value(raw).unwrap();
        assert!(run_plan(&bad, &file).is_err());
        assert!(!file.exists());
    }
}

#[test]
fn report_conflict_is_rejected_before_journal_creation() {
    let file = path("report-conflict");
    let report = file.with_extension("json");
    fs::write(&report, b"existing").unwrap();
    let plan =
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("evals/fixtures/development-scale-v1.json");
    let result = std::process::Command::new(env!("CARGO_BIN_EXE_axon-uic-development-lab"))
        .arg(plan)
        .arg(&file)
        .arg(&report)
        .output()
        .unwrap();
    assert!(!result.status.success());
    assert!(!file.exists());
    assert_eq!(fs::read(&report).unwrap(), b"existing");
    fs::remove_file(report).unwrap();
}
