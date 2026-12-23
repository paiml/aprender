//! Does everything that says it trains really train?
//!
//! Each row asks for one user-visible promise of a public trainer, optimizer, callback or
//! setting, on a tiny problem with fixed seeds, on the CPU. `KNOWN_BAD` lists the promises
//! that are broken today, each with the id of its defect. It can only shrink: a listed row that
//! holds fails ("repaired: take it off the list"), and so does a broken row that is not listed.
//! A public `*Trainer` or `*Pipeline` without a row and without a written exemption fails by name.
#![allow(clippy::all, clippy::pedantic, clippy::disallowed_methods)]

#[rustfmt::skip] // formatted once, by the rules of the crate that holds it
#[path = "../../aprender-core/tests/gradient_scan/mod.rs"]
mod gradient_scan;

#[path = "every_trainer_trains/core.rs"]
mod core_rows;
#[path = "every_trainer_trains/finetune.rs"]
mod finetune_rows;
#[path = "every_trainer_trains/optim.rs"]
mod optim_rows;
#[path = "every_trainer_trains/trainer.rs"]
mod trainer_rows;
#[path = "every_trainer_trains/transformer.rs"]
mod transformer_rows;

use std::collections::{BTreeMap, BTreeSet};

use entrenar::autograd::matmul;
use entrenar::optim::{Adam, AdamW, Optimizer, SGD};
use entrenar::train::{
    Batch, CheckpointCallback, EarlyStopping, LMBatch, LRSchedulerCallback, MSELoss, TrainConfig,
    Trainer, TransformerTrainConfig, TransformerTrainer,
};
use entrenar::transformer::TransformerConfig;
use entrenar::Tensor;

fn t(v: &[f32]) -> Tensor {
    Tensor::from_vec(v.to_vec(), true)
}
fn data(x: &Tensor) -> Vec<f32> {
    x.data().to_vec()
}
fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-5)
}
fn batch() -> Batch {
    Batch::new(Tensor::from_vec(vec![1.0, 2.0], false), Tensor::from_vec(vec![10.0], false))
}
use optim_rows::{adam_by_hand, sgd_by_hand};
use transformer_rows::tiny;

/// (row, defect id). A repair removes its entry.
const KNOWN_BAD: &[(&str, &str, &[&str])] = &[
    ("adam_step_refs_is_adam", "TRAIN-step-refs-is-plain-sgd", &[]),
    ("sgd_step_refs_keeps_momentum", "TRAIN-step-refs-is-plain-sgd", &[]),
    ("trainer_trains_the_weights_the_forward_function_uses", "TRAIN-trainer-stale-weights", &[]),
    (
        "lr_scheduler_callback_changes_the_learning_rate",
        "TRAIN-lr-scheduler-callback-no-effect",
        &[],
    ),
    ("checkpoint_callback_saves_the_weights", "TRAIN-checkpoint-callback-no-weights", &[]),
    ("train_config_with_checkpoints_writes_one", "TRAIN-with-checkpoints-ignored", &[]),
    ("early_stopping_restore_best_restores", "TRAIN-restore-best-ignored", &[]),
    ("train_epoch_honours_gradient_accumulation", "TRAIN-train-epoch-ignores-accumulation", &[]),
    ("transformer_full_finetune_trains_every_weight", "TRAIN-embedding-lost", &[]),
    ("transformer_warmup_reaches_the_optimizer", "TRAIN-transformer-warmup-ignored", &[]),
    ("transformer_weight_decay_and_beta2_are_used", "TRAIN-transformer-wd-beta-ignored", &[]),
    (
        "transformer_accumulation_applies_the_last_partial_window",
        "TRAIN-transformer-last-partial-window",
        &[],
    ),
    (
        "transformer_reported_loss_does_not_depend_on_accumulation",
        "TRAIN-transformer-loss-divided-by-accum",
        &[],
    ),
    (
        "lora_single_target_adapts_the_named_projection",
        "TRAIN-lora-single-target-wrong-projection",
        &[],
    ),
    (
        "lora_adapter_holds_everything_that_was_trained",
        "TRAIN-lora-adapter-drops-trained-norms",
        &[],
    ),
    ("classify_fine_tuning_trains_head_and_adapters_only", "TRAIN-classify-lora-never-trains", &[]),
    ("classify_resume_continues_the_run", "TRAIN-classify-resume-restarts", &[]),
    ("prune_trainer_does_what_it_reports", "TRAIN-prune-trainer-fabricates", &[]),
    ("core_adam_accepts_a_late_gradient", "CORE-optimizer-late-gradient-panic", &[]),
    ("core_documented_optimizer_loop_trains", "CORE-optim-doc-loop-trains-nothing", &[]),
    (
        "core_gradient_boosting_refuses_or_learns_three_classes",
        "CORE-gbm-accepts-three-classes",
        &[],
    ),
    ("instruct_trainer_trains_or_refuses", "FINETUNE-zero-tokens-success", &[]),
    ("multi_adapter_step_trains_or_refuses", "TRAIN-multi-adapter-silent-skip", &[]),
];

/// (row, the trainers it covers, the check)
type Row = (&'static str, &'static [&'static str], fn());

macro_rules! rows {
    ($($module:ident :: $name:ident => $covers:expr),* $(,)?) => {
        &[$((stringify!($name), &$covers, $module::$name as fn())),*]
    };
}

const ROWS: &[Row] = rows![
    optim_rows::optimizers_step_matches_the_formulas => [],
    optim_rows::adam_step_refs_is_adam => [],
    optim_rows::sgd_step_refs_keeps_momentum => [],
    optim_rows::train_schedulers => [],
    optim_rows::gradient_clipping_bounds_the_global_norm => [],
    trainer_rows::trainer_trains_the_weights_the_forward_function_uses => ["trainer Trainer"],
    trainer_rows::lr_scheduler_callback_changes_the_learning_rate => ["trainer Trainer"],
    trainer_rows::checkpoint_callback_saves_the_weights => ["trainer Trainer"],
    trainer_rows::train_config_with_checkpoints_writes_one => ["trainer Trainer"],
    trainer_rows::early_stopping_restore_best_restores => ["trainer Trainer"],
    trainer_rows::train_epoch_honours_gradient_accumulation => ["trainer Trainer"],
    trainer_rows::linear_probes_learn => [],
    transformer_rows::transformer_full_finetune_trains_every_weight => ["trainer TransformerTrainer"],
    transformer_rows::transformer_warmup_reaches_the_optimizer => ["trainer TransformerTrainer"],
    transformer_rows::transformer_weight_decay_and_beta2_are_used => ["trainer TransformerTrainer"],
    transformer_rows::transformer_accumulation_applies_the_last_partial_window => ["trainer TransformerTrainer"],
    transformer_rows::transformer_accumulation_equals_one_big_batch => ["trainer TransformerTrainer"],
    transformer_rows::lora_trains_adapters_and_leaves_frozen_weights => ["trainer TransformerTrainer"],
    transformer_rows::lora_adapter_holds_everything_that_was_trained => ["trainer TransformerTrainer"],
    transformer_rows::lora_single_target_adapts_the_named_projection => ["trainer TransformerTrainer"],
    transformer_rows::transformer_reported_loss_does_not_depend_on_accumulation => ["trainer TransformerTrainer"],
    finetune_rows::classify_fine_tuning_trains_head_and_adapters_only => ["trainer ClassifyPipeline"],
    finetune_rows::instruct_fine_tuning_trains_adapters_only => ["trainer InstructPipeline"],
    finetune_rows::classify_resume_continues_the_run => ["trainer ClassifyTrainer"],
    finetune_rows::prune_trainer_does_what_it_reports => ["trainer PruneTrainer"],
    finetune_rows::instruct_trainer_trains_or_refuses => ["trainer InstructTrainer"],
    finetune_rows::multi_adapter_step_trains_or_refuses => ["trainer MultiAdapterPipeline"],
    finetune_rows::citl_trainer_learns_the_map => ["trainer CitlTrainer"],
    core_rows::core_optimizers_match_the_formulas => [],
    core_rows::core_adam_accepts_a_late_gradient => [],
    core_rows::core_documented_optimizer_loop_trains => [],
    core_rows::core_schedulers => [],
    core_rows::core_iterative_estimators_learn => [],
    core_rows::core_gradient_boosting_refuses_or_learns_three_classes => [],
];

/// Public trainers and pipelines that need no row, each with the reason.
const EXEMPT: &[(&str, &str)] = &[
    ("trainer CudaTrainer", "needs an NVIDIA GPU: no row can run here"),
    ("trainer CudaTransformerTrainer", "needs an NVIDIA GPU: no row can run here"),
    ("trainer DistributedCudaTrainer", "needs NVIDIA GPUs: no row can run here"),
    ("trainer WgpuInstructPipeline", "needs a GPU: no row can run here"),
    ("trainer WgpuTrainer", "needs a GPU: no row can run here"),
    ("trainer WgpuTransformerTrainer", "needs a GPU: no row can run here"),
    (
        "trainer DistillationTrainer",
        "has no student model and no step that changes a weight: the caller computes and \
         reports the loss",
    ),
    (
        "trainer PruneFinetunePipeline",
        "a record of the stage a pruning run is in; it changes no weight",
    ),
];

#[test]
fn everything_that_says_it_trains_does() {
    // one thread for each row: a row that panics leaves nothing behind for the next
    let running: Vec<_> = ROWS.iter().map(|(name, _, f)| (*name, std::thread::spawn(*f))).collect();
    let bad: BTreeMap<String, Vec<String>> = running
        .into_iter()
        .filter_map(|(name, t)| t.join().err().map(|_| (name.to_string(), Vec::new())))
        .collect();
    let diff = gradient_scan::differences(&bad, KNOWN_BAD);
    assert!(diff.is_empty(), "{diff:#?}");
}

#[test]
fn the_list_can_only_shrink() {
    let got = gradient_scan::planted_list();
    for (got, want) in got.iter().zip(gradient_scan::PLANTED_LIST) {
        assert!(got.starts_with(want), "{got}");
    }
    assert_eq!(got.len(), gradient_scan::PLANTED_LIST.len());
}

#[test]
fn every_trainer_has_a_row() {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let found: BTreeSet<String> =
        gradient_scan::scan(&root).into_iter().filter(|f| f.starts_with("trainer ")).collect();
    assert!(found.len() > 10, "the scan found only {}", found.len());
    let covered: BTreeSet<String> =
        ROWS.iter().flat_map(|r| r.1.iter().map(|c| (*c).to_string())).collect();
    let gaps = gradient_scan::gaps(&found, &covered, EXEMPT, "every_trainer_trains");
    assert!(gaps.is_empty(), "{gaps:#?}");
}

#[test]
fn a_new_trainer_without_a_row_fails() {
    let got = gradient_scan::planted();
    assert!(got.iter().any(|g| g.starts_with("no row: trainer NewTrainer ")), "{got:#?}");
}
