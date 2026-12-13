//! What a recipe run applies and what it leaves behind (PMAT-7239, contracts/apr-recipe-v1.yaml).
//!
//! * the recipe `seed` reaches the trainer through [`SeedGuard`] / [`run_seed`];
//! * after a real run `<output dir>/receipt.json` records the hashes of the recipe, the base
//!   model, the dataset and the heldout file, the `apr` version and commit, and the resolved
//!   hyperparameters. `--json` prints the same object.

use super::train_recipe::{sha256_file, EngineId, RecipeReceipt, TrainRecipe};
use crate::error::{CliError, Result};
use serde_json::{json, Value};
use std::cell::Cell;
use std::path::{Path, PathBuf};

/// The schema id of `receipt.json`.
pub(crate) const FINETUNE_RECEIPT_SCHEMA: &str = "apr-finetune-receipt-v1";
/// The file name written under the output directory.
pub(crate) const RECEIPT_FILE: &str = "receipt.json";
/// The seed of a run that did not come from a recipe.
pub(crate) const DEFAULT_SEED: u64 = 42;

thread_local! {
    static RUN_SEED: Cell<Option<u64>> = const { Cell::new(None) };
}

/// The trainer seed: the recipe's while a [`SeedGuard`] is alive on this thread, else 42.
pub(crate) fn run_seed() -> u64 {
    RUN_SEED.with(Cell::get).unwrap_or(DEFAULT_SEED)
}

/// Sets the trainer seed for this thread and restores the previous one on drop.
pub(crate) struct SeedGuard(Option<u64>);

impl SeedGuard {
    pub(crate) fn set(seed: u64) -> Self {
        Self(RUN_SEED.with(|c| c.replace(Some(seed))))
    }
}

impl Drop for SeedGuard {
    fn drop(&mut self) {
        RUN_SEED.with(|c| c.set(self.0));
    }
}

thread_local! {
    static RUN_HELDOUT: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

/// The recipe's `eval.heldout` file while a [`HeldoutGuard`] is alive on this thread, else None.
/// The trainer validates on it instead of splitting the training data.
pub(crate) fn run_heldout() -> Option<PathBuf> {
    RUN_HELDOUT.with(|c| c.borrow().clone())
}

/// Sets the heldout file for this thread and restores the previous one on drop.
pub(crate) struct HeldoutGuard(Option<PathBuf>);

impl HeldoutGuard {
    pub(crate) fn set(path: &Path) -> Self {
        Self(RUN_HELDOUT.with(|c| c.replace(Some(path.to_path_buf()))))
    }
}

impl Drop for HeldoutGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        RUN_HELDOUT.with(|c| *c.borrow_mut() = prev);
    }
}

thread_local! {
    static PLAN_JSON_SUPPRESSED: Cell<bool> = const { Cell::new(false) };
}

/// True while a `--json` recipe run owns stdout: the plan object is not printed, because the
/// run prints exactly one document, the receipt.
pub(crate) fn plan_json_suppressed() -> bool {
    PLAN_JSON_SUPPRESSED.with(Cell::get)
}

/// Suppresses the plan JSON on this thread while alive; restores the previous state on drop.
pub(crate) struct PlanJsonGuard(bool);

impl PlanJsonGuard {
    pub(crate) fn suppress(on: bool) -> Self {
        Self(PLAN_JSON_SUPPRESSED.with(|c| c.replace(on)))
    }
}

impl Drop for PlanJsonGuard {
    fn drop(&mut self) {
        PLAN_JSON_SUPPRESSED.with(|c| c.set(self.0));
    }
}

/// Measured runtime values recorded by `execute_training` during a recipe run.
#[derive(Debug, Clone, Default)]
pub(crate) struct RunMeasurements {
    pub(crate) alpha: Option<f64>,
    pub(crate) dropout: Option<f64>,
    pub(crate) loss_mask_mode: Option<&'static str>,
    pub(crate) scored_tokens: Option<usize>,
    pub(crate) padded_vocab_size: Option<usize>,
    pub(crate) target_set: Option<Vec<String>>,
    pub(crate) backend: Option<&'static str>,
    pub(crate) initial_eval_loss: Option<f64>,
    pub(crate) final_eval_loss: Option<f64>,
}

thread_local! {
    static RUN_MEAS: std::cell::RefCell<Option<RunMeasurements>> = const { std::cell::RefCell::new(None) };
}

/// Scopes [`RUN_MEAS`] to one `run_recipe_with` call and restores on drop.
pub(crate) struct RunMeasurementsGuard(Option<RunMeasurements>);

impl RunMeasurementsGuard {
    pub(crate) fn start() -> Self {
        Self(RUN_MEAS.with(|c| c.borrow_mut().take()))
    }
}

impl Drop for RunMeasurementsGuard {
    fn drop(&mut self) {
        RUN_MEAS.with(|c| *c.borrow_mut() = self.0.take());
    }
}

pub(crate) fn record_run(m: RunMeasurements) {
    RUN_MEAS.with(|c| *c.borrow_mut() = Some(m));
}

pub(crate) fn take_run_measurements() -> RunMeasurements {
    RUN_MEAS.with(|c| c.borrow_mut().take()).unwrap_or_default()
}

/// The values the run resolved after recipe defaults and flags.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResolvedRun<'a> {
    pub(crate) rank: u32,
    pub(crate) alpha: f64,
    pub(crate) dropout: f64,
    pub(crate) target_set: &'a [String],
    pub(crate) learning_rate: f64,
    pub(crate) max_seq_len: usize,
    pub(crate) epochs: u32,
    pub(crate) quantize_nf4: bool,
    pub(crate) model_size: Option<&'a str>,
    pub(crate) loss_mask_mode: Option<&'a str>,
    pub(crate) scored_tokens: Option<usize>,
    pub(crate) padded_vocab_size: Option<usize>,
    pub(crate) backend: Option<&'a str>,
    pub(crate) initial_eval_loss: Option<f64>,
    pub(crate) final_eval_loss: Option<f64>,
}

/// Build the receipt object, written to `receipt.json` and printed by `--json`.
pub(crate) fn build_receipt(
    recipe: &TrainRecipe,
    base: &RecipeReceipt,
    engine: &EngineId,
    resolved: &ResolvedRun<'_>,
) -> Value {
    json!({
        "schema": FINETUNE_RECEIPT_SCHEMA,
        "recipe_name": base.recipe_name,
        "recipe_sha256": base.recipe_sha256,
        "base_model_sha256": sha256_file(&recipe.base),
        "dataset_sha256": base.data_sha256,
        "eval_sha256": base.eval_sha256,
        "apr": { "version": engine.version, "commit": engine.sha },
        "hyperparameters": {
            "method": recipe.method.as_str(),
            "seed": recipe.seed,
            "rank": resolved.rank,
            "alpha": resolved.alpha,
            "dropout": resolved.dropout,
            "target_set": resolved.target_set,
            "epochs": resolved.epochs,
            "learning_rate": resolved.learning_rate,
            "max_seq_len": resolved.max_seq_len,
            "quantize_nf4": resolved.quantize_nf4,
            "model_size": resolved.model_size,
            "eval_benchmark": recipe.benchmark,
        },
        "loss_mask_mode": resolved.loss_mask_mode,
        "scored_tokens": resolved.scored_tokens,
        "padded_vocab_size": resolved.padded_vocab_size,
        "backend": resolved.backend,
        "initial_eval_loss": resolved.initial_eval_loss,
        "final_eval_loss": resolved.final_eval_loss,
        "overrides": base.overrides,
        "validated_not_applied": base.validated_not_applied,
    })
}

/// Where `receipt.json` goes: the run output directory, else the current directory.
pub(crate) fn receipt_dir(output: Option<&Path>) -> PathBuf {
    match output {
        Some(p) => super::finetune::resolve_output_dir(p),
        None => PathBuf::from("."),
    }
}

/// Write `receipt.json` (pretty, trailing newline) and return its path.
pub(crate) fn write_receipt(dir: &Path, receipt: &Value) -> Result<PathBuf> {
    use std::io::Write;
    std::fs::create_dir_all(dir)
        .map_err(|e| CliError::ValidationFailed(format!("cannot create {}: {e}", dir.display())))?;
    let path = dir.join(RECEIPT_FILE);
    let ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    let tmp = dir.join(format!(".{RECEIPT_FILE}.{}.{ns}.tmp", std::process::id()));
    let mut text = serde_json::to_string_pretty(receipt)
        .map_err(|e| CliError::ValidationFailed(format!("cannot serialize receipt: {e}")))?;
    text.push('\n');
    let mut f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&tmp)
        .map_err(|e| CliError::ValidationFailed(format!("cannot write {}: {e}", tmp.display())))?;
    let res = f.write_all(text.as_bytes()).and_then(|()| f.sync_all());
    drop(f);
    res.and_then(|()| std::fs::rename(&tmp, &path))
        .map_err(|e| {
            let _ = std::fs::remove_file(&tmp);
            CliError::ValidationFailed(format!("cannot write {}: {e}", path.display()))
        })?;
    Ok(path)
}

#[cfg(test)]
#[path = "finetune_recipe_run_tests.rs"]
mod tests;
