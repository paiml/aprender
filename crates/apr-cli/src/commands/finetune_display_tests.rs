// ═══════════════════════════════════════════════════════════════════════════════
// Tests for display_train_result (finetune.rs:1585)
// ═══════════════════════════════════════════════════════════════════════════════

use super::*;
use entrenar::finetune::{EpochMetrics, TrainResult};
use tempfile::tempdir;

fn make_epoch(epoch: usize, train_loss: f32, val_loss: f32) -> EpochMetrics {
    EpochMetrics {
        epoch,
        train_loss,
        train_accuracy: 0.8 + (epoch as f32) * 0.02,
        val_loss,
        val_accuracy: 0.75 + (epoch as f32) * 0.03,
        learning_rate: 2e-4 * 0.9_f32.powi(epoch as i32),
        epoch_time_ms: 1000 + epoch as u64 * 100,
        samples_per_sec: 50.0 + epoch as f32,
    }
}

fn make_train_result(epochs: usize) -> TrainResult {
    let epoch_metrics: Vec<EpochMetrics> = (0..epochs)
        .map(|i| make_epoch(i, 2.0 - (i as f32) * 0.3, 2.5 - (i as f32) * 0.2))
        .collect();
    let best_epoch = epochs.saturating_sub(1);
    let best_val_loss = epoch_metrics.last().map_or(0.0, |m| m.val_loss);
    TrainResult {
        epoch_metrics,
        best_epoch,
        best_val_loss,
        stopped_early: false,
        total_time_ms: epochs as u64 * 1100,
    }
}

// ── JSON output tests ──────────────────────────────────────────────────

#[test]
fn test_display_train_result_json_basic() {
    let result = make_train_result(3);
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr,safetensors", true);
}

#[test]
fn test_display_train_result_json_empty_epochs() {
    let result = TrainResult {
        epoch_metrics: vec![],
        best_epoch: 0,
        best_val_loss: 0.0,
        stopped_early: false,
        total_time_ms: 0,
    };
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr", true);
}

#[test]
fn test_display_train_result_json_single_epoch() {
    let result = make_train_result(1);
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "safetensors", true);
}

#[test]
fn test_display_train_result_json_early_stopping() {
    let mut result = make_train_result(5);
    result.stopped_early = true;
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr", true);
}

// ── Text output tests ──────────────────────────────────────────────────

#[test]
fn test_display_train_result_text_basic() {
    let result = make_train_result(3);
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr,safetensors", false);
}

#[test]
fn test_display_train_result_text_empty_epochs() {
    let result = TrainResult {
        epoch_metrics: vec![],
        best_epoch: 0,
        best_val_loss: 0.0,
        stopped_early: false,
        total_time_ms: 0,
    };
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr", false);
}

#[test]
fn test_display_train_result_text_early_stopping() {
    let mut result = make_train_result(5);
    result.stopped_early = true;
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "safetensors", false);
}

#[test]
fn test_display_train_result_text_single_epoch() {
    let result = make_train_result(1);
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr", false);
}

#[test]
fn test_display_train_result_text_many_epochs() {
    let result = make_train_result(20);
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr,safetensors", false);
}

// ── Edge cases ─────────────────────────────────────────────────────────

#[test]
fn test_display_train_result_zero_time() {
    let result = TrainResult {
        epoch_metrics: vec![make_epoch(0, 1.0, 1.5)],
        best_epoch: 0,
        best_val_loss: 1.5,
        stopped_early: false,
        total_time_ms: 0,
    };
    let dir = tempdir().expect("tempdir");
    // Should handle zero time without panic (division by zero protection)
    display_train_result(&result, dir.path(), "apr", true);
    display_train_result(&result, dir.path(), "apr", false);
}

#[test]
fn test_display_train_result_best_epoch_not_last() {
    let mut result = make_train_result(5);
    result.best_epoch = 2; // Not the last epoch
    result.best_val_loss = 1.5;
    let dir = tempdir().expect("tempdir");
    display_train_result(&result, dir.path(), "apr", false);
}

// PMAT-6393: the merge summary reports merged / LoRA targets, never merged / total base tensors.
#[test]
fn merge_targets_label_names_targets_not_total_tensors() {
    // 24 layers x (q_proj, v_proj) = 48 targets on a 291-tensor base: a full merge, not "48/291".
    let l = merge_targets_label(48, 48);
    assert_eq!(l, "48 / 48 LoRA targets");
    assert!(!l.contains("291"));
}

#[test]
fn merge_targets_label_shows_a_real_partial_merge() {
    assert_eq!(merge_targets_label(40, 48), "40 / 48 LoRA targets");
}

#[cfg(feature = "training")]
mod interrupted_checkpoint_output_tests {
    use super::*;
    use entrenar::finetune::instruct_trainer::{
        commit_atomic_checkpoint, CheckpointPhase, TrainerCheckpointState,
        DEFAULT_RETAIN_GENERATIONS, OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY,
    };

    fn commit_dummy_gen(output_dir: &Path) -> PathBuf {
        let ckpt_dir = resolve_checkpoint_dir(output_dir);
        let state = TrainerCheckpointState {
            phase: CheckpointPhase::Training,
            epoch: 0,
            completed_steps_in_epoch: 2,
            dataloader_offset: 2,
            global_step: 2,
            steps_per_epoch: 8,
            rng_seed: 42,
            learning_rate: 1e-4,
            best_epoch: None,
            best_val_loss: None,
            patience_counter: 0,
            epoch_loss: 2.0,
            epoch_tokens: 10,
            train_loss: Some(0.2),
            val_loss: None,
            optimizer_state_format: OPTIMIZER_STATE_FORMAT_ADAMW_STEP_ONLY.to_string(),
            optimizer_step: 2,
            interrupted: true,
        };
        commit_atomic_checkpoint(
            &ckpt_dir,
            br#"{"task":"instruct"}"#,
            b"dummy-safetensors",
            &state,
            DEFAULT_RETAIN_GENERATIONS,
        )
        .expect("commit dummy generation")
    }

    #[test]
    fn interrupted_output_human_text_reports_committed_generation_and_returns_ok() {
        let dir = tempdir().expect("tempdir");
        let gen1 = commit_dummy_gen(dir.path());

        let text = format_interrupted_checkpoint_output(dir.path(), false).expect("human text ok");
        assert!(text.contains("Atomic checkpoint committed:"), "{text}");
        assert!(text.contains(&gen1.display().to_string()), "{text}");
        assert!(text.contains("Checkpoints:"), "{text}");

        // Cooperative SIGTERM with verified checkpoint returns Ok(()) (exit code 0).
        report_interrupted_checkpoint_output(dir.path(), false)
            .expect("report_interrupted_checkpoint_output must return Ok(())");
    }

    #[test]
    fn interrupted_output_json_is_single_valid_json_object() {
        let dir = tempdir().expect("tempdir");
        let gen1 = commit_dummy_gen(dir.path());
        let ckpt_dir = resolve_checkpoint_dir(dir.path());

        let json_str =
            format_interrupted_checkpoint_output(dir.path(), true).expect("json output ok");
        // Must parse as a single valid JSON object with no trailing garbage.
        let parsed: serde_json::Value =
            serde_json::from_str(&json_str).expect("must be valid single JSON object");
        assert_eq!(parsed["status"], "interrupted");
        assert_eq!(parsed["interrupted"], true);
        assert_eq!(parsed["checkpoint"], gen1.display().to_string());
        assert_eq!(parsed["checkpoint_dir"], ckpt_dir.display().to_string());

        report_interrupted_checkpoint_output(dir.path(), true)
            .expect("report_interrupted_checkpoint_output(--json) must return Ok(())");
    }

    #[test]
    fn interrupted_output_fails_loudly_when_no_valid_generation_exists() {
        let dir = tempdir().expect("tempdir");
        let err = report_interrupted_checkpoint_output(dir.path(), true)
            .expect_err("missing checkpoint generation must fail")
            .to_string();
        assert!(err.contains("no valid atomic generation found"), "{err}");
    }
}
