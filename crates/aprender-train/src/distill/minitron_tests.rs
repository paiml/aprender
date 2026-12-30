//! Unit tests for the Minitron prune-then-distill pipeline.

use super::*;
use approx::assert_relative_eq;
use ndarray::{array, Array2};

fn base_config() -> MinitronConfig {
    MinitronConfig {
        width_keep_ratio: 0.5,
        depth_keep_layers: 2,
        total_layers: 4,
        temperature: 2.0,
        alpha: 1.0,
        recovery_steps: 10,
        learning_rate: 0.5,
    }
}

#[test]
fn test_minitron_config_validation_accepts_valid_and_boundaries() {
    assert!(base_config().validate().is_ok());

    let boundary = MinitronConfig {
        width_keep_ratio: 1.0,
        depth_keep_layers: 4,
        total_layers: 4,
        temperature: 0.1,
        alpha: 0.0,
        recovery_steps: 0,
        learning_rate: 1e-4,
    };
    assert!(boundary.validate().is_ok());
}

#[test]
fn test_minitron_config_validation_rejects_invalid_params() {
    for bad_ratio in [0.0, -0.25, 1.01, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let mut cfg = base_config();
        cfg.width_keep_ratio = bad_ratio;
        assert!(matches!(cfg.validate(), Err(MinitronError::InvalidWidthKeepRatio(_))));
    }

    for (keep, total) in [(0, 4), (5, 4), (0, 0), (1, 0)] {
        let mut cfg = base_config();
        cfg.depth_keep_layers = keep;
        cfg.total_layers = total;
        assert_eq!(cfg.validate(), Err(MinitronError::InvalidDepthSelection { keep, total }));
    }

    for bad_temp in [0.0, -2.0, f32::NAN, f32::INFINITY] {
        let mut cfg = base_config();
        cfg.temperature = bad_temp;
        assert!(matches!(cfg.validate(), Err(MinitronError::InvalidTemperature(_))));
    }

    for bad_alpha in [-0.01, 1.01, f32::NAN, f32::INFINITY] {
        let mut cfg = base_config();
        cfg.alpha = bad_alpha;
        assert!(matches!(cfg.validate(), Err(MinitronError::InvalidAlpha(_))));
    }

    for bad_lr in [0.0, -0.1, f32::NAN, f32::INFINITY] {
        let mut cfg = base_config();
        cfg.learning_rate = bad_lr;
        assert!(matches!(cfg.validate(), Err(MinitronError::InvalidLearningRate(_))));
    }
}

#[test]
fn test_minitron_plan_deterministic_importance_and_tie_breaking() {
    let cfg = MinitronConfig {
        width_keep_ratio: 0.5,
        depth_keep_layers: 2,
        total_layers: 4,
        ..base_config()
    };
    let pipeline = MinitronPipeline::new(cfg).expect("valid config");

    // Tied top width scores at indices 1, 2, 3 -> tie-break picks lower indices [1, 2].
    let width_scores = [0.5, 2.0, 2.0, 2.0];
    // Highest layer scores at indices 3 and 1 -> sorted ascending [1, 3] for execution order.
    let layer_scores = [0.1, 0.8, 0.2, 0.9];

    let plan_a = pipeline.plan(&width_scores, &layer_scores).expect("valid plan");
    let plan_b = pipeline.plan(&width_scores, &layer_scores).expect("deterministic plan");
    assert_eq!(plan_a, plan_b);

    assert_eq!(plan_a.kept_width, 2);
    assert_eq!(plan_a.kept_width_indices, vec![1, 2]);
    assert_eq!(plan_a.width_mask, vec![false, true, true, false]);
    assert_eq!(plan_a.kept_layer_indices, vec![1, 3]);
}

#[test]
fn test_minitron_l2_importance_and_exact_compression_ratio() {
    let activations = array![[3.0, 0.0, 1.0, 0.0], [4.0, 0.0, 1.0, 2.0]];
    let scores = l2_channel_importance(&activations).expect("valid activations");
    assert_relative_eq!(scores[0], 5.0, epsilon = 1e-6);
    assert_relative_eq!(scores[1], 0.0, epsilon = 1e-6);
    assert_relative_eq!(scores[2], 2.0_f32.sqrt(), epsilon = 1e-6);
    assert_relative_eq!(scores[3], 2.0, epsilon = 1e-6);

    let pipeline = MinitronPipeline::new(base_config()).expect("valid config");
    let plan = pipeline.plan(&scores, &[0.2, 0.9, 0.1, 0.7]).expect("valid plan");

    // 4 width -> 2 kept (0.5), 4 layers -> 2 kept (0.5) => 4.0x compression, 0.75 reduction.
    assert_eq!(plan.kept_width_indices, vec![0, 3]);
    assert_eq!(plan.kept_layer_indices, vec![1, 3]);
    assert_relative_eq!(plan.compression_ratio(), 4.0, epsilon = 1e-6);
    assert_relative_eq!(plan.parameter_reduction_ratio(), 0.75, epsilon = 1e-6);

    let full_cfg = MinitronConfig { width_keep_ratio: 1.0, depth_keep_layers: 4, ..base_config() };
    let full_plan = MinitronPipeline::new(full_cfg)
        .expect("valid full config")
        .plan(&scores, &[0.2, 0.9, 0.1, 0.7])
        .expect("valid full plan");
    assert_relative_eq!(full_plan.compression_ratio(), 1.0, epsilon = 1e-6);
    assert_relative_eq!(full_plan.parameter_reduction_ratio(), 0.0, epsilon = 1e-6);
}

#[test]
fn test_minitron_recovery_monotonically_reduces_kl_loss() {
    let pipeline = MinitronPipeline::new(base_config()).expect("valid config");
    let plan = pipeline.plan(&[1.0, 4.0, 2.0, 3.0], &[0.5, 0.9, 0.1, 0.8]).expect("valid plan");

    let mut student = array![[0.1, 2.5, -0.5, 0.3], [1.2, -0.4, 0.8, 0.1]];
    let teacher = array![[3.0, 0.2, 0.1, -0.4], [-0.2, 0.5, 2.8, 0.4]];
    let labels = [0, 2];

    let report =
        pipeline.run_recovery(&plan, &mut student, &teacher, &labels).expect("recovery succeeds");

    assert_eq!(report.kept_width, 2);
    assert_eq!(report.kept_layers, 2);
    assert_relative_eq!(report.parameter_reduction_ratio, 0.75, epsilon = 1e-6);
    assert_eq!(report.recovery.step_losses.len(), 10);
    assert!(report.recovery.initial_kl_loss > 0.1);
    assert!(report.recovery.final_kl_loss < report.recovery.initial_kl_loss);

    let mut prev = report.recovery.initial_kl_loss;
    for &loss in &report.recovery.step_losses {
        assert!(loss.is_finite() && loss < prev, "expected strict decrease: {loss} < {prev}");
        prev = loss;
    }
}

#[test]
fn test_minitron_recovery_mixed_kd_and_ce_reduces_loss() {
    let cfg = MinitronConfig { alpha: 0.7, recovery_steps: 8, learning_rate: 0.4, ..base_config() };
    let pipeline = MinitronPipeline::new(cfg).expect("valid config");
    let plan = pipeline.plan(&[1.0, 3.0, 2.0, 4.0], &[0.4, 0.8, 0.6, 0.2]).expect("valid plan");

    let mut student = array![[0.0, 1.5, 0.2], [1.0, 0.1, -0.5]];
    let teacher = array![[2.5, 0.3, -0.2], [-0.3, 0.2, 2.4]];
    let labels = [0, 2];

    let report = pipeline
        .run_recovery(&plan, &mut student, &teacher, &labels)
        .expect("mixed recovery succeeds");

    assert!(report.recovery.final_kl_loss < report.recovery.initial_kl_loss);
    for pair in report.recovery.step_losses.windows(2) {
        assert!(pair[1] < pair[0], "expected monotonic decrease: {} < {}", pair[1], pair[0]);
    }
}

#[test]
fn test_minitron_negative_controls_and_input_errors() {
    // Negative control 1: identical student & teacher under pure KD stays near zero.
    let pipeline = MinitronPipeline::new(base_config()).expect("valid config");
    let plan = pipeline.plan(&[1.0, 2.0, 3.0, 4.0], &[0.1, 0.2, 0.3, 0.4]).expect("valid plan");
    let teacher = array![[2.0, 1.0, 0.0], [0.5, 1.5, -0.5]];
    let mut student = teacher.clone();
    let report = pipeline
        .run_recovery(&plan, &mut student, &teacher, &[0, 1])
        .expect("identical logits recovery");
    assert!(report.recovery.initial_kl_loss <= 1e-6);
    assert!(report.recovery.final_kl_loss <= 1e-6);

    // Negative control 2: zero recovery steps leaves logits & loss untouched.
    let zero_cfg = MinitronConfig { recovery_steps: 0, ..base_config() };
    let zero_pipe = MinitronPipeline::new(zero_cfg).expect("valid zero-step config");
    let mut s_zero = array![[0.0, 2.0, 1.0], [1.0, 0.0, 2.0]];
    let before = s_zero.clone();
    let zero_report =
        zero_pipe.run_recovery(&plan, &mut s_zero, &teacher, &[0, 1]).expect("zero-step recovery");
    assert!(zero_report.recovery.step_losses.is_empty());
    assert_relative_eq!(
        zero_report.recovery.initial_kl_loss,
        zero_report.recovery.final_kl_loss,
        epsilon = 1e-7
    );
    assert_eq!(s_zero, before);

    // Input error guards.
    assert!(pipeline.plan(&[], &[0.1, 0.2, 0.3, 0.4]).is_err());
    assert!(pipeline.plan(&[1.0, 2.0], &[0.1, 0.2]).is_err());
    assert!(pipeline.plan(&[1.0, f32::NAN], &[0.1, 0.2, 0.3, 0.4]).is_err());
    assert!(l2_channel_importance(&Array2::<f32>::zeros((0, 2))).is_err());
    assert!(l2_channel_importance(&array![[1.0, f32::INFINITY]]).is_err());

    let mut mismatch = array![[1.0, 2.0]];
    assert!(pipeline.run_recovery(&plan, &mut mismatch, &teacher, &[0]).is_err());
    let mut oob_student = teacher.clone();
    assert!(pipeline.run_recovery(&plan, &mut oob_student, &teacher, &[0, 99]).is_err());
    let mut nan_student = array![[f32::NAN, 1.0, 0.0], [0.5, 1.5, -0.5]];
    assert!(pipeline.run_recovery(&plan, &mut nan_student, &teacher, &[0, 1]).is_err());
}
