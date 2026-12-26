//! The promises of `contracts/classification-loss-v1.yaml` about numbers that the real numbers of Lean do
//! not have. They stand outside `finetune`, so that no `cfg` can leave them out of a test build.

use crate::finetune::{
    bce_with_logits_loss, cross_entropy_loss, ClassifyConfig, ClassifyPipeline, ClassifyTrainer,
    SafetySample, TrainingConfig,
};
use crate::transformer::TransformerConfig;
use crate::Tensor;

/// FALSIFY-CLOSS-001 (contracts/classification-loss-v1.yaml): finite logits give a finite loss. BCE takes
/// every f32; the cross-entropy is as large as the gap between two logits, so it needs that gap in range.
#[test]
fn falsify_closs_001_finite_logits_give_a_finite_loss() {
    let sizes = [0.0_f32, 1e-30, 1.0, 88.0, 1e4, 1e30, f32::MAX / 2.0, f32::MAX];
    let logits: Vec<f32> = sizes.iter().flat_map(|&v| [v, -v]).collect();
    let n = logits.len();
    let tensor = Tensor::from_vec(logits.clone(), false);
    for t in [0.0_f32, 0.3, 1.0] {
        let loss = bce_with_logits_loss(&tensor, &vec![t; n], n).data()[0];
        assert!(loss.is_finite() && loss >= 0.0, "FALSIFIED CLOSS-001: BCE {loss}, target {t}");
    }
    for &a in &logits {
        for &b in &logits {
            let ce = cross_entropy_loss(&Tensor::from_vec(vec![a, b], false), 0, 2).data()[0];
            let in_range = ((f64::from(b) - f64::from(a)) as f32) < f32::INFINITY;
            assert_eq!(ce.is_finite(), in_range, "FALSIFIED CLOSS-001: {ce} for {a}, {b}");
            assert!(ce >= 0.0, "FALSIFIED CLOSS-001: {ce} for {a}, {b}");
        }
    }
}

/// FALSIFY-CLOSS-002: a NaN or infinite logit is not hidden behind a finite loss. Only a logit of -inf
/// for another class than the target keeps the loss finite: that class has the probability 0.
#[test]
fn falsify_closs_002_non_finite_logits_are_not_hidden() {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        for place in 0..3 {
            let mut logits = vec![0.5_f32, -1.0, 2.0];
            logits[place] = bad;
            let tensor = Tensor::from_vec(logits, false);
            for target in 0..3 {
                let ce = cross_entropy_loss(&tensor, target, 3).data()[0];
                let is_absent_class = bad == f32::NEG_INFINITY && place != target;
                assert_eq!(ce.is_finite(), is_absent_class, "FALSIFIED CLOSS-002: {ce} for {bad}");
            }
            for t in [0.0_f32, 0.3, 1.0] {
                let bce = bce_with_logits_loss(&tensor, &[t; 3], 3).data()[0];
                assert!(!bce.is_finite(), "FALSIFIED CLOSS-002: BCE {bce} for {bad}, target {t}");
            }
        }
    }
}

/// FALSIFY-CLOSS-005 (contracts/classification-loss-v1.yaml): a model that gives NaN stops the training
/// after the epoch, the weights stay, and the state file says Failed and can still be read.
#[test]
fn falsify_closs_005_nan_loss_stops_training_and_reaches_the_monitor() {
    let dir = tempfile::tempdir().expect("tempdir");
    let config = TrainingConfig {
        epochs: 3,
        checkpoint_dir: dir.path().join("ckpt"),
        ..TrainingConfig::default()
    };
    let settings =
        ClassifyConfig { num_classes: 2, lora_rank: 4, batch_size: 4, ..ClassifyConfig::default() };
    let pipeline = ClassifyPipeline::new(&TransformerConfig::tiny(), settings);
    let corpus =
        (0..20).map(|i| SafetySample { input: format!("sample_{i}"), label: i % 2 }).collect();
    let mut trainer = ClassifyTrainer::new(pipeline, corpus, config).expect("valid");
    trainer.pipeline_mut().classifier.bias.data_mut().fill(f32::NAN);
    trainer.set_monitor_writer(crate::monitor::tui::TrainingStateWriter::new(
        dir.path(),
        "exp-closs",
        "tiny",
    ));
    let before = trainer.pipeline_mut().classifier.weight.data().to_vec();
    let result = trainer.train();

    assert_eq!(result.epoch_metrics.len(), 1, "FALSIFIED CLOSS-005: training went on");
    assert!(result.stopped_early);
    assert!(result.epoch_metrics[0].train_loss.is_nan());
    assert!(result.epoch_metrics[0].val_loss.is_nan());
    assert_eq!(before, trainer.pipeline_mut().classifier.weight.data().to_vec());
    let snapshot = crate::monitor::tui::TrainingState::new(dir.path())
        .read()
        .expect("FALSIFIED CLOSS-005: the state file cannot be read")
        .expect("state file");
    assert!(matches!(snapshot.status, crate::monitor::tui::TrainingStatus::Failed(_)));
    assert!(snapshot.loss.is_nan());
}
