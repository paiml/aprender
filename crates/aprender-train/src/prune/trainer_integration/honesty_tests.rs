//! Honesty tests for `PruneTrainer`: without a model every phase must refuse
//! cleanly instead of returning fabricated sparsity and loss curves.

use super::*;
use crate::prune::config::PruningConfig;
use crate::prune::data_loader::CalibrationDataConfig;
use crate::prune::pipeline::PruningStage;

fn sample_config() -> PruneTrainerConfig {
    PruneTrainerConfig::new()
        .with_pruning(PruningConfig::default().with_target_sparsity(0.5))
        .with_calibration(CalibrationDataConfig::new().with_num_samples(5))
        .with_finetune_epochs(3)
}

#[test]
fn trainer_without_model_refuses_every_phase_and_reports_no_work() {
    let mut trainer = PruneTrainer::new(sample_config());
    trainer.initialize().expect("config validation succeeds");

    for (phase, res) in [
        ("calibrate", trainer.calibrate()),
        ("prune", trainer.prune()),
        ("finetune", trainer.finetune()),
        ("evaluate", trainer.evaluate()),
        ("export", trainer.export()),
    ] {
        let err = res.expect_err("phase without a model must fail");
        assert!(err.contains("holds no model"), "{phase} returned unexpected error: {err}");
    }

    let run_err = trainer.run().expect_err("run() without a model must fail");
    assert!(run_err.contains("holds no model"), "{run_err}");

    assert_eq!(trainer.stage(), PruningStage::Idle);
    assert!(!trainer.is_complete());
    assert!(!trainer.succeeded());
    assert!(trainer.metrics().finetune_losses.is_empty());
    assert!(trainer.metrics().achieved_sparsity.abs() < f32::EPSILON);
    assert_eq!(trainer.current_epoch(), 0);
}
