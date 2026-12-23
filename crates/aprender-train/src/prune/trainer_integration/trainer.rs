//! Prune-finetune trainer (configuration and state only).

use crate::prune::calibrate::CalibrationCollector;
use crate::prune::data_loader::CalibrationDataLoader;
use crate::prune::pipeline::{PruneFinetunePipeline, PruningMetrics, PruningStage};

use super::config::PruneTrainerConfig;

/// Why every phase of [`PruneTrainer`] is refused.
const NO_MODEL: &str = "PruneTrainer holds no model, so it cannot calibrate, prune, fine-tune, \
    evaluate or export anything. Use `apr prune <model> --method magnitude` or `--method depth`.";

/// Configuration and state of a prune-finetune run. It holds no model: every
/// phase returns an error instead of reporting work that was not done.
#[derive(Debug)]
pub struct PruneTrainer {
    /// Configuration.
    config: PruneTrainerConfig,
    /// Pipeline state.
    pipeline: PruneFinetunePipeline,
    /// Calibration data loader.
    data_loader: CalibrationDataLoader,
    /// Calibration collector.
    pub(crate) calibration: Option<CalibrationCollector>,
    /// Current epoch in fine-tuning.
    current_epoch: usize,
}

impl PruneTrainer {
    /// Create a new prune trainer.
    pub fn new(config: PruneTrainerConfig) -> Self {
        let pipeline = PruneFinetunePipeline::new(config.pruning.clone());
        let data_loader = CalibrationDataLoader::new(config.calibration.clone());

        Self { config, pipeline, data_loader, calibration: None, current_epoch: 0 }
    }

    /// Get the configuration.
    pub fn config(&self) -> &PruneTrainerConfig {
        &self.config
    }

    /// Get the current pipeline state.
    pub fn pipeline(&self) -> &PruneFinetunePipeline {
        &self.pipeline
    }

    /// Get mutable access to the pipeline.
    pub fn pipeline_mut(&mut self) -> &mut PruneFinetunePipeline {
        &mut self.pipeline
    }

    /// Get the current stage.
    pub fn stage(&self) -> PruningStage {
        self.pipeline.stage()
    }

    /// Get the metrics.
    pub fn metrics(&self) -> &PruningMetrics {
        self.pipeline.metrics()
    }

    /// Get the current fine-tuning epoch.
    pub fn current_epoch(&self) -> usize {
        self.current_epoch
    }

    /// Check if the trainer is complete.
    pub fn is_complete(&self) -> bool {
        self.pipeline.is_complete()
    }

    /// Check if training succeeded.
    pub fn succeeded(&self) -> bool {
        self.pipeline.succeeded()
    }

    /// Get the error message if failed.
    pub fn error(&self) -> Option<&str> {
        self.pipeline.error()
    }

    /// Initialize the trainer and load calibration data.
    pub fn initialize(&mut self) -> Result<(), String> {
        // Validate configuration
        self.config.validate()?;

        // Load calibration data
        self.data_loader.load()?;

        // Initialize calibration collector if needed
        if self.config.pruning.requires_calibration() {
            self.calibration = Some(CalibrationCollector::new(
                crate::prune::calibrate::CalibrationConfig::new()
                    .with_num_samples(self.config.calibration.num_samples()),
            ));
        }

        Ok(())
    }

    /// Refused: there is no model to run calibration batches through.
    pub fn calibrate(&mut self) -> Result<(), String> {
        Err(NO_MODEL.to_string())
    }

    /// Refused: there are no weights to prune.
    pub fn prune(&mut self) -> Result<(), String> {
        Err(NO_MODEL.to_string())
    }

    /// Refused: there is no model to fine-tune.
    pub fn finetune(&mut self) -> Result<(), String> {
        Err(NO_MODEL.to_string())
    }

    /// Refused: there is no model to evaluate.
    pub fn evaluate(&mut self) -> Result<(), String> {
        Err(NO_MODEL.to_string())
    }

    /// Refused: there is no model to export.
    pub fn export(&mut self) -> Result<(), String> {
        Err(NO_MODEL.to_string())
    }

    /// Always refused: see [`PruneTrainer`].
    pub fn run(&mut self) -> Result<PruningMetrics, String> {
        Err(NO_MODEL.to_string())
    }

    /// Reset the trainer to initial state.
    pub fn reset(&mut self) {
        self.pipeline.reset();
        self.calibration = None;
        self.current_epoch = 0;
        self.data_loader.reset();
    }
}

impl Clone for PruneTrainer {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            pipeline: self.pipeline.clone(),
            data_loader: self.data_loader.clone(),
            calibration: self.calibration.clone(),
            current_epoch: self.current_epoch,
        }
    }
}
