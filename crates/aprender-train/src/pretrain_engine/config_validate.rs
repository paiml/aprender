//! Static validation for `apr-pretrain/v1` YAML manifests.

use std::path::Path;

use super::config::{PretrainManifest, SCHEMA_VERSION};
use super::{PretrainError, Result};

/// Mixture weight sum tolerance (`1.0 ± 1e-6`).
const MIXTURE_SUM_TOL: f64 = 1.0e-6;

impl PretrainManifest {
    /// Parses and validates an `apr-pretrain/v1` YAML string.
    pub fn from_yaml_str(yaml: &str) -> Result<Self> {
        let manifest: Self = serde_yaml::from_str(yaml)
            .map_err(|e| PretrainError::InvalidConfig(format!("YAML parse error: {e}")))?;
        manifest.validate()?;
        Ok(manifest)
    }

    /// Reads, parses, and validates an `apr-pretrain/v1` YAML file.
    pub fn from_yaml_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)?;
        Self::from_yaml_str(&text)
    }

    /// Enforces all static APR-PRETRAIN-001 schema and invariant rules.
    pub fn validate(&self) -> Result<()> {
        if self.schema != SCHEMA_VERSION {
            return Err(invalid(format!(
                "schema must be '{SCHEMA_VERSION}', got '{}'",
                self.schema
            )));
        }
        if self.run_id.trim().is_empty() {
            return Err(invalid("run_id must be non-empty"));
        }
        let v = self.tokenizer.vocab_size_aligned;
        if v == 0 || (v % 128 != 0 && v % 256 != 0) {
            return Err(invalid(format!(
                "vocab_size_aligned ({v}) must be a positive multiple of 128 or 256"
            )));
        }
        self.validate_data()?;
        self.validate_optim_and_jidoka()
    }

    fn validate_data(&self) -> Result<()> {
        if self.data.seq_len == 0 || self.data.global_batch_tokens == 0 {
            return Err(invalid("seq_len and global_batch_tokens must be positive"));
        }
        if self.data.global_batch_tokens < self.data.seq_len {
            return Err(invalid("global_batch_tokens must be >= seq_len"));
        }
        if self.data.stages.is_empty() {
            return Err(invalid("data.stages must contain at least one stage"));
        }
        for stage in &self.data.stages {
            validate_stage(stage)?;
        }
        Ok(())
    }

    fn validate_optim_and_jidoka(&self) -> Result<()> {
        let df = self.optimizer.schedule.decay_fraction;
        if !df.is_finite() || !(0.0..=1.0).contains(&df) {
            return Err(invalid(format!(
                "optimizer.schedule.decay_fraction ({df}) must be in [0.0, 1.0]"
            )));
        }
        if self.optimizer.matrix_lr <= 0.0 || self.optimizer.aux_lr <= 0.0 {
            return Err(invalid("optimizer matrix_lr and aux_lr must be positive"));
        }
        let j = &self.jidoka;
        if !j.max_grad_norm.is_finite() || j.max_grad_norm <= 0.0 {
            return Err(invalid("jidoka.max_grad_norm must be finite and positive"));
        }
        if j.abort_on_nan_steps == 0 || j.checkpoint_every_tokens == 0 {
            return Err(invalid(
                "jidoka.abort_on_nan_steps and checkpoint_every_tokens must be >= 1",
            ));
        }
        if !j.max_mtp_gap.is_finite() || j.max_mtp_gap <= 0.0 {
            return Err(invalid("jidoka.max_mtp_gap must be finite and positive"));
        }
        if !j.min_expert_load_ratio.is_finite()
            || j.min_expert_load_ratio <= 0.0
            || j.min_expert_load_ratio > 1.0
        {
            return Err(invalid("jidoka.min_expert_load_ratio must be in (0.0, 1.0]"));
        }
        Ok(())
    }
}

fn validate_stage(stage: &super::config::StageSpec) -> Result<()> {
    if stage.tokens == 0 || stage.mixture.is_empty() {
        return Err(invalid(format!(
            "stage '{}' must have positive tokens and non-empty mixture",
            stage.name
        )));
    }
    let mut sum = 0.0_f64;
    for (domain, &w) in &stage.mixture {
        if !w.is_finite() || w < 0.0 {
            return Err(invalid(format!(
                "stage '{}' domain '{domain}' weight {w} must be finite and >= 0",
                stage.name
            )));
        }
        sum += w;
    }
    if (sum - 1.0).abs() > MIXTURE_SUM_TOL {
        return Err(invalid(format!(
            "stage '{}' mixture weights sum to {sum:.9}, expected 1.0 ± 1e-6",
            stage.name
        )));
    }
    Ok(())
}

fn invalid(msg: impl Into<String>) -> PretrainError {
    PretrainError::InvalidConfig(msg.into())
}
