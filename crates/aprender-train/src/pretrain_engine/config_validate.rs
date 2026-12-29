//! Static validation for `apr-pretrain/v1` YAML manifests.

use std::path::Path;

use super::config::{ArchSpec, MoeSpec, MtpSpec, PretrainManifest, StageSpec, SCHEMA_VERSION};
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
        ensure(
            self.schema == SCHEMA_VERSION,
            format!("schema must be '{SCHEMA_VERSION}', got '{}'", self.schema),
        )?;
        ensure(!self.run_id.trim().is_empty(), "run_id must be non-empty")?;
        ensure(!self.tokenizer.artifact.trim().is_empty(), "tokenizer.artifact must be non-empty")?;
        let v = self.tokenizer.vocab_size_aligned;
        ensure(
            v > 0 && v % 128 == 0,
            format!("vocab_size_aligned ({v}) must be a positive multiple of 128"),
        )?;
        self.validate_data()?;
        validate_arch(&self.architecture)?;
        self.validate_optim()?;
        self.validate_jidoka()
    }

    fn validate_data(&self) -> Result<()> {
        ensure(
            self.data.seq_len > 0 && self.data.global_batch_tokens > 0,
            "seq_len and global_batch_tokens must be positive",
        )?;
        ensure(
            self.data.global_batch_tokens >= self.data.seq_len
                && self.data.global_batch_tokens % self.data.seq_len == 0,
            "global_batch_tokens must be a positive multiple of seq_len",
        )?;
        ensure(!self.data.stages.is_empty(), "data.stages must contain at least one stage")?;
        let mut total = 0u64;
        for stage in &self.data.stages {
            validate_stage(stage)?;
            total = total.checked_add(stage.tokens).ok_or_else(|| {
                PretrainError::InvalidConfig("cumulative stage tokens overflow".into())
            })?;
        }
        let _ = total;
        Ok(())
    }

    fn validate_optim(&self) -> Result<()> {
        let o = &self.optimizer;
        ensure(
            !o.matrix_opt.trim().is_empty() && !o.aux_opt.trim().is_empty(),
            "optimizer matrix_opt and aux_opt must be non-empty",
        )?;
        ensure(!o.schedule.kind.trim().is_empty(), "optimizer.schedule.kind must be non-empty")?;
        ensure(
            is_finite_pos_f32(o.matrix_lr) && is_finite_pos_f32(o.aux_lr),
            "optimizer matrix_lr and aux_lr must be finite positive f32",
        )?;
        ensure(
            o.weight_decay.is_finite() && o.weight_decay >= 0.0,
            "optimizer.weight_decay must be finite and >= 0",
        )?;
        ensure(
            o.mup_base_width != Some(0) && o.newton_schulz_steps != Some(0),
            "mup_base_width and newton_schulz_steps must be > 0 when set",
        )?;
        let df = o.schedule.decay_fraction;
        ensure(
            df.is_finite() && (0.0..=1.0).contains(&df),
            format!("optimizer.schedule.decay_fraction ({df}) must be in [0.0, 1.0]"),
        )
    }

    fn validate_jidoka(&self) -> Result<()> {
        let j = &self.jidoka;
        ensure(
            is_finite_pos_f32(j.max_grad_norm),
            "jidoka.max_grad_norm must be finite positive f32",
        )?;
        ensure(
            j.abort_on_nan_steps > 0 && j.checkpoint_every_tokens > 0,
            "jidoka.abort_on_nan_steps and checkpoint_every_tokens must be >= 1",
        )?;
        ensure(is_finite_pos_f32(j.max_mtp_gap), "jidoka.max_mtp_gap must be finite positive f32")?;
        ensure(
            is_finite_pos_f32(j.min_expert_load_ratio) && j.min_expert_load_ratio <= 1.0,
            "jidoka.min_expert_load_ratio must be finite f32 in (0.0, 1.0]",
        )
    }
}

fn validate_arch(arch: &ArchSpec) -> Result<()> {
    ensure(!arch.family.trim().is_empty(), "architecture.family must be non-empty")?;
    ensure(arch.d_model > 0 && arch.n_layers > 0, "architecture d_model and n_layers must be > 0")?;
    ensure(
        arch.z_loss_weight.is_finite() && arch.z_loss_weight >= 0.0,
        "architecture.z_loss_weight must be finite and >= 0",
    )?;
    ensure(
        arch.layer_pattern.iter().all(|s| !s.trim().is_empty()),
        "architecture.layer_pattern entries must be non-empty",
    )?;
    if let Some(moe) = &arch.moe {
        validate_moe(moe)?;
    }
    if let Some(mtp) = &arch.mtp {
        validate_mtp(mtp)?;
    }
    Ok(())
}

fn validate_moe(moe: &MoeSpec) -> Result<()> {
    ensure(
        moe.num_experts > 0 && moe.active_experts > 0 && moe.active_experts <= moe.num_experts,
        "architecture.moe expert counts invalid",
    )?;
    ensure(!moe.routing.trim().is_empty(), "architecture.moe.routing must be non-empty")
}

fn validate_mtp(mtp: &MtpSpec) -> Result<()> {
    ensure(mtp.num_layers > 0, "architecture.mtp.num_layers must be > 0")?;
    ensure(
        mtp.loss_scaling_factor.is_finite() && mtp.loss_scaling_factor >= 0.0,
        "architecture.mtp.loss_scaling_factor must be finite and >= 0",
    )
}

fn validate_stage(stage: &StageSpec) -> Result<()> {
    ensure(!stage.name.trim().is_empty(), "stage.name must be non-empty")?;
    ensure(
        stage.tokens > 0 && !stage.mixture.is_empty(),
        format!("stage '{}' must have positive tokens and non-empty mixture", stage.name),
    )?;
    let mut sum = 0.0_f64;
    for (domain, &w) in &stage.mixture {
        ensure(!domain.trim().is_empty(), "stage mixture domain key must be non-empty")?;
        ensure(
            w.is_finite() && w >= 0.0,
            format!("stage '{}' domain '{domain}' weight {w} must be finite and >= 0", stage.name),
        )?;
        sum += w;
    }
    ensure(
        (sum - 1.0).abs() <= MIXTURE_SUM_TOL,
        format!("stage '{}' mixture weights sum to {sum:.9}, expected 1.0 ± 1e-6", stage.name),
    )
}

fn is_finite_pos_f32(v: f64) -> bool {
    v.is_finite() && v > 0.0 && (v as f32).is_finite() && (v as f32) > 0.0
}

fn ensure(cond: bool, msg: impl Into<String>) -> Result<()> {
    if cond {
        Ok(())
    } else {
        Err(PretrainError::InvalidConfig(msg.into()))
    }
}

#[cfg(test)]
#[path = "config_validate_tests.rs"]
mod tests;
