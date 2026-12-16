//! v0.79.0 Spec F-1 & F-2: Unsloth matched-hyperparameter & G3 convergence lock,
//! plus peak-VRAM ratio and step-phase timing validator.

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;

/// Maximum allowed relative eval-loss divergence between `apr` and `Unsloth` (5%).
pub const MAX_G3_LOSS_DELTA_PCT: f64 = 5.0;

/// Hyperparameter signature for one fine-tuning side (F-1).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FinetuneHyperparams {
    pub micro_batch: usize,
    pub grad_accum: usize,
    pub lora_rank: usize,
    pub target_modules: Vec<String>,
    pub max_seq_len: usize,
    pub packing: bool,
}

impl FinetuneHyperparams {
    /// Effective batch size (`micro_batch * grad_accum`), saturating on overflow.
    #[must_use]
    pub const fn effective_batch_size(&self) -> usize {
        self.micro_batch.saturating_mul(self.grad_accum)
    }

    /// Checked effective batch size (`micro_batch * grad_accum`), returning `None` on overflow.
    #[must_use]
    pub const fn checked_effective_batch_size(&self) -> Option<usize> {
        self.micro_batch.checked_mul(self.grad_accum)
    }
}

/// Optional per-phase timing breakdown in milliseconds (F-2).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct StepPhaseBreakdown {
    pub total_step_ms: f64,
    pub forward_ms: f64,
    pub backward_ms: f64,
    pub optim_ms: f64,
    pub data_ms: f64,
}

/// Evaluated Unsloth parity report (F-1 + F-2).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UnslothParityReport {
    pub eligible: bool,
    pub reason: Option<String>,
    pub g3_loss_delta_pct: f64,
    pub vram_ratio: f64,
    pub measurement_error: bool,
}

fn check_hyperparam_match(
    apr: &FinetuneHyperparams,
    unsloth: &FinetuneHyperparams,
) -> Option<String> {
    match (
        apr.checked_effective_batch_size(),
        unsloth.checked_effective_batch_size(),
    ) {
        (Some(a), Some(u)) if a == u => {}
        (Some(a), Some(u)) => {
            return Some(format!(
                "effective_batch_size mismatch: apr={a} vs unsloth={u}"
            ));
        }
        _ => {
            return Some(format!(
                "effective_batch_size overflow: apr={}*{} vs unsloth={}*{}",
                apr.micro_batch, apr.grad_accum, unsloth.micro_batch, unsloth.grad_accum
            ));
        }
    }
    if apr.lora_rank != unsloth.lora_rank {
        return Some(format!(
            "lora_rank mismatch: apr={} vs unsloth={}",
            apr.lora_rank, unsloth.lora_rank
        ));
    }
    let apr_mods: BTreeSet<&str> = apr.target_modules.iter().map(String::as_str).collect();
    let unsloth_mods: BTreeSet<&str> = unsloth.target_modules.iter().map(String::as_str).collect();
    if apr_mods != unsloth_mods {
        return Some(format!(
            "target_modules mismatch: apr={apr_mods:?} vs unsloth={unsloth_mods:?}"
        ));
    }
    if apr.max_seq_len != unsloth.max_seq_len {
        return Some(format!(
            "max_seq_len mismatch: apr={} vs unsloth={}",
            apr.max_seq_len, unsloth.max_seq_len
        ));
    }
    if apr.packing != unsloth.packing {
        return Some(format!(
            "packing mismatch: apr={} vs unsloth={}",
            apr.packing, unsloth.packing
        ));
    }
    None
}

fn check_phase_error(phases: Option<StepPhaseBreakdown>) -> bool {
    let Some(p) = phases else {
        return false;
    };
    if !p.total_step_ms.is_finite() || p.total_step_ms <= 0.0 {
        return true;
    }
    let sum = p.forward_ms + p.backward_ms + p.optim_ms + p.data_ms;
    !sum.is_finite() || sum > p.total_step_ms * 1.10
}

/// F-1 & F-2: Evaluate an `apr` vs `Unsloth` fine-tuning comparison.
#[must_use]
pub fn evaluate_unsloth_parity(
    apr_hp: &FinetuneHyperparams,
    unsloth_hp: &FinetuneHyperparams,
    apr_eval_loss: f64,
    unsloth_eval_loss: f64,
    apr_peak_vram_mb: f64,
    unsloth_peak_vram_mb: f64,
    phases: Option<StepPhaseBreakdown>,
) -> UnslothParityReport {
    let loss_bad = !apr_eval_loss.is_finite()
        || apr_eval_loss <= 0.0
        || !unsloth_eval_loss.is_finite()
        || unsloth_eval_loss <= 0.0;
    let vram_bad = !apr_peak_vram_mb.is_finite()
        || apr_peak_vram_mb <= 0.0
        || !unsloth_peak_vram_mb.is_finite()
        || unsloth_peak_vram_mb <= 0.0;
    let phase_bad = check_phase_error(phases);
    let measurement_error = loss_bad || vram_bad || phase_bad;
    let vram_ratio = if vram_bad {
        0.0
    } else {
        apr_peak_vram_mb / unsloth_peak_vram_mb
    };
    let g3_loss_delta_pct = if loss_bad {
        f64::INFINITY
    } else {
        ((apr_eval_loss - unsloth_eval_loss).abs() / unsloth_eval_loss) * 100.0
    };

    let reason = check_hyperparam_match(apr_hp, unsloth_hp).or_else(|| {
        if loss_bad {
            Some(format!(
                "measurement_error: invalid_loss (apr={apr_eval_loss}, unsloth={unsloth_eval_loss})"
            ))
        } else if vram_bad || phase_bad {
            Some("measurement_error: invalid peak_vram_mb or phase sum > 110% of total_step_ms".to_string())
        } else if g3_loss_delta_pct > MAX_G3_LOSS_DELTA_PCT {
            Some(format!(
                "G3 convergence mismatch: loss delta {g3_loss_delta_pct:.2}% > {MAX_G3_LOSS_DELTA_PCT:.1}%"
            ))
        } else {
            None
        }
    });

    UnslothParityReport {
        eligible: reason.is_none(),
        reason,
        g3_loss_delta_pct,
        vram_ratio,
        measurement_error,
    }
}

#[cfg(test)]
#[path = "unsloth_parity_tests.rs"]
mod tests;
