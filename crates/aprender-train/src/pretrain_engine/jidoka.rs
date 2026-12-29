//! Default Jidoka (stop-the-line) guard enforcing NaN/Inf, grad explosion,
//! MTP gap, and MoE router load balance invariants (`PV-PRETRAIN-006`).

use std::collections::VecDeque;

use super::config::JidokaSpec;
pub use super::jidoka_types::{
    eval_overfit_gate, JidokaGuard, JidokaVerdict, OptimStepStats, OverfitGateVerdict,
    OverfitRunResult, MTP_ROLLING_WINDOW,
};
use super::{LossBreakdown, PretrainError, Result, StepIndex};

/// Default Jidoka guard enforcing NaN/Inf, grad explosion, MTP gap, and MoE load invariants.
#[derive(Debug, Clone)]
pub struct DefaultJidokaGuard {
    max_grad_norm: f32,
    grad_explosion_factor: f32,
    abort_on_nan_steps: u64,
    max_mtp_gap: f32,
    min_expert_load_ratio: f32,
    consecutive_nan_steps: u64,
    mtp_gap_window: VecDeque<f32>,
}

impl DefaultJidokaGuard {
    /// Creates a validated guard from `JidokaSpec`, rejecting zero `abort_on_nan_steps`
    /// or `f64 -> f32` overflow/underflow to non-finite or non-positive values.
    pub fn try_from_spec(spec: &JidokaSpec) -> Result<Self> {
        if spec.abort_on_nan_steps == 0 {
            return Err(PretrainError::InvalidConfig("abort_on_nan_steps must be >= 1".into()));
        }
        let max_grad_norm = checked_pos_f32(spec.max_grad_norm, "max_grad_norm")?;
        let max_mtp_gap = checked_pos_f32(spec.max_mtp_gap, "max_mtp_gap")?;
        let min_expert_load_ratio =
            checked_pos_f32(spec.min_expert_load_ratio, "min_expert_load_ratio")?;
        if spec.min_expert_load_ratio > 1.0 {
            return Err(PretrainError::InvalidConfig(
                "min_expert_load_ratio must be in (0.0, 1.0]".into(),
            ));
        }
        Ok(Self {
            max_grad_norm,
            grad_explosion_factor: 10.0,
            abort_on_nan_steps: spec.abort_on_nan_steps,
            max_mtp_gap,
            min_expert_load_ratio,
            consecutive_nan_steps: 0,
            mtp_gap_window: VecDeque::with_capacity(MTP_ROLLING_WINDOW),
        })
    }

    /// Overrides the gradient explosion multiplier (default `10.0`).
    pub fn with_grad_explosion_factor(mut self, factor: f32) -> Result<Self> {
        if !factor.is_finite() || factor <= 0.0 {
            return Err(PretrainError::InvalidConfig(
                "grad_explosion_factor must be finite and positive".into(),
            ));
        }
        self.grad_explosion_factor = factor;
        Ok(self)
    }

    /// Returns the current rolling mean of `(mtp_aux - main_ce)` if non-empty.
    #[must_use]
    pub fn rolling_mtp_gap(&self) -> Option<f32> {
        (!self.mtp_gap_window.is_empty())
            .then(|| self.mtp_gap_window.iter().sum::<f32>() / self.mtp_gap_window.len() as f32)
    }

    fn check_non_finite(
        &mut self,
        step: StepIndex,
        loss: &LossBreakdown,
        optim: &OptimStepStats,
    ) -> Option<JidokaVerdict> {
        let bad = !loss.main_ce.is_finite()
            || !loss.mtp_aux.is_finite()
            || !loss.z_loss.is_finite()
            || !loss.total.is_finite()
            || !optim.global_grad_norm.is_finite()
            || optim.had_non_finite_grad;
        if !bad {
            self.consecutive_nan_steps = 0;
            return None;
        }
        self.consecutive_nan_steps += 1;
        let reason =
            format!("non-finite loss/grad at step {step} (n={})", self.consecutive_nan_steps);
        Some(if self.consecutive_nan_steps >= self.abort_on_nan_steps {
            JidokaVerdict::AbortRun { reason }
        } else {
            JidokaVerdict::RollbackToLastVerified { reason }
        })
    }

    fn check_mtp_gap(&mut self, loss: &LossBreakdown) -> Option<JidokaVerdict> {
        if loss.mtp_aux <= 0.0 {
            return None;
        }
        if self.mtp_gap_window.len() == MTP_ROLLING_WINDOW {
            self.mtp_gap_window.pop_front();
        }
        self.mtp_gap_window.push_back(loss.mtp_aux - loss.main_ce);
        if self.mtp_gap_window.len() < MTP_ROLLING_WINDOW {
            return None;
        }
        let gap = self.rolling_mtp_gap()?;
        (gap > self.max_mtp_gap).then(|| JidokaVerdict::RollbackToLastVerified {
            reason: format!(
                "rolling {MTP_ROLLING_WINDOW}-step MTP gap {gap:.4} > {:.4}",
                self.max_mtp_gap
            ),
        })
    }

    fn check_expert_loads(&self, expert_loads: Option<&[f32]>) -> Option<JidokaVerdict> {
        let loads = expert_loads?;
        if loads.is_empty() {
            return Some(JidokaVerdict::RollbackToLastVerified {
                reason: "MoE expert_loads slice is empty".into(),
            });
        }
        loads.iter().enumerate().find_map(|(idx, &r)| {
            (!r.is_finite() || r < self.min_expert_load_ratio).then(|| {
                JidokaVerdict::RollbackToLastVerified {
                    reason: format!(
                        "MoE expert {idx} load {r:.4} < {:.4}",
                        self.min_expert_load_ratio
                    ),
                }
            })
        })
    }
}

impl JidokaGuard for DefaultJidokaGuard {
    fn evaluate(
        &mut self,
        step: StepIndex,
        loss: &LossBreakdown,
        optim: &OptimStepStats,
        expert_loads: Option<&[f32]>,
    ) -> JidokaVerdict {
        if let Some(v) = self.check_non_finite(step, loss, optim) {
            return v;
        }
        let limit = self.max_grad_norm * self.grad_explosion_factor;
        if !limit.is_finite() || optim.global_grad_norm > limit {
            return JidokaVerdict::RollbackToLastVerified {
                reason: format!(
                    "grad norm explosion at step {step}: {:.4} > {limit:.4}",
                    optim.global_grad_norm
                ),
            };
        }
        if let Some(v) = self.check_mtp_gap(loss) {
            return v;
        }
        self.check_expert_loads(expert_loads).unwrap_or(JidokaVerdict::Continue)
    }
}

fn checked_pos_f32(val: f64, name: &str) -> Result<f32> {
    let f = val as f32;
    if !val.is_finite() || val <= 0.0 || !f.is_finite() || f <= 0.0 {
        return Err(PretrainError::InvalidConfig(format!(
            "jidoka.{name} ({val}) must be a finite positive f32"
        )));
    }
    Ok(f)
}

#[cfg(test)]
#[path = "jidoka_tests.rs"]
mod tests;
