//! Jidoka (stop-the-line) training guards and `PV-PRETRAIN-005` overfit gate predicate.

use std::collections::VecDeque;

use serde::{Deserialize, Serialize};

use super::config::JidokaSpec;
use super::{LossBreakdown, StepIndex};

/// Rolling window size for Multi-Token Prediction gap monitoring (`PV-PRETRAIN-006`).
pub const MTP_ROLLING_WINDOW: usize = 50;

/// Optimizer step telemetry inspected by `JidokaGuard`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct OptimStepStats {
    pub global_grad_norm: f32,
    pub clipped: bool,
    pub max_param_update_rms: f32,
    pub had_non_finite_grad: bool,
}

/// Action returned by `JidokaGuard::evaluate` after each step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JidokaVerdict {
    Continue,
    RollbackToLastVerified { reason: String },
    AbortRun { reason: String },
}

/// Stop-the-line health monitor contract (`PV-PRETRAIN-006`).
pub trait JidokaGuard: Send {
    fn evaluate(
        &mut self,
        step: StepIndex,
        loss: &LossBreakdown,
        optim: &OptimStepStats,
        expert_loads: Option<&[f32]>,
    ) -> JidokaVerdict;
}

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
    /// Creates a guard configured from `JidokaSpec`.
    #[must_use]
    pub fn from_spec(spec: &JidokaSpec) -> Self {
        Self {
            max_grad_norm: spec.max_grad_norm as f32,
            grad_explosion_factor: 10.0,
            abort_on_nan_steps: spec.abort_on_nan_steps,
            max_mtp_gap: spec.max_mtp_gap as f32,
            min_expert_load_ratio: spec.min_expert_load_ratio as f32,
            consecutive_nan_steps: 0,
            mtp_gap_window: VecDeque::with_capacity(MTP_ROLLING_WINDOW),
        }
    }

    /// Overrides the gradient explosion multiplier (default `10.0`).
    #[must_use]
    pub const fn with_grad_explosion_factor(mut self, factor: f32) -> Self {
        self.grad_explosion_factor = factor;
        self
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
        expert_loads?.iter().enumerate().find_map(|(idx, &r)| {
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
        if optim.global_grad_norm > limit {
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

/// Summary of an overfit falsification run (`PV-PRETRAIN-005`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OverfitRunResult {
    pub step_count: u64,
    pub final_loss_milli_nats: u64,
    pub had_nan: bool,
}

/// Decision emitted by `eval_overfit_gate` (`PV-PRETRAIN-005`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OverfitGateVerdict {
    Pass,
    HaltJidoka,
}

/// Mirrors Lean 4 `AprenderLean.Core.Pretrain.PV005.evalOverfitGate`.
#[must_use]
pub const fn eval_overfit_gate(
    max_steps: u64,
    threshold_milli_nats: u64,
    result: &OverfitRunResult,
) -> OverfitGateVerdict {
    if !result.had_nan
        && result.step_count <= max_steps
        && result.final_loss_milli_nats < threshold_milli_nats
    {
        OverfitGateVerdict::Pass
    } else {
        OverfitGateVerdict::HaltJidoka
    }
}
