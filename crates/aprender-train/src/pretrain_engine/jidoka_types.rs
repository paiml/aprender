//! Jidoka guard types, trait contract, and `PV-PRETRAIN-005` overfit gate predicate.

use serde::{Deserialize, Serialize};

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
