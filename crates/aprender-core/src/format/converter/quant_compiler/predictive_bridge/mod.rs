//! Pillar XVIII Predictive Bridge, 4-Tier Screening Gate, Loop Detector, and Zero-Leak Scanner.

mod goodhart;
mod phase;
mod risk;
mod screening;

pub use goodhart::{goodhart_inversion_window, GoodhartInversionReport};
pub use phase::{two_regime_phase_check, PhaseRegime, TwoRegimePhaseReport};
pub use risk::{
    margin_weighted_risk, trajectory_accuracy_drop, MarginWeightedRisk, TrajectoryAccuracyDrop,
};
pub use screening::{evaluate_four_tier_screening_gate, ScreeningCandidate, ScreeningVerdict};
