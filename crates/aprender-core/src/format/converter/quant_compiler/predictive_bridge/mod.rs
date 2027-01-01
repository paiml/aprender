//! Pillar XVIII Predictive Bridge, 4-Tier Screening Gate, Loop Detector, and Zero-Leak Scanner.

mod boilerplate;
mod goodhart;
mod loop_detector;
mod phase;
mod risk;
mod screening;
mod zero_leak;

#[cfg(test)]
#[path = "predictive_bridge_tests.rs"]
mod tests;

pub use goodhart::{goodhart_inversion_window, GoodhartInversionReport};
pub use loop_detector::{detect_repetition_loop, LoopDetectionResult};
pub use phase::{two_regime_phase_check, PhaseRegime, TwoRegimePhaseReport};
pub use risk::{
    margin_weighted_risk, trajectory_accuracy_drop, MarginWeightedRisk, TrajectoryAccuracyDrop,
};
pub use screening::{evaluate_four_tier_screening_gate, ScreeningCandidate, ScreeningVerdict};
pub use zero_leak::ZeroLeakScanner;
