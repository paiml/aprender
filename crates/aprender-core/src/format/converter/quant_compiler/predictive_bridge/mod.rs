//! Pillar XVIII Predictive Bridge, 4-Tier Screening Gate, Loop Detector, and Zero-Leak Scanner.

mod risk;

pub use risk::{
    margin_weighted_risk, trajectory_accuracy_drop, MarginWeightedRisk, TrajectoryAccuracyDrop,
};
