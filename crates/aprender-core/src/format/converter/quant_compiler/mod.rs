//! Precision Quantization Compiler (`nagi-quant` mathematical core).
//!
//! Pure-Rust implementation of the mathematical quantization compiler primitives
//! from `nagisanzenin/nagi-quant` (Apache-2.0):
//!
//! - [`allocator`]: Budget-constrained mixed-precision bit-allocation solver.
//! - [`gauge`]: Gauge-invariant transform & rotation primitives.
//! - [`schur_cdq`]: Inversion-free Block-Newton Schur-CDQ, Ledoit-Wolf shrinkage,
//!   IEEE-754 FP16 bracketing, coupled 2D `(d, dmin)` 4-corner KKT, softcap-Fisher
//!   curvature, and deployed-stream `hv_q` Pareto guards.
//! - [`predictive_bridge`]: Pillar XVIII predictive bridge, surrogate identifiability
//!   envelopes, 4-tier screening gate, 3-channel repetition loop detector, and
//!   boilerplate-masked zero-leak scanner.

pub mod allocator;
pub mod gauge;
pub mod predictive_bridge;
pub mod schur_cdq;

pub use predictive_bridge::{
    detect_repetition_loop, evaluate_four_tier_screening_gate, goodhart_inversion_window,
    margin_weighted_risk, trajectory_accuracy_drop, two_regime_phase_check,
    GoodhartInversionReport, LoopDetectionResult, MarginWeightedRisk, PhaseRegime,
    ScreeningCandidate, ScreeningVerdict, TrajectoryAccuracyDrop, TwoRegimePhaseReport,
    ZeroLeakScanner,
};
pub use schur_cdq::{
    apply_lw_shrinkage, bilinear_2d_d_dmin_kkt, cdquant_refine_block,
    check_deployed_stream_pareto_guard, f64_to_f16_bracketing_pair, hessian_ray_scale_f16,
    margin_weighted_token_criticality, softcap_fisher_jacobian_sq, DeployedStreamGuardConfig,
    MARGIN_CLIP_MAX, MARGIN_CLIP_MIN, OMEGA_LW_ETA, OMEGA_SOFTCAP,
};
