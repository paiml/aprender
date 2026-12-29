//! Inversion-Free Block-Newton Schur-CDQ Quantization Compiler Primitives.

mod cdq;
mod kkt_scales;
mod pareto;
mod shrinkage;

#[cfg(test)]
#[path = "schur_cdq_tests.rs"]
mod tests;

pub use cdq::cdquant_refine_block;
pub use kkt_scales::{bilinear_2d_d_dmin_kkt, f64_to_f16_bracketing_pair, hessian_ray_scale_f16};
pub use pareto::{
    check_deployed_stream_pareto_guard, margin_weighted_token_criticality,
    softcap_fisher_jacobian_sq, DeployedStreamGuardConfig, MARGIN_CLIP_MAX, MARGIN_CLIP_MIN,
    OMEGA_SOFTCAP,
};
pub use shrinkage::{apply_lw_shrinkage, OMEGA_LW_ETA};
