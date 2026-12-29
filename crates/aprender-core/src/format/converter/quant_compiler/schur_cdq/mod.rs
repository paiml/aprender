//! Inversion-Free Block-Newton Schur-CDQ Quantization Compiler Primitives.

mod kkt_scales;
mod shrinkage;

pub use kkt_scales::{bilinear_2d_d_dmin_kkt, f64_to_f16_bracketing_pair, hessian_ray_scale_f16};
pub use shrinkage::{apply_lw_shrinkage, OMEGA_LW_ETA};
