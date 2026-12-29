//! Ecosystem-Safe Exact Bilinear Monomial Gauges (`G_stock^eco`, `P_res = I`).

mod bilinear;
mod config;
mod gqa;

#[cfg(test)]
#[path = "gauge_tests.rs"]
mod tests;

pub use bilinear::{apply_prenorm_diagonal_gauge, apply_swiglu_bilinear_gauge};
pub use config::{compute_cauchy_schwarz_scale, GaugeBounds, GaugeConfig};
pub use gqa::apply_gqa_vo_bilinear_gauge;
