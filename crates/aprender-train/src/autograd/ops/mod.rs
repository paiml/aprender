//! Autograd operations with backward passes
//!
//! This module provides differentiable operations for automatic differentiation.

mod activations;
mod attention;
mod basic;
#[cfg(test)]
mod correctness_tests;
pub(crate) mod matmul;
mod normalize;

// Re-export all public operations
pub use activations::{gelu, relu, softmax, swish};
pub use attention::{attention, attention_causal};
pub(crate) use basic::add_row_bias;
pub use basic::{add, add_scaled, mul, scale, sum};
#[cfg(all(feature = "realizar", feature = "cuda"))]
pub use matmul::pre_warm_realizador_gemm;
pub use matmul::{
    cpu_matmul_calls_count, cuda_matmul_calls_count, is_cuda_matmul_disabled, is_device_strict,
    matmul, matmul_compute, matmul_nt, reset_cpu_matmul_calls, reset_cuda_matmul_calls,
    set_device_strict, transpose, transpose_tracked, DeviceStrictGuard,
};
#[cfg(feature = "gpu")]
pub use matmul::{suppress_per_op_wgpu, unsuppress_per_op_wgpu};
pub use normalize::layer_norm;
pub(crate) use normalize::LayerNormBackward;

pub mod gdn_cuda_bridge;
pub use gdn_cuda_bridge::{require_cuda_bridge, GdnDeviceConfig, GdnDevicePlan};
