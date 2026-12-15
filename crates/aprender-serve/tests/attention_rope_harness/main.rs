//! Domain integration test harness for `attention_rope_harness` (folded per #8853).

mod gqa_attention_parity;
mod layer_boundary_tests;
mod layers_coverage;
mod layers_deep_coverage;
mod paged_kv_coverage;
mod residual_add_parity;
mod rope_kernel_parity;
mod rope_parity;
mod swiglu_ffn_tests;
