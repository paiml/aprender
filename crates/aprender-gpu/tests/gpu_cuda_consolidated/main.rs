//! Consolidated CUDA-gated integration tests for `aprender-gpu` (16 -> 1 binary).
#![cfg(feature = "cuda")]

mod coverage_ptx_generators;
mod gdn_conv_gates_bwd_ptx;
mod gdn_delta_bptt_bwd_ptx;
mod gdn_delta_scan_states_ptx;
mod gdn_hc_mix_seq_ptx;
mod gdn_moe_gate_bwd_ptx;
mod gdn_norm_bwd_ptx;
mod gdn_prewarm_manifest;
mod gdn_qsa_bwd_ptx;
mod golden_elementwise_kernels;
mod kernel_validation;
mod loop_splitting_f051;
mod lz4_fkr;
mod lz4_hash_table_fkr;
mod memory_coalescing_f034;
mod token_sync_f066;
