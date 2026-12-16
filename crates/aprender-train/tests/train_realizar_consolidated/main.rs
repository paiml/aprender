//! Consolidated realizar-gated integration tests for `aprender-train` (7 -> 1 binary).
#![cfg(feature = "realizar")]

mod qwen4_qsa_attn;
mod qwen4_qsa_ops;
mod qwen4_real_block_backward_cli;
mod qwen4_real_gdn_block;
mod qwen4_real_gdn_load;
mod qwen4_real_qsa_block;
mod qwen4_receipt;
