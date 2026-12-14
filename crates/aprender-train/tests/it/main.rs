//! Consolidated integration-test harness for `aprender-train` (BP-38, #8498).

mod autograd_integration;
mod chaos_llama;
mod contract_traits;
mod cuda_cublas_parity;
mod distributed_integration;
mod gradient_llama;
mod integrity_test;
mod llm_training_integration;
mod loss_function_accuracy;
mod merged_adapter_logits_parity;
mod mutation_resistant_llama;
mod normalization_correctness;
mod pretokenize_shard_roundtrip;
mod probar_tui_compliance;
mod property_curriculum;
mod property_eval;
mod property_llama;
mod quality_test;
mod qwen4_merged_logits_parity;
mod qwen4_seeded_fixture;
mod run_tracing_test;
mod runtime_wiring_pins;
mod ship_two_001_const_pinning;
mod storage_test;
mod tui_snapshot_test;
mod wgpu_cuda_parity;
