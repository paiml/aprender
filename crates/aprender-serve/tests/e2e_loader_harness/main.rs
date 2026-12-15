//! Domain integration test harness for `e2e_loader_harness` (folded per #8853).

mod e2e_batch_inference;
mod fuzz_loader;
mod gh202_gguf_apr_parity;
mod gh278_gpt2_numerical;
mod loading_efficiency_audit;
mod save_tensor_integration;
mod save_tensor_plan_integration;
mod zerocopy_safetensors_tests;
