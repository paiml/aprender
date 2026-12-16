//! Consolidated core integration tests for `aprender-gpu` (8 -> 1 binary).

mod batched_softmax_falsification;
mod f081_minimal_crash;
mod fkr_008_smem_base_validity;
mod fkr_010_minimal_smem;
mod fkr_011_direct_shared;
mod fkr_012_debug_buffer;
mod launch_counters;
mod rocm_backend_f111;
