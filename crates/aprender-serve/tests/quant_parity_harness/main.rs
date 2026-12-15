//! Domain integration test harness for `quant_parity_harness` (folded per #8853).

mod debug_q4_ptx;
mod par001_dequant_parity;
mod proptest_q4_simd;
mod proptest_quantize;
mod q4_matmul_debug;
mod q4k_gemv_parity;
mod q4k_gemv_probador_tui;
mod q5k_q6k_gemm_row_parity;
mod test_qkv_parity;
