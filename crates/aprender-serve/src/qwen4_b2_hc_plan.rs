//! Pure-CPU (always compiled, no CUDA feature required) planner for Q4-CUDA-08h (#8079).
//! Completes launch planning for the remaining 5 merged B=2 kernels (`per_stream_rms`,
//! `hc_post_down`, `hc_stream_mix`, `q8_gemv2`, `q8_gemv2_small_n`).
use crate::qwen4_b2_plan::{
    select_b2_q8_gemv_kernel, Qwen4B2Config, Qwen4B2KernelSpec, QWEN4_B2_MAX_Q8_K,
    QWEN4_B2_SMALL_N_MAX,
};
/// Validate buffer lengths for `qwen4_per_stream_rms_norm` (`x, w, out >= c * h`).
#[rustfmt::skip]
pub fn check_per_stream_rms_lens(x_len: usize, w_len: usize, out_len: usize, cfg: &Qwen4B2Config) -> Result<(), String> {
    let ch = (cfg.n_streams() as usize) * (cfg.n_embd() as usize);
    if x_len < ch || w_len < ch || out_len < ch { return Err("per_stream_rms buffer too short".into()); }
    Ok(())
}
/// Validate buffer lengths for `qwen4_hc_post_down` (`di >= lr + c`, `low >= lr`, `inj >= c`).
#[rustfmt::skip]
pub fn check_hc_post_down_lens(di_len: usize, low_len: usize, inj_len: usize, cfg: &Qwen4B2Config) -> Result<(), String> {
    let (lr, c) = (cfg.hc_low_rank() as usize, cfg.n_streams() as usize);
    if di_len < lr + c || low_len < lr || inj_len < c { return Err("hc_post_down buffer too short".into()); }
    Ok(())
}
/// Validate buffer lengths for `qwen4_hc_stream_mix_sum` (`mix, xn >= c * h`, `out >= h`).
#[rustfmt::skip]
pub fn check_hc_stream_mix_lens(mix_len: usize, xn_len: usize, out_len: usize, cfg: &Qwen4B2Config) -> Result<(), String> {
    let (h, ch) = (cfg.n_embd() as usize, (cfg.n_streams() as usize) * (cfg.n_embd() as usize));
    if mix_len < ch || xn_len < ch || out_len < h { return Err("hc_stream_mix buffer too short".into()); }
    Ok(())
}
/// Plan & validate a B=2 Q8_0 GEMV launch, selecting `1warp` (`n <= 128`) vs `4warp` (`n > 128`).
#[rustfmt::skip]
pub fn plan_q8_gemv2_launch(k: u32, n: u32, w_bytes: usize, x0_len: usize, x1_len: usize, y0_len: usize, y1_len: usize) -> Result<Qwen4B2KernelSpec, String> {
    if k == 0 || !k.is_multiple_of(32) || k > QWEN4_B2_MAX_Q8_K || n == 0 { return Err("q8_gemv2 invalid k/n dims".into()); }
    let row_b = ((k / 32) as usize) * 34;
    let need_w = (n as usize).checked_mul(row_b).ok_or_else(|| "q8_gemv2 weight byte overflow".to_string())?;
    if w_bytes < need_w || x0_len < k as usize || x1_len < k as usize || y0_len < n as usize || y1_len < n as usize { return Err("q8_gemv2 buffer too short".into()); }
    let name = select_b2_q8_gemv_kernel(n);
    let (grid, block) = if n <= QWEN4_B2_SMALL_N_MAX { ((n, 1, 1), (32, 1, 1)) } else { ((n.div_ceil(4), 1, 1), (128, 1, 1)) };
    Ok(Qwen4B2KernelSpec { name, grid, block, shared_mem_bytes: 0 })
}
#[cfg(test)]
#[path = "qwen4_b2_hc_plan_tests.rs"]
mod tests;
