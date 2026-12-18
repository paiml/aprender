//! Pure-CPU (always compiled, no CUDA feature required) validators for `qwen4_decode_graph` (#8079).
#[rustfmt::skip]
pub(crate) fn validate_runner_dims(ne: u32, nf: u32, nx: u32, tk: u32) -> Result<(), String> {
    if ne == 0 || ne % 32 != 0 || nf == 0 || nf % 32 != 0 { return Err("MoE dims must be positive multiples of 32".into()); }
    if nx == 0 || tk == 0 || tk > 65_535 { return Err("num_experts must be > 0 and top_k in 1..=65535".into()); }
    if (nf as u64).saturating_mul((ne / 32) as u64).saturating_mul(34) > u32::MAX as u64 { return Err("expert_bytes overflows u32".into()); }
    if tk.checked_mul(nf).is_none() { return Err("top_k * n_ff overflows u32".into()); }
    Ok(())
}
#[rustfmt::skip]
pub(crate) fn check_routing_ids(top_ids: &[u32], num_experts: u32) -> Result<(), String> {
    if top_ids.iter().any(|&id| id >= num_experts && id != u32::MAX) { Err("top_ids entry out of range".into()) } else { Ok(()) }
}
#[rustfmt::skip]
pub(crate) fn validate_routing_update(top_ids: &[u32], top_wts_len: usize, buf_ids_len: usize, buf_wts_len: usize, num_experts: u32) -> Result<(), String> {
    if top_ids.len() != buf_ids_len || top_wts_len != buf_wts_len { return Err("routing slice length mismatch".into()); }
    check_routing_ids(top_ids, num_experts)
}
#[rustfmt::skip]
pub(crate) fn check_buffer_lens(ne: usize, nf: usize, nx: usize, tk: usize, lens: [usize; 11]) -> Result<(), String> {
    if ne == 0 || nf == 0 || ne % 32 != 0 || nf % 32 != 0 { return Err("MoE dims must be positive multiples of 32".into()); }
    let mul = |xs: &[usize]| xs.iter().try_fold(1usize, |a, &v| a.checked_mul(v));
    let (Some(gu_b), Some(dn_b), Some(sh_b), Some(mid_n)) = (mul(&[nx, nf, ne / 32, 34]), mul(&[nx, ne, nf / 32, 34]), mul(&[ne, nf / 32, 34]), mul(&[tk, nf])) else { return Err("Qwen4MoeGraphBuffers size overflow".into()); };
    let req = [ne, ne, gu_b, gu_b, dn_b, tk, tk, mid_n, nf, sh_b, 1];
    if lens.iter().zip(req).any(|(&g, w)| g < w) { Err("Qwen4MoeGraphBuffers length too small".into()) } else { Ok(()) }
}
#[rustfmt::skip]
pub(crate) fn checked_slot_next(base: u32, delta: u32, max_seq: u32) -> Result<u32, String> {
    base.checked_add(delta).filter(|&n| n <= max_seq).ok_or_else(|| "slot cursor exceeds max_seq".into())
}
#[rustfmt::skip]
pub(crate) fn combine_errors<T>(first: Result<(), String>, second: Result<T, String>) -> Result<T, String> {
    match (first, second) {
        (Err(e), Err(se)) => Err(format!("{e}; secondary error: {se}")),
        (Err(e), Ok(_)) => Err(e), (Ok(()), Err(se)) => Err(se), (Ok(()), Ok(v)) => Ok(v),
    }
}
#[cfg(test)]
#[path = "qwen4_decode_graph_plan_tests.rs"]
mod tests;
