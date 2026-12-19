//! Pure-CPU (always compiled, no CUDA feature required) validators for `qwen4_gpu_runner` (#8079).
/// Supported GGUF tensor dtypes preserved natively on `cudaMalloc` device buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub enum Qwen4WeightDtype {
    #[doc = "32-bit float (ggml type 0)."] F32,
    #[doc = "16-bit IEEE float (ggml type 1)."] F16,
    #[doc = "8-bit block quantization, 34 B / 32 elems (ggml type 8)."] Q8_0,
    #[doc = "4-bit K-quant super-block, 144 B / 256 elems (ggml type 12)."] Q4K,
    #[doc = "5-bit K-quant super-block, 176 B / 256 elems (ggml type 13)."] Q5K,
    #[doc = "6-bit K-quant super-block, 210 B / 256 elems (ggml type 14)."] Q6K,
    #[doc = "4-bit non-linear IQ quantization, 18 B / 32 elems (ggml type 20)."] IQ4NL,
    #[doc = "4-bit extra-small IQ quantization, 136 B / 256 elems (ggml type 23)."] IQ4XS,
    #[doc = "16-bit brain float (ggml type 30)."] BF16,
}
#[rustfmt::skip]
pub(crate) fn combine_launch_sync_generic<E: std::fmt::Display>(launch: Result<(), E>, sync: Result<(), E>, wrap: impl FnOnce(String) -> E) -> Result<(), E> {
    match (launch, sync) { (Err(e), Err(se)) => Err(wrap(format!("{e}; stream sync also failed: {se}"))), (Err(e), Ok(())) => Err(e), (Ok(()), Err(se)) => Err(se), (Ok(()), Ok(())) => Ok(()) }
}
#[rustfmt::skip]
pub(crate) fn run_launch_then_sync<E: std::fmt::Display>(l: impl FnOnce() -> Result<(), E>, s: impl FnOnce() -> Result<(), E>, wrap: impl FnOnce(String) -> E) -> Result<(), E> {
    combine_launch_sync_generic(l(), s(), wrap)
}
#[rustfmt::skip]
pub(crate) fn run_two_launches_then_sync<E: std::fmt::Display>(l1: impl FnOnce() -> Result<(), E>, l2: impl FnOnce() -> Result<(), E>, s: impl FnOnce() -> Result<(), E>, wrap: impl FnOnce(String) -> E) -> Result<(), E> {
    combine_launch_sync_generic(l1().and_then(|()| l2()), s(), wrap)
}
#[rustfmt::skip]
pub(crate) fn select_moe_family<T>(dt: Qwen4WeightDtype, q8: impl FnOnce() -> T, q4k: impl FnOnce() -> T) -> Result<T, String> { match dt { Qwen4WeightDtype::Q8_0 => Ok(q8()), Qwen4WeightDtype::Q4K => Ok(q4k()), _ => Err("MoE GPU kernel requires Q8_0 or Q4K".into()) } }
#[rustfmt::skip]
pub(crate) fn moe_kernel_names(dt: Qwen4WeightDtype) -> Result<(&'static str, &'static str), String> { select_moe_family(dt, || ("qwen4_moe_indirect_gate_up_swiglu_q8_0", "qwen4_moe_indirect_down_shared_q8_0"), || ("qwen4_moe_indirect_gate_up_swiglu_q4k", "qwen4_moe_indirect_down_shared_q4k")) }
#[rustfmt::skip]
pub(crate) fn moe_gate_up_args<T>(px: T, pg: T, pu: T, pids: T, pmid: T) -> [T; 5] { [px, pg, pu, pids, pmid] }
#[rustfmt::skip]
pub(crate) fn exec_step_and_read<T, E>(launch_sync: Result<(), E>, read: impl FnOnce() -> Result<T, E>, steps: &mut u64) -> Result<T, E> { launch_sync?; let out = read()?; *steps += 1; Ok(out) }
#[rustfmt::skip]
pub(crate) fn select_gdn_layer<'a, B, S>(blocks: &'a [B], states: &'a [Option<S>], il: usize) -> Result<(&'a B, &'a S), String> {
    let blk = blocks.get(il).ok_or_else(|| "invalid layer index".to_string())?;
    Ok((blk, states.get(il).and_then(Option::as_ref).ok_or_else(|| "layer is not GDN".to_string())?))
}
#[rustfmt::skip]
pub(crate) fn to_u32_dim(v: usize, label: &str) -> Result<u32, String> { u32::try_from(v).map_err(|_| format!("{label} overflows u32")) }
#[rustfmt::skip]
pub(crate) fn dtype_tag_for(dt: Qwen4WeightDtype) -> u8 { match dt { Qwen4WeightDtype::Q8_0 => 1, Qwen4WeightDtype::Q4K => 2, _ => 0 } }
#[rustfmt::skip]
pub(crate) fn gdn_f32_flags(dt_b: Qwen4WeightDtype, ssm_a: Qwen4WeightDtype) -> (bool, bool) { (dt_b == Qwen4WeightDtype::F32, ssm_a == Qwen4WeightDtype::F32) }
#[rustfmt::skip]
pub(crate) fn select_layer<T>(blocks: &[T], il: usize, require_gdn: Option<bool>) -> Result<&T, String> {
    let blk = blocks.get(il).ok_or_else(|| "invalid layer index".to_string())?;
    if require_gdn == Some(false) { Err("layer is not GDN".into()) } else { Ok(blk) }
}
#[rustfmt::skip]
pub(crate) fn checked_gdn_state_elems(nv: usize, dv: usize, dk: usize) -> Result<usize, String> { nv.checked_mul(dv).and_then(|v| v.checked_mul(dk)).ok_or_else(|| "state_elems overflow".into()) }
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_gdn_step(nk: usize, dk: usize, nv: usize, dv: usize, lens: [usize; 5], dt_f32: bool, a_f32: bool, dt_b: usize, a_b: usize) -> Result<(usize, usize), String> {
    let qk_n = nk.checked_mul(dk).ok_or_else(|| "GDN qk size overflow".to_string())?;
    let v_n = nv.checked_mul(dv).ok_or_else(|| "GDN v size overflow".to_string())?;
    if lens != [qk_n, qk_n, v_n, nv, nv] { return Err("GDN input slice length mismatch".into()); }
    let nv_bytes = nv.checked_mul(4).ok_or_else(|| "nv byte size overflow".to_string())?;
    if !dt_f32 || !a_f32 || dt_b < nv_bytes || a_b < nv_bytes { return Err("ssm_dt.bias / ssm_a must be F32 with >= num_v_heads elements".into()); }
    Ok((qk_n, v_n))
}
#[rustfmt::skip]
fn check_moe_dims(dtypes: [u8; 4], ne: usize, nf: usize, nx: usize, tk: usize) -> Result<(u32, u32, u32, u32, usize, usize), String> {
    if !(dtypes[0] == 1 || dtypes[0] == 2) || dtypes[1] != dtypes[0] || dtypes[2] != dtypes[0] || dtypes[3] != dtypes[0] { return Err("MoE GPU kernel requires uniform Q8_0 or Q4_K expert weights".into()); }
    if nx == 0 || tk == 0 || tk > nx || tk > 65_535 { return Err("MoE top_k must be in 1..=min(num_experts, 65535)".into()); }
    let (ne_u, nf_u, nx_u, tk_u) = (to_u32_dim(ne, "MoE dim")?, to_u32_dim(nf, "MoE dim")?, to_u32_dim(nx, "num_experts")?, to_u32_dim(tk, "MoE dim")?);
    let (blk_sz, blk_b) = if dtypes[0] == 1 { (32usize, 34usize) } else { (256usize, 144usize) };
    if ne == 0 || nf == 0 || ne % blk_sz != 0 || nf % blk_sz != 0 { return Err("MoE dims not aligned to quant block".into()); }
    Ok((ne_u, nf_u, nx_u, tk_u, blk_sz, blk_b))
}
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_moe_step(dtypes: [u8; 4], ne: usize, nf: usize, nx: usize, tk: usize, lens: [usize; 3], top_ids: &[u32], w_lens: [usize; 4]) -> Result<(u32, u32, u32, u32, usize), String> {
    let (ne_u, nf_u, nx_u, tk_u, blk_sz, blk_b) = check_moe_dims(dtypes, ne, nf, nx, tk)?;
    if lens[0] != ne || top_ids.len() != tk || lens[1] != tk || lens[2] != nf { return Err("MoE input slice length mismatch".into()); }
    if top_ids.iter().any(|&id| id >= nx_u) { return Err("top_ids entry out of range (>= num_experts)".into()); }
    let mul = |xs: &[usize]| xs.iter().try_fold(1usize, |a, &v| a.checked_mul(v)).ok_or_else(|| "MoE size overflow".to_string());
    let (gu_exp, dn_exp, mid_n) = (mul(&[nf, ne / blk_sz, blk_b])?, mul(&[ne, nf / blk_sz, blk_b])?, mul(&[tk, nf])?);
    if u32::try_from(gu_exp).is_err() || u32::try_from(dn_exp).is_err() || u32::try_from(mid_n).is_err() { return Err("MoE per-expert or mid size overflows u32".into()); }
    let (gu_b, dn_b, sh_b) = (mul(&[nx, gu_exp])?, mul(&[nx, dn_exp])?, dn_exp);
    if w_lens[0] < gu_b || w_lens[1] < gu_b || w_lens[2] < dn_b || w_lens[3] < sh_b { return Err("resident MoE weight buffer shorter than expected".into()); }
    Ok((ne_u, nf_u, nx_u, tk_u, mid_n))
}
#[cfg(test)]
#[path = "qwen4_gpu_plan_tests.rs"]
mod tests;
