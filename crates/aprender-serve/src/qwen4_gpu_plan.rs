//! Pure-CPU (always compiled, no CUDA feature required) validators for `qwen4_gpu_runner` (#8079).
#[rustfmt::skip]
pub(crate) fn combine_launch_sync_generic<E: std::fmt::Display>(launch: Result<(), E>, sync: Result<(), E>, wrap: impl FnOnce(String) -> E) -> Result<(), E> {
    match (launch, sync) { (Err(e), Err(se)) => Err(wrap(format!("{e}; stream sync also failed: {se}"))), (Err(e), Ok(())) => Err(e), (Ok(()), Err(se)) => Err(se), (Ok(()), Ok(())) => Ok(()) }
}
#[rustfmt::skip]
pub(crate) fn to_u32_dim(v: usize, label: &str) -> Result<u32, String> { u32::try_from(v).map_err(|_| format!("{label} overflows u32")) }
#[rustfmt::skip]
pub(crate) fn dtype_tag_id(ggml_type: u32) -> u8 { match ggml_type { 8 => 1, 12 => 2, _ => 0 } }
#[rustfmt::skip]
pub(crate) fn check_layer_access(il: usize, n_blocks: usize, require_gdn: Option<bool>) -> Result<(), String> {
    if il >= n_blocks { Err("invalid layer index".into()) } else if require_gdn == Some(false) { Err("layer is not GDN".into()) } else { Ok(()) }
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
    let (gu_b, dn_b, sh_b, mid_n) = (mul(&[nx, nf, ne / blk_sz, blk_b])?, mul(&[nx, ne, nf / blk_sz, blk_b])?, mul(&[ne, nf / blk_sz, blk_b])?, mul(&[tk, nf])?);
    if w_lens[0] < gu_b || w_lens[1] < gu_b || w_lens[2] < dn_b || w_lens[3] < sh_b { return Err("resident MoE weight buffer shorter than expected".into()); }
    Ok((ne_u, nf_u, nx_u, tk_u, mid_n))
}
#[cfg(test)]
#[path = "qwen4_gpu_plan_tests.rs"]
mod tests;
