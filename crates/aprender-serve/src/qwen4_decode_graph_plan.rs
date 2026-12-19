//! Pure-CPU (always compiled, no CUDA feature required) validators for `qwen4_decode_graph` (#8079).
#[rustfmt::skip]
pub(crate) fn validate_runner_dims(ne: u32, nf: u32, nx: u32, tk: u32) -> Result<(u32, u32, u32, u32), String> {
    if ne == 0 || ne % 32 != 0 || nf == 0 || nf % 32 != 0 { return Err("MoE dims must be positive multiples of 32".into()); }
    if nx == 0 || tk == 0 || tk > 65_535 { return Err("num_experts must be > 0 and top_k in 1..=65535".into()); }
    if (nf as u64).saturating_mul((ne / 32) as u64).saturating_mul(34) > u32::MAX as u64 { return Err("expert_bytes overflows u32".into()); }
    if (tk as u64).saturating_mul(nf as u64) > (u32::MAX as u64) + 1 { return Err("top_k * n_ff exceeds 2^32".into()); }
    Ok((ne, nf, nx, tk))
}
#[rustfmt::skip]
pub(crate) fn check_routing_ids(top_ids: &[u32], num_experts: u32) -> Result<(), String> { if top_ids.iter().any(|&id| id >= num_experts && id != u32::MAX) { Err("top_ids entry out of range".into()) } else { Ok(()) } }
#[rustfmt::skip]
pub(crate) fn validate_routing_update(top_ids: &[u32], top_wts_len: usize, buf_ids_len: usize, buf_wts_len: usize, num_experts: u32) -> Result<(), String> { if top_ids.len() != buf_ids_len || top_wts_len != buf_wts_len { Err("routing slice length mismatch".into()) } else { check_routing_ids(top_ids, num_experts) } }
#[rustfmt::skip]
pub(crate) fn buffer_len_table(ne: usize, nf: usize, nx: usize, tk: usize) -> Result<[(&'static str, usize); 11], String> {
    if ne == 0 || nf == 0 || ne % 32 != 0 || nf % 32 != 0 { return Err("MoE dims must be positive multiples of 32".into()); }
    let mul = |xs: &[usize]| xs.iter().try_fold(1usize, |a, &v| a.checked_mul(v));
    let sh_b = mul(&[ne, nf / 32, 34]).ok_or_else(|| "Qwen4MoeGraphBuffers size overflow".to_string())?;
    let (Some(gu_b), Some(dn_b), Some(mid_n)) = (mul(&[nx, nf, ne / 32, 34]), nx.checked_mul(sh_b), mul(&[tk, nf])) else { return Err("Qwen4MoeGraphBuffers size overflow".into()); };
    Ok([("x", ne), ("out", ne), ("gate_exps", gu_b), ("up_exps", gu_b), ("down_exps", dn_b), ("top_ids", tk), ("top_weights", tk), ("hidden_mid", mid_n), ("shexp_hidden", nf), ("down_shexp", sh_b), ("shexp_gate", 1)])
}
#[rustfmt::skip]
pub(crate) fn check_buffer_lens(ne: usize, nf: usize, nx: usize, tk: usize, lens: [usize; 11]) -> Result<(), String> {
    let req = buffer_len_table(ne, nf, nx, tk)?;
    if lens.iter().zip(req).any(|(&g, (_, w))| g < w) { Err("Qwen4MoeGraphBuffers length too small".into()) } else { Ok(()) }
}
#[rustfmt::skip]
pub(crate) fn validate_max_seq(max_seq: u32) -> Result<u32, String> { if max_seq == 0 { Err("max_seq must be > 0".into()) } else { Ok(max_seq) } }
#[rustfmt::skip]
pub(crate) fn checked_slot_next(base: u32, delta: u32, max_seq: u32) -> Result<u32, String> { base.checked_add(delta).filter(|&n| n <= max_seq).ok_or_else(|| "slot cursor exceeds max_seq".into()) }
#[rustfmt::skip]
pub(crate) fn new_checked(ne: u32, nf: u32, nx: u32, tk: u32, max_seq: u32) -> Result<(u32, u32, u32, u32, u32), String> { let (ne, nf, nx, tk) = validate_runner_dims(ne, nf, nx, tk)?; Ok((ne, nf, nx, tk, validate_max_seq(max_seq)?)) }
#[rustfmt::skip]
pub(crate) fn commit_checkpoint(checkpoint: &mut Option<u32>, delta: u32, max_seq: u32) -> Result<u32, String> { checked_slot_next(checkpoint.take().ok_or_else(|| "no active MTP checkpoint".to_string())?, delta, max_seq) }
#[rustfmt::skip]
pub(crate) fn combine_errors<T>(first: Result<(), String>, second: Result<T, String>) -> Result<T, String> {
    match (first, second) { (Err(e), Err(se)) => Err(format!("{e}; secondary error: {se}")), (Err(e), Ok(_)) => Err(e), (Ok(()), Err(se)) => Err(se), (Ok(()), Ok(v)) => Ok(v) }
}
#[rustfmt::skip]
pub(crate) fn finish_capture<T>(res: Result<(), String>, end: Result<T, String>) -> Result<T, String> { combine_errors(res, end) }
#[rustfmt::skip]
pub(crate) fn apply_cursor_write<E>(pos: &mut u32, next: u32, write: impl FnOnce(u32) -> Result<(), E>) -> Result<u32, E> { write(next)?; *pos = next; Ok(next) }
#[rustfmt::skip]
pub(crate) fn apply_routing_update<E>(top_ids: &[u32], top_wts_len: usize, buf_ids_len: usize, buf_wts_len: usize, num_experts: u32, write: impl FnOnce() -> Result<(), E>, wrap: impl FnOnce(String) -> E) -> Result<(), E> { validate_routing_update(top_ids, top_wts_len, buf_ids_len, buf_wts_len, num_experts).map_err(wrap)?; write() }
#[rustfmt::skip]
pub(crate) fn run_capture_seq<C, G, E>(ctx: &mut C, validate: Result<(), E>, pre_sync: impl FnOnce() -> Result<(), E>, reset: impl FnOnce(&mut C), begin: impl FnOnce() -> Result<(), E>, enqueue: impl FnOnce(&mut C) -> Result<(), String>, end: impl FnOnce() -> Result<G, String>, wrap: impl FnOnce(String) -> E) -> Result<G, E> { validate?; pre_sync()?; reset(ctx); begin()?; finish_capture(enqueue(ctx), end()).map_err(wrap) }
#[rustfmt::skip]
pub(crate) fn step_mtp_verify<C, E>(ctx: &mut C, draft: u32, target: u32, proposed: &mut u64, accepted: &mut u64, rollbacks: &mut u64, commit2: impl FnOnce(&mut C) -> Result<(), E>, rollback: impl FnOnce(&mut C) -> Result<(), E>) -> Result<bool, E> { *proposed += 1; if draft == target { commit2(ctx)?; *accepted += 1; Ok(true) } else { rollback(ctx)?; *rollbacks += 1; Ok(false) } }
#[cfg(test)]
#[path = "qwen4_decode_graph_plan_tests.rs"]
mod tests;
