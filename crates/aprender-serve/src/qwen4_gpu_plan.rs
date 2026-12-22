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
pub(crate) fn moe_cache_slot(dt: Qwen4WeightDtype) -> Result<usize, String> { select_moe_family(dt, || 0, || 1) }
#[rustfmt::skip]
pub(crate) fn get_or_init_moe_slot<T, E>(slots: &mut [Option<T>], slot: usize, init: impl FnOnce() -> Result<T, E>, bad_slot: impl FnOnce(String) -> E) -> Result<&mut T, E> {
    let entry = slots.get_mut(slot).ok_or_else(|| bad_slot(format!("invalid MoE cache slot {slot}")))?;
    match entry { Some(v) => Ok(v), None => Ok(entry.insert(init()?)) }
}
#[rustfmt::skip]
pub(crate) fn ud_gu_slot(dt: Qwen4WeightDtype) -> Result<usize, String> { match dt { Qwen4WeightDtype::IQ4XS => Ok(0), Qwen4WeightDtype::Q4K => Ok(1), Qwen4WeightDtype::Q5K => Ok(2), _ => Err("UD MoE gate/up requires IQ4XS, Q4K, or Q5K".into()) } }
#[rustfmt::skip]
pub(crate) fn ud_dn_slot(dt: Qwen4WeightDtype) -> Result<usize, String> { match dt { Qwen4WeightDtype::Q5K => Ok(0), Qwen4WeightDtype::Q6K => Ok(1), _ => Err("UD MoE down requires Q5K or Q6K".into()) } }
#[rustfmt::skip]
pub(crate) fn is_ud_moe_dtypes(dtypes: [u8; 4]) -> bool { dtypes[0] == dtypes[1] && matches!(dtypes[0], 2 | 3 | 5) && matches!(dtypes[2], 3 | 4) && dtypes[3] == 1 }
#[rustfmt::skip]
pub(crate) fn moe_gate_up_args<T>(px: T, pg: T, pu: T, pids: T, pmid: T) -> [T; 5] { [px, pg, pu, pids, pmid] }
#[rustfmt::skip]
pub(crate) fn ud_gu4_args<T: Copy>(px: T, pg: T, pu: T, pids: T, pmid: T, pmid_pad: T) -> [T; 11] { [px, px, px, px, pg, pu, pids, pmid, pmid_pad, pmid_pad, pmid_pad] }
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub(crate) fn ud_dn4_args<T: Copy>(pmid: T, pd: T, pids: T, pw: T, psh: T, psd: T, psg: T, po: T, po_pad: T) -> [T; 17] { [pmid, pmid, pmid, pmid, pd, pids, pw, psh, psh, psh, psh, psd, psg, po, po_pad, po_pad, po_pad] }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct LmHeadDims { pub vocab: u32, pub hidden: u32 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct Bf16WeightPtr(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct F32InputPtr(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct F32OutPtr(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct Q8WeightPtr(pub u64);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct KDim(pub u32);
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct NDim(pub u32);
#[rustfmt::skip]
pub(crate) fn lm_head_bf16_kernel_args(w_bf16: &mut Bf16WeightPtr, x_in: &mut F32InputPtr, logits_out: &mut F32OutPtr) -> [*mut std::ffi::c_void; 3] {
    [(&raw mut w_bf16.0).cast(), (&raw mut x_in.0).cast(), (&raw mut logits_out.0).cast()]
}
#[rustfmt::skip]
pub(crate) fn q8_gemv1_kernel_args(w: &mut Q8WeightPtr, x: &mut F32InputPtr, y: &mut F32OutPtr, k: &mut KDim, n: &mut NDim) -> [*mut std::ffi::c_void; 5] {
    [(&raw mut w.0).cast(), (&raw mut x.0).cast(), (&raw mut y.0).cast(), (&raw mut k.0).cast(), (&raw mut n.0).cast()]
}
#[rustfmt::skip]
pub(crate) fn bf16_gemv1_kernel_args(w: &mut Bf16WeightPtr, x: &mut F32InputPtr, y: &mut F32OutPtr, k: &mut KDim, n: &mut NDim) -> [*mut std::ffi::c_void; 5] {
    [(&raw mut w.0).cast(), (&raw mut x.0).cast(), (&raw mut y.0).cast(), (&raw mut k.0).cast(), (&raw mut n.0).cast()]
}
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
pub(crate) fn dtype_tag_for(dt: Qwen4WeightDtype) -> u8 { match dt { Qwen4WeightDtype::Q8_0 => 1, Qwen4WeightDtype::Q4K => 2, Qwen4WeightDtype::Q5K => 3, Qwen4WeightDtype::Q6K => 4, Qwen4WeightDtype::IQ4XS => 5, _ => 0 } }
#[rustfmt::skip]
fn moe_tag_geom(tag: u8) -> Option<(usize, usize)> { match tag { 1 => Some((32, 34)), 2 => Some((256, 144)), 3 => Some((256, 176)), 4 => Some((256, 210)), 5 => Some((256, 136)), _ => None } }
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
fn check_moe_dims(dtypes: [u8; 4], ne: usize, nf: usize, nx: usize, tk: usize) -> Result<(u32, u32, u32, u32, [(usize, usize); 3]), String> {
    let uniform = (dtypes[0] == 1 || dtypes[0] == 2) && dtypes[1] == dtypes[0] && dtypes[2] == dtypes[0] && dtypes[3] == dtypes[0];
    if !uniform && !is_ud_moe_dtypes(dtypes) { return Err("MoE GPU kernel requires uniform Q8_0/Q4_K or UD-Q4_K_M mixed expert weights".into()); }
    if nx == 0 || tk == 0 || tk > nx || tk > 65_535 { return Err("MoE top_k must be in 1..=min(num_experts, 65535)".into()); }
    let (ne_u, nf_u, nx_u, tk_u) = (to_u32_dim(ne, "MoE dim")?, to_u32_dim(nf, "MoE dim")?, to_u32_dim(nx, "num_experts")?, to_u32_dim(tk, "MoE dim")?);
    let (gu_g, dn_g, sh_g) = (moe_tag_geom(dtypes[0]).ok_or("bad gu dtype")?, moe_tag_geom(dtypes[2]).ok_or("bad dn dtype")?, moe_tag_geom(dtypes[3]).ok_or("bad sh dtype")?);
    if ne == 0 || nf == 0 || ne % gu_g.0 != 0 || nf % dn_g.0 != 0 || nf % sh_g.0 != 0 { return Err("MoE dims not aligned to quant block".into()); }
    Ok((ne_u, nf_u, nx_u, tk_u, [gu_g, dn_g, sh_g]))
}
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_moe_step(dtypes: [u8; 4], ne: usize, nf: usize, nx: usize, tk: usize, lens: [usize; 3], top_ids: &[u32], w_lens: [usize; 4]) -> Result<(u32, u32, u32, u32, usize), String> {
    let (ne_u, nf_u, nx_u, tk_u, [(gu_bs, gu_bb), (dn_bs, dn_bb), (sh_bs, sh_bb)]) = check_moe_dims(dtypes, ne, nf, nx, tk)?;
    if lens[0] != ne || top_ids.len() != tk || lens[1] != tk || lens[2] != nf { return Err("MoE input slice length mismatch".into()); }
    if top_ids.iter().any(|&id| id >= nx_u) { return Err("top_ids entry out of range (>= num_experts)".into()); }
    let mul = |xs: &[usize]| xs.iter().try_fold(1usize, |a, &v| a.checked_mul(v)).ok_or_else(|| "MoE size overflow".to_string());
    let (gu_exp, dn_exp, sh_exp, mid_n) = (mul(&[nf, ne / gu_bs, gu_bb])?, mul(&[ne, nf / dn_bs, dn_bb])?, mul(&[ne, nf / sh_bs, sh_bb])?, mul(&[tk, nf])?);
    if u32::try_from(gu_exp).is_err() || u32::try_from(dn_exp).is_err() || u32::try_from(sh_exp).is_err() || u32::try_from(mid_n).is_err() { return Err("MoE per-expert or mid size overflows u32".into()); }
    let (gu_b, dn_b, sh_b) = (mul(&[nx, gu_exp])?, mul(&[nx, dn_exp])?, sh_exp);
    if w_lens[0] < gu_b || w_lens[1] < gu_b || w_lens[2] < dn_b || w_lens[3] < sh_b { return Err("resident MoE weight buffer shorter than expected".into()); }
    Ok((ne_u, nf_u, nx_u, tk_u, mid_n))
}
#[rustfmt::skip]
pub(crate) fn supports_moe_gpu_qtypes(qtypes: [u32; 4], ne: usize, nf: usize) -> bool {
    let uniform_blk = match qtypes { [8, 8, 8, 8] => Some(32usize), [12, 12, 12, 12] => Some(256usize), _ => None };
    if let Some(blk_sz) = uniform_blk { return ne > 0 && nf > 0 && ne % blk_sz == 0 && nf % blk_sz == 0; }
    let ud_ok = qtypes[0] == qtypes[1] && matches!(qtypes[0], 12 | 13 | 23) && matches!(qtypes[2], 13 | 14) && qtypes[3] == 8;
    ud_ok && ne > 0 && nf > 0 && ne % 256 == 0 && nf % 256 == 0
}
#[rustfmt::skip]
pub(crate) fn supports_moe_gpu_for_reader(reader: &crate::gguf::qwen4_split_reader::Qwen4SplitReader, il: usize, ne: usize, nf: usize) -> bool {
    let ks = ["ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight", "ffn_down_shexp.weight"];
    let mut qts = [0u32; 4];
    for (i, k) in ks.iter().enumerate() {
        let Some(loc) = reader.locate(&format!("blk.{il}.{k}")) else { return false; };
        qts[i] = loc.qtype;
    }
    supports_moe_gpu_qtypes(qts, ne, nf)
}
#[rustfmt::skip]
pub(crate) fn supports_lm_head_gpu_spec(qtype: u32, dims: &[u64], hidden: usize) -> bool {
    let [vocab, cols] = *dims else { return false };
    qtype == 30 && hidden > 0 && vocab > 0 && cols == hidden as u64
        && u32::try_from(vocab).ok().zip(u32::try_from(cols).ok()).and_then(|(r, c)| r.checked_mul(c)?.checked_mul(2)).is_some()
}
#[rustfmt::skip]
pub(crate) fn supports_lm_head_gpu_for_reader(reader: &crate::gguf::qwen4_split_reader::Qwen4SplitReader, hidden: usize) -> bool {
    reader.locate("output.weight").is_some_and(|loc| supports_lm_head_gpu_spec(loc.qtype, &loc.dims, hidden))
}
#[rustfmt::skip]
pub(crate) fn plan_lm_head_init(w_is_bf16: bool, dims: &[u64], hidden: usize) -> Option<LmHeadDims> {
    (w_is_bf16 && supports_lm_head_gpu_spec(30, dims, hidden)).then(|| LmHeadDims { vocab: dims[0] as u32, hidden: dims[1] as u32 })
}
#[rustfmt::skip]
pub(crate) fn plan_lm_head_step(vocab: usize, hidden: usize, x_len: usize, w_is_bf16: bool, w_bytes: usize) -> Result<(u32, u32), String> {
    if !w_is_bf16 { return Err("LM-head GPU requires BF16 output.weight".into()); }
    if vocab == 0 { return Err("LM-head vocab must be positive".into()); }
    if hidden == 0 || x_len != hidden { return Err("LM-head input length mismatch".into()); }
    let (v_u, h_u) = (to_u32_dim(vocab, "vocab")?, to_u32_dim(hidden, "hidden")?);
    let want = v_u.checked_mul(h_u).and_then(|n| n.checked_mul(2)).ok_or_else(|| "LM-head BF16 size overflow".to_string())? as usize;
    if w_bytes < want { return Err("resident LM-head weight buffer shorter than expected".into()); }
    Ok((v_u, h_u))
}
#[rustfmt::skip]
pub(crate) fn supports_q8_matvec_spec(qtype: u32, dims: &[u64], x_len: usize) -> bool {
    let [n, k] = *dims else { return false };
    qtype == 8 && n > 0 && k > 0 && k == x_len as u64 && k % 32 == 0
        && u32::try_from(n).is_ok()
        && u32::try_from(k).ok().and_then(|ku| (ku / 32).checked_mul(34)).is_some()
}
#[rustfmt::skip]
pub(crate) fn supports_bf16_matvec_spec(qtype: u32, dims: &[u64], x_len: usize) -> bool {
    let [n, k] = *dims else { return false };
    qtype == 30 && n > 0 && k > 0 && k <= u64::from(u32::MAX - 32) && k == x_len as u64
        && u32::try_from(n).ok().zip(u32::try_from(k).ok()).and_then(|(r, c)| (r as usize).checked_mul(c as usize)?.checked_mul(2)).is_some()
}
#[rustfmt::skip]
pub(crate) fn supports_dense_gpu_matvec_spec(qtype: u32, dims: &[u64], x_len: usize) -> bool {
    supports_q8_matvec_spec(qtype, dims, x_len) || supports_bf16_matvec_spec(qtype, dims, x_len)
}
#[rustfmt::skip]
pub(crate) fn plan_bf16_matvec(dims: &[u64], x_len: usize, w_is_bf16: bool, w_bytes: usize) -> Result<(u32, u32), String> {
    if !w_is_bf16 { return Err("BF16 matvec GPU requires BF16 weight".into()); }
    let [n, k] = *dims else { return Err("BF16 matvec requires 2D weight".into()) };
    if n == 0 || k == 0 || k > u64::from(u32::MAX - 32) || k != x_len as u64 { return Err("BF16 matvec dim or input length mismatch".into()); }
    let (n_u, k_u) = (to_u32_dim(usize::try_from(n).map_err(|_| "n overflows usize".to_string())?, "n")?, to_u32_dim(x_len, "k")?);
    let want = (n_u as usize).checked_mul(k_u as usize).and_then(|e| e.checked_mul(2)).ok_or_else(|| "BF16 weight size overflow".to_string())?;
    if w_bytes < want { return Err("resident BF16 weight buffer shorter than expected".into()); }
    Ok((k_u, n_u))
}
#[rustfmt::skip]
pub(crate) fn exec_bf16_matvec_step<E>(
    dims: &[u64], x_len: usize, w_is_bf16: bool, w_bytes: usize,
    launch_and_read: impl FnOnce(KDim, NDim, (u32, u32, u32), (u32, u32, u32), u32, &'static str) -> Result<Vec<f32>, E>,
    steps: &mut u64, map_err: impl FnOnce(String) -> E,
) -> Result<Vec<f32>, E> {
    let (k_u, n_u) = plan_bf16_matvec(dims, x_len, w_is_bf16, w_bytes).map_err(map_err)?;
    let out = launch_and_read(KDim(k_u), NDim(n_u), (n_u, 1, 1), (32, 1, 1), 128, "qwen4_bf16_gemv1")?;
    *steps += 1;
    Ok(out)
}
#[rustfmt::skip]
pub(crate) fn plan_q8_matvec(dims: &[u64], x_len: usize, w_is_q8: bool, w_bytes: usize) -> Result<(u32, u32), String> {
    if !w_is_q8 { return Err("Q8_0 matvec GPU requires Q8_0 weight".into()); }
    let [n, k] = *dims else { return Err("Q8_0 matvec requires 2D weight".into()) };
    if n == 0 || k == 0 || k % 32 != 0 || k != x_len as u64 { return Err("Q8_0 matvec dim or input length mismatch".into()); }
    let (n_u, k_u) = (to_u32_dim(usize::try_from(n).map_err(|_| "n overflows usize".to_string())?, "n")?, to_u32_dim(x_len, "k")?);
    let row_b = (k_u / 32).checked_mul(34).ok_or_else(|| "Q8_0 row_bytes overflow".to_string())?;
    let want = (n_u as usize).checked_mul(row_b as usize).ok_or_else(|| "Q8_0 weight size overflow".to_string())?;
    if w_bytes < want { return Err("resident Q8_0 weight buffer shorter than expected".into()); }
    Ok((k_u, n_u))
}
#[rustfmt::skip]
pub(crate) fn ensure_scratch_buf<B, E>(slot: &mut Option<(usize, B)>, need: usize, alloc: impl FnOnce(usize) -> Result<B, E>) -> Result<&mut B, E> {
    if slot.as_ref().is_none_or(|(cap, _)| *cap < need) {
        let buf = alloc(need)?;
        return Ok(&mut slot.insert((need, buf)).1);
    }
    Ok(match slot { Some((_, b)) => b, None => unreachable!() })
}
#[rustfmt::skip]
pub(crate) fn exec_q8_matvec_step<E>(
    dims: &[u64], x_len: usize, w_is_q8: bool, w_bytes: usize,
    launch_and_read: impl FnOnce(KDim, NDim, (u32, u32, u32), (u32, u32, u32), &'static str) -> Result<Vec<f32>, E>,
    steps: &mut u64, map_err: impl FnOnce(String) -> E,
) -> Result<Vec<f32>, E> {
    let (k_u, n_u) = plan_q8_matvec(dims, x_len, w_is_q8, w_bytes).map_err(map_err)?;
    let out = launch_and_read(KDim(k_u), NDim(n_u), (n_u.div_ceil(4), 1, 1), (128, 1, 1), "qwen4_q8_0_gemv1_4warp")?;
    *steps += 1;
    Ok(out)
}
#[rustfmt::skip]
pub(crate) fn plan_q8_matvec_multi(specs: &[(&[u64], bool, usize)], x_len: usize) -> Result<Vec<(KDim, NDim, (u32, u32, u32))>, String> {
    if specs.is_empty() || specs.len() > 3 { return Err("Q8_0 batched matvec requires 1..=3 weights".into()); }
    specs.iter().map(|&(dims, is_q8, bytes)| {
        let (k_u, n_u) = plan_q8_matvec(dims, x_len, is_q8, bytes)?;
        Ok((KDim(k_u), NDim(n_u), (n_u.div_ceil(4), 1, 1)))
    }).collect()
}
#[rustfmt::skip]
pub(crate) fn select_qsa_layer<'a, B, S>(blocks: &'a [B], caches: &'a [Option<S>], il: usize) -> Result<(&'a B, &'a S), String> {
    let blk = blocks.get(il).ok_or_else(|| "invalid layer index".to_string())?;
    Ok((blk, caches.get(il).and_then(Option::as_ref).ok_or_else(|| "layer is not QSA".to_string())?))
}
#[rustfmt::skip]
pub(crate) fn plan_qsa_init(nh: usize, nkv: usize, hd: usize, rot: usize, max_seq: usize) -> Result<(u32, u32, u32, u32, u32, usize), String> {
    if nh == 0 || nkv == 0 || nh % nkv != 0 { return Err("invalid QSA GQA head counts".into()); }
    if !(32..=512).contains(&hd) || !hd.is_power_of_two() { return Err("QSA head_dim must be pow2 in 32..=512".into()); }
    if rot == 0 || rot % 2 != 0 || rot > hd || max_seq == 0 { return Err("invalid QSA rotary_dim or max_seq".into()); }
    let (nh_u, nkv_u, hd_u, rot_u, ms_u) = (to_u32_dim(nh, "n_heads")?, to_u32_dim(nkv, "n_kv")?, to_u32_dim(hd, "head_dim")?, to_u32_dim(rot, "rotary_dim")?, to_u32_dim(max_seq, "max_seq")?);
    if nh_u.checked_add(nkv_u).is_none() || nh_u.checked_mul(hd_u).is_none() { return Err("QSA head dims overflow u32".into()); }
    let kv_u = ms_u.checked_mul(nkv_u).and_then(|v| v.checked_mul(hd_u)).ok_or_else(|| "QSA KV cache size overflows u32".to_string())?;
    Ok((nh_u, nkv_u, hd_u, rot_u, ms_u, kv_u as usize))
}
#[rustfmt::skip]
pub(crate) fn build_qsa_rope_tables(max_seq: usize, rot: usize, rope_theta: f64) -> Result<(Vec<f32>, Vec<f32>), String> {
    if max_seq == 0 || rot == 0 || rot % 2 != 0 || !rope_theta.is_finite() || rope_theta <= 0.0 { return Err("invalid QSA RoPE parameters".into()); }
    let total = max_seq.checked_mul(rot).ok_or_else(|| "QSA RoPE table size overflow".to_string())?;
    let (half, mut cos, mut sin) = (rot / 2, vec![0.0f32; total], vec![0.0f32; total]);
    for pos in 0..max_seq {
        let base = pos * rot;
        for j in 0..half {
            let (s, c) = (pos as f64 * rope_theta.powf(-2.0 * j as f64 / rot as f64)).sin_cos();
            (cos[base + j], cos[base + j + half], sin[base + j], sin[base + j + half]) = (c as f32, c as f32, s as f32, s as f32);
        }
    }
    Ok((cos, sin))
}
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_qsa_step(nh: usize, nkv: usize, hd: usize, max_seq: usize, pos: u32, lens: [usize; 4], qn_f32: bool, kn_f32: bool, qn_b: usize, kn_b: usize) -> Result<(usize, usize), String> {
    if (pos as usize) >= max_seq { return Err("QSA pos out of range (>= max_seq)".into()); }
    let (q_n, kv_n) = (nh.checked_mul(hd).ok_or_else(|| "QSA q size overflow".to_string())?, nkv.checked_mul(hd).ok_or_else(|| "QSA kv size overflow".to_string())?);
    if lens != [q_n, kv_n, kv_n, q_n] { return Err("QSA input slice length mismatch".into()); }
    let hd_bytes = hd.checked_mul(4).ok_or_else(|| "head_dim byte size overflow".to_string())?;
    if !qn_f32 || !kn_f32 || qn_b < hd_bytes || kn_b < hd_bytes { return Err("attn_q_norm / attn_k_norm must be F32 with >= head_dim elements".into()); }
    Ok((q_n, kv_n))
}
#[cfg(test)]
#[path = "qwen4_gpu_plan_tests.rs"]
mod tests;
