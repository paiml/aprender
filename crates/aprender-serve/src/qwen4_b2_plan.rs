//! Pure-CPU (always compiled, no CUDA feature required) planner & validator for Q4-CUDA-08f (#8079).
//! Wires the merged Qwen4 B=2 fast CUDA kernels (`08a`–`08e` + `#9131`) into `aprender-serve`.

/// Maximum `K` whose Q8_0 row byte stride (`K / 32 * 34`) fits in `u32`.
pub const QWEN4_B2_MAX_Q8_K: u32 = (u32::MAX / 34) * 32;
/// Small-N threshold (`<= 128`) switching from 4-warp `gemv2` to 1-warp-per-row `gemv2_small_n`.
pub const QWEN4_B2_SMALL_N_MAX: u32 = 128;
/// Validated Qwen4 B=2 speculative-decode layer dimensions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4B2Config {
    n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, n_streams: u32, hc_low_rank: u32,
    gdn_nk: u32, gdn_dk: u32, gdn_nv: u32, gdn_dv: u32, vocab_size: u32, rms_eps: u32,
}
#[rustfmt::skip]
fn check_q8_expert_bytes(rows: u32, cols: u32, label: &str) -> Result<u32, String> {
    if cols == 0 || !cols.is_multiple_of(32) || cols > QWEN4_B2_MAX_Q8_K { return Err(format!("{label} cols invalid")); }
    if rows == 0 { return Err(format!("{label} rows must be positive")); }
    rows.checked_mul((cols / 32) * 34).ok_or_else(|| format!("{label} expert_bytes overflow"))
}
#[rustfmt::skip]
fn check_moe_hc(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, n_streams: u32, hc_low_rank: u32) -> Result<(), String> {
    if num_experts == 0 || top_k == 0 || top_k > num_experts || top_k > 65535 { return Err("invalid MoE num_experts/top_k".into()); }
    if top_k.checked_mul(n_ff).is_none() { return Err("top_k * n_ff overflow".into()); }
    if n_streams == 0 || hc_low_rank == 0 || hc_low_rank.checked_add(n_streams).is_none() { return Err("invalid HC n_streams/hc_low_rank".into()); }
    if n_streams.checked_mul(n_embd).is_none() { return Err("HC stream dims overflow".into()); }
    Ok(())
}
#[rustfmt::skip]
fn check_gdn_vocab(n_embd: u32, gdn_nk: u32, gdn_dk: u32, gdn_nv: u32, gdn_dv: u32, vocab_size: u32, rms_eps: f32) -> Result<(), String> {
    if gdn_nk == 0 || gdn_dk == 0 || !gdn_dk.is_multiple_of(4) || gdn_dk.checked_mul(4).is_none() { return Err("invalid GDN nk/dk".into()); }
    if gdn_nv == 0 || gdn_dv == 0 || !gdn_dv.is_multiple_of(32) || gdn_dv / 32 > 65535 || gdn_nv.checked_mul(gdn_dv).is_none() { return Err("invalid GDN nv/dv".into()); }
    if vocab_size == 0 || vocab_size.checked_mul(n_embd).and_then(|n| n.checked_mul(2)).is_none() { return Err("invalid vocab_size".into()); }
    if !rms_eps.is_finite() || rms_eps < 0.0 { return Err("rms_eps must be finite and non-negative".into()); }
    Ok(())
}
#[rustfmt::skip]
impl Qwen4B2Config {
    /// Validate all Qwen4 B=2 kernel invariants up front (fail-closed, zero panics).
    #[allow(clippy::too_many_arguments)]
    pub fn new(n_embd: u32, n_ff: u32, num_experts: u32, top_k: u32, n_streams: u32, hc_low_rank: u32, gdn_nk: u32, gdn_dk: u32, gdn_nv: u32, gdn_dv: u32, vocab_size: u32, rms_eps: f32) -> Result<Self, String> {
        check_q8_expert_bytes(n_ff, n_embd, "moe_gate_up")?;
        if !n_ff.is_multiple_of(32) { return Err("moe_down cols invalid".into()); }
        check_moe_hc(n_embd, n_ff, num_experts, top_k, n_streams, hc_low_rank)?;
        check_gdn_vocab(n_embd, gdn_nk, gdn_dk, gdn_nv, gdn_dv, vocab_size, rms_eps)?;
        Ok(Self { n_embd, n_ff, num_experts, top_k, n_streams, hc_low_rank, gdn_nk, gdn_dk, gdn_nv, gdn_dv, vocab_size, rms_eps: rms_eps.to_bits() })
    }
    #[doc = "Hidden size."] #[must_use] pub const fn n_embd(&self) -> u32 { self.n_embd } #[doc = "MoE FFN width."] #[must_use] pub const fn n_ff(&self) -> u32 { self.n_ff }
    #[doc = "Expert count."] #[must_use] pub const fn num_experts(&self) -> u32 { self.num_experts } #[doc = "Active experts."] #[must_use] pub const fn top_k(&self) -> u32 { self.top_k }
    #[doc = "HC streams."] #[must_use] pub const fn n_streams(&self) -> u32 { self.n_streams } #[doc = "HC low rank."] #[must_use] pub const fn hc_low_rank(&self) -> u32 { self.hc_low_rank }
    #[doc = "GDN K heads."] #[must_use] pub const fn gdn_nk(&self) -> u32 { self.gdn_nk } #[doc = "GDN K dim."] #[must_use] pub const fn gdn_dk(&self) -> u32 { self.gdn_dk }
    #[doc = "GDN V heads."] #[must_use] pub const fn gdn_nv(&self) -> u32 { self.gdn_nv } #[doc = "GDN V dim."] #[must_use] pub const fn gdn_dv(&self) -> u32 { self.gdn_dv }
    #[doc = "Vocab size."] #[must_use] pub const fn vocab_size(&self) -> u32 { self.vocab_size } #[doc = "RMSNorm eps."] #[must_use] pub const fn rms_eps(&self) -> f32 { f32::from_bits(self.rms_eps) }
}
/// Launch specification for a single Qwen4 B=2 CUDA kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4B2KernelSpec { #[doc = "PTX entry name."] pub name: &'static str, #[doc = "CUDA grid dims."] pub grid: (u32, u32, u32), #[doc = "CUDA block dims."] pub block: (u32, u32, u32), #[doc = "Dynamic shared memory bytes."] pub shared_mem_bytes: u32 }
/// Complete launch plan across all 12 Qwen4 B=2 fast kernels (`08a`–`08e` + `#9131`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4B2LaunchPlan {
    #[doc = "Init HC streams."] pub init_streams: Qwen4B2KernelSpec, #[doc = "Per-stream RMSNorm."] pub per_stream_rms: Qwen4B2KernelSpec, #[doc = "HC post-down."] pub hc_post_down: Qwen4B2KernelSpec,
    #[doc = "HC stream mix."] pub hc_stream_mix: Qwen4B2KernelSpec, #[doc = "4-warp B=2 Q8 GEMV."] pub q8_gemv2: Qwen4B2KernelSpec, #[doc = "1-warp small-N B=2 Q8 GEMV."] pub q8_gemv2_small_n: Qwen4B2KernelSpec,
    #[doc = "Fused B=2 GDN decode."] pub gdn_decode2: Qwen4B2KernelSpec, #[doc = "Indirect B=2 MoE gate+up."] pub moe_gate_up2: Qwen4B2KernelSpec, #[doc = "Indirect B=2 MoE down+shared."] pub moe_down_shared2: Qwen4B2KernelSpec,
    #[doc = "Shared-expert B=2 gate+up."] pub shexp_gate_up2: Qwen4B2KernelSpec, #[doc = "BF16 LM-head GEMV."] pub lm_head_bf16: Qwen4B2KernelSpec, #[doc = "4B device argmax."] pub device_argmax: Qwen4B2KernelSpec,
}
/// Select the optimal B=2 Q8_0 GEMV kernel name for output dimension `n`.
#[must_use]
#[rustfmt::skip]
pub const fn select_b2_q8_gemv_kernel(n: u32) -> &'static str { if n <= QWEN4_B2_SMALL_N_MAX { "qwen4_q8_0_gemv2_1warp" } else { "qwen4_q8_0_gemv2_4warp" } }
/// Validate B=2 MoE routing buffers before GPU upload/launch (`u32::MAX` = unfilled sentinel).
#[rustfmt::skip]
pub fn validate_b2_moe_routing(top_ids: &[u32], top_weights: &[f32], cfg: &Qwen4B2Config) -> Result<(), String> {
    let tk = cfg.top_k() as usize;
    if top_ids.len() != tk || top_weights.len() != tk { return Err("routing slice length must equal top_k".into()); }
    if top_ids.iter().any(|&id| id != u32::MAX && id >= cfg.num_experts()) { return Err("routing expert id out of range".into()); }
    if top_weights.iter().any(|w| !w.is_finite()) { return Err("routing weights must be finite".into()); }
    Ok(())
}
/// Validate buffer lengths for `qwen4_init_streams` (`x >= n_embd`, `out >= n_streams * n_embd`).
#[rustfmt::skip]
pub fn check_init_streams_lens(x_len: usize, out_len: usize, cfg: &Qwen4B2Config) -> Result<(), String> {
    if x_len < cfg.n_embd() as usize || out_len < (cfg.n_streams() as usize) * (cfg.n_embd() as usize) { return Err("init_streams buffer too short".into()); }
    Ok(())
}
/// Validate buffer lengths for `qwen4_bf16_gemv` + `qwen4_device_argmax`.
#[rustfmt::skip]
pub fn check_lm_head_lens(x_len: usize, w_len: usize, logits_len: usize, out_id_len: usize, cfg: &Qwen4B2Config) -> Result<(), String> {
    let (h, v) = (cfg.n_embd() as usize, cfg.vocab_size() as usize);
    if x_len < h || w_len < v * h || logits_len < v || out_id_len == 0 { return Err("lm_head_argmax buffer too short".into()); }
    Ok(())
}
/// Compute exact launch specifications for all 12 Qwen4 B=2 kernels from a validated config.
#[must_use]
#[rustfmt::skip]
pub const fn plan_b2_layer_kernels(cfg: &Qwen4B2Config) -> Qwen4B2LaunchPlan {
    let (h, nf, c, lr, nv, dv, v) = (cfg.n_embd(), cfg.n_ff(), cfg.n_streams(), cfg.hc_low_rank(), cfg.gdn_nv(), cfg.gdn_dv(), cfg.vocab_size());
    Qwen4B2LaunchPlan {
        init_streams: Qwen4B2KernelSpec { name: "qwen4_init_streams", grid: ((c * h).div_ceil(256), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 },
        per_stream_rms: Qwen4B2KernelSpec { name: "qwen4_per_stream_rms_norm", grid: (c, 1, 1), block: (256, 1, 1), shared_mem_bytes: 32 },
        hc_post_down: Qwen4B2KernelSpec { name: "qwen4_hc_post_down", grid: ((lr + c).div_ceil(256), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 },
        hc_stream_mix: Qwen4B2KernelSpec { name: "qwen4_hc_stream_mix_sum", grid: (h.div_ceil(256), 1, 1), block: (256, 1, 1), shared_mem_bytes: 0 },
        q8_gemv2: Qwen4B2KernelSpec { name: "qwen4_q8_0_gemv2_4warp", grid: (h.div_ceil(4), 1, 1), block: (128, 1, 1), shared_mem_bytes: 0 },
        q8_gemv2_small_n: Qwen4B2KernelSpec { name: "qwen4_q8_0_gemv2_1warp", grid: (lr, 1, 1), block: (32, 1, 1), shared_mem_bytes: 0 },
        gdn_decode2: Qwen4B2KernelSpec { name: "qwen4_fused_gdn_decode2_tiled", grid: (nv, dv / 32, 1), block: (32, 1, 1), shared_mem_bytes: 0 },
        moe_gate_up2: Qwen4B2KernelSpec { name: "qwen4_moe_indirect_gate_up_swiglu2_q8_0", grid: (nf.div_ceil(4), cfg.top_k(), 1), block: (128, 1, 1), shared_mem_bytes: 0 },
        moe_down_shared2: Qwen4B2KernelSpec { name: "qwen4_moe_indirect_down_shared2_q8_0", grid: (h.div_ceil(4), 1, 1), block: (128, 1, 1), shared_mem_bytes: 0 },
        shexp_gate_up2: Qwen4B2KernelSpec { name: "qwen4_shexp_gate_up_swiglu2_q8_0", grid: (nf, 1, 1), block: (32, 1, 1), shared_mem_bytes: 0 },
        lm_head_bf16: Qwen4B2KernelSpec { name: "qwen4_bf16_gemv", grid: (v, 1, 1), block: (32, 1, 1), shared_mem_bytes: 128 },
        device_argmax: Qwen4B2KernelSpec { name: "qwen4_device_argmax", grid: (1, 1, 1), block: (256, 1, 1), shared_mem_bytes: 3072 },
    }
}
#[cfg(test)]
#[path = "qwen4_b2_plan_tests.rs"]
mod tests;
