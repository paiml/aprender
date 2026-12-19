//! Pure-CPU (always compiled, no CUDA feature required) planner & MTP verifier for Q4-CUDA-08g (#8079).
use crate::qwen4_b2_plan::Qwen4B2Config;
/// Outcome of a single B=2 `blk.40` (`nextn`) MTP speculative verification step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub enum Qwen4MtpVerifyOutcome {
    #[doc = "Draft token matched `target_tok0`; both `tok0` and bonus `tok1` accepted (`pos + 2`)."] AcceptedBoth { #[doc = "Verified draft token."] tok0: u32, #[doc = "Bonus token from slot 1."] tok1: u32, #[doc = "Advanced KV/GDN cursor."] next_pos: u32 },
    #[doc = "Draft token mismatched `target_tok0`; slot 1 rolled back, only `tok0` accepted (`pos + 1`)."] RejectedDraft { #[doc = "Authoritative token from slot 0."] tok0: u32, #[doc = "Rolled-back KV/GDN cursor."] next_pos: u32 },
}
/// Honest telemetry counters for B=2 MTP speculative decoding (`contracts/qwen4-20pct-faster-v1.yaml`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[rustfmt::skip]
pub struct Qwen4MtpTelemetry {
    #[doc = "Total verification steps executed."] pub steps: u64,
    #[doc = "Total draft tokens proposed by `blk.40`."] pub drafted: u64,
    #[doc = "Total draft tokens accepted by exact greedy match."] pub accepted: u64,
    #[doc = "Total draft rejections requiring KV/GDN rollback."] pub rollbacks: u64,
    #[doc = "Whether native `blk.40` MTP speculation is enabled."] pub mtp_enabled: bool,
    #[doc = "Whether PLE residual path executed inside the forward pass."] pub ple_layer_ran: bool,
}
#[rustfmt::skip]
impl Qwen4MtpTelemetry {
    /// Draft acceptance fraction in `[0.0, 1.0]` (`0.0` when `drafted == 0`).
    #[must_use] pub fn acceptance_rate(&self) -> f64 { if self.drafted == 0 { 0.0 } else { self.accepted as f64 / self.drafted as f64 } }
    /// Effective emitted tokens per verification step (`1.0 + acceptance_rate`, `0.0` when `steps == 0`).
    #[must_use] pub fn tokens_per_step(&self) -> f64 { if self.steps == 0 { 0.0 } else { (self.steps + self.accepted) as f64 / self.steps as f64 } }
}
/// Exact greedy verification for a B=2 `blk.40` MTP step; fail-closed on NaN sentinel (`u32::MAX`) or OOB token IDs.
#[rustfmt::skip]
pub fn verify_mtp_b2_step(draft_tok: u32, target_tok0: u32, target_tok1: u32, vocab_size: u32, cur_pos: u32, tel: &mut Qwen4MtpTelemetry) -> Result<Qwen4MtpVerifyOutcome, String> {
    if target_tok0 == u32::MAX || target_tok1 == u32::MAX { return Err("NaN sentinel in B=2 argmax logits".into()); }
    if vocab_size == 0 || draft_tok >= vocab_size || target_tok0 >= vocab_size || target_tok1 >= vocab_size { return Err("token id out of vocab range".into()); }
    let next_pos_accept = cur_pos.checked_add(2).ok_or_else(|| "cursor position overflow".to_string())?;
    tel.steps += 1; tel.drafted += 1;
    if target_tok0 == draft_tok {
        tel.accepted += 1;
        Ok(Qwen4MtpVerifyOutcome::AcceptedBoth { tok0: target_tok0, tok1: target_tok1, next_pos: next_pos_accept })
    } else {
        tel.rollbacks += 1;
        Ok(Qwen4MtpVerifyOutcome::RejectedDraft { tok0: target_tok0, next_pos: cur_pos + 1 })
    }
}
#[rustfmt::skip]
fn check_min(lens: &[usize], min: usize, msg: &str) -> Result<(), String> {
    if lens.iter().any(|&l| l < min) { Err(msg.into()) } else { Ok(()) }
}
/// Validate all 15 device buffer lengths for `qwen4_fused_gdn_decode2_tiled`.
#[rustfmt::skip]
pub fn check_gdn_b2_lens(qk_lens: [usize; 4], vo_lens: [usize; 4], ab_dt_a_lens: [usize; 6], state_len: usize, cfg: &Qwen4B2Config) -> Result<(), String> {
    let qk_n = (cfg.gdn_nk() as usize).checked_mul(cfg.gdn_dk() as usize).ok_or_else(|| "gdn qk size overflow".to_string())?;
    let nv = cfg.gdn_nv() as usize;
    let v_n = nv.checked_mul(cfg.gdn_dv() as usize).ok_or_else(|| "gdn v size overflow".to_string())?;
    let st_n = v_n.checked_mul(cfg.gdn_dk() as usize).ok_or_else(|| "gdn state size overflow".to_string())?;
    check_min(&qk_lens, qk_n, "gdn_decode2 q/k buffer too short")?;
    check_min(&vo_lens, v_n, "gdn_decode2 v/o buffer too short")?;
    check_min(&ab_dt_a_lens, nv, "gdn_decode2 alpha/beta/dt/a buffer too short")?;
    check_min(&[state_len], st_n, "gdn_decode2 state buffer too short")
}
/// Validate all buffer lengths for fused B=2 MoE (`shexp_gate_up2` + `moe_gate_up2` + `moe_down_shared2`).
/// `w_bytes` = `[gate_exps, up_exps, down_exps, sh_gate, sh_up, sh_down]`; `route_lens` = `[top_ids, top_weights, shexp_gate]`.
#[rustfmt::skip]
#[allow(clippy::too_many_arguments)]
pub fn check_moe_b2_lens(x_lens: [usize; 2], hid_lens: [usize; 2], sh_hid_lens: [usize; 2], out_lens: [usize; 2], w_bytes: [usize; 6], route_lens: [usize; 3], cfg: &Qwen4B2Config) -> Result<(), String> {
    let (h, nf, nx, tk) = (cfg.n_embd() as usize, cfg.n_ff() as usize, cfg.num_experts() as usize, cfg.top_k() as usize);
    let (gu_exp, dn_exp, mid_n) = (nf * (h / 32) * 34, h * (nf / 32) * 34, tk * nf);
    let gu_all = nx.checked_mul(gu_exp).ok_or_else(|| "moe gate/up byte size overflow".to_string())?;
    let dn_all = nx.checked_mul(dn_exp).ok_or_else(|| "moe down byte size overflow".to_string())?;
    check_min(&[x_lens[0], x_lens[1], out_lens[0], out_lens[1]], h, "moe_b2 x/out buffer too short")?;
    check_min(&hid_lens, mid_n, "moe_b2 hidden buffer too short")?;
    check_min(&sh_hid_lens, nf, "moe_b2 hidden buffer too short")?;
    check_min(&w_bytes[..2], gu_all, "moe_b2 routed expert weight buffer too short")?;
    check_min(&[w_bytes[2]], dn_all, "moe_b2 routed expert weight buffer too short")?;
    check_min(&w_bytes[3..5], gu_exp, "moe_b2 shared expert weight buffer too short")?;
    check_min(&[w_bytes[5]], dn_exp, "moe_b2 shared expert weight buffer too short")?;
    check_min(&route_lens[..2], tk, "moe_b2 routing/shexp_gate buffer too short")?;
    check_min(&[route_lens[2]], 1, "moe_b2 routing/shexp_gate buffer too short")
}
#[cfg(test)]
#[path = "qwen4_b2_step_plan_tests.rs"]
mod tests;
