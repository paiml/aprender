//! QWEN4-001 Q4-MTP-01 (#8079): native `blk.{n_layer}` (`nextn`) MTP speculative decode + rollback.

use crate::gguf::ops::rms_norm;
use crate::qwen4_cpu_runner::Qwen4CpuRunner;
use crate::qwen4_exp_attn::{AttnCache, OpResult};
use crate::qwen4_mtp_cpu::verify_mtp_draft;
use crate::qwen4_qmat::QMat;
const MTP_REQUIRED: &str = "\
    nextn.enorm.weight nextn.hnorm.weight nextn.eh_proj.weight \
    nextn.hc_head_norm.weight nextn.hc_head_down.weight nextn.hc_head_up.weight \
    hc_attn_norm.weight hc_attn_down_inject.weight hc_attn_up.weight \
    attn_q.weight attn_k.weight attn_v.weight attn_output.weight attn_q_norm.weight attn_k_norm.weight \
    indexer.q_proj.weight indexer.k_proj.weight indexer.q_norm.weight indexer.k_norm.weight \
    hc_ffn_norm.weight hc_ffn_down_inject.weight hc_ffn_up.weight \
    ffn_gate_inp.weight ffn_gate_exps.weight ffn_up_exps.weight ffn_down_exps.weight \
    ffn_gate_shexp.weight ffn_up_shexp.weight ffn_down_shexp.weight ffn_gate_inp_shexp.weight";

/// Validated metadata for the trailing `blk.{n_layer}` (`nextn`) MTP head.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MtpHeadSpec {
    /// Block index of the MTP head (`meta.n_layer`, e.g. `40` for Qwen4-35B-A3B).
    pub mtp_layer: usize,
}
#[rustfmt::skip]
impl MtpHeadSpec {
    /// Verifies all 30 required `blk.{n_layer}` MTP tensors exist with valid `enorm`/`hnorm`/`eh_proj` shapes.
    pub fn from_runner(runner: &Qwen4CpuRunner) -> OpResult<Option<Self>> {
        let meta = &runner.config().meta;
        if meta.nextn_predict_layers == 0 { return Ok(None); }
        let il = usize::try_from(meta.n_layer).map_err(|_| "mtp layer index overflows usize")?;
        for s in MTP_REQUIRED.split_whitespace() {
            let n = format!("blk.{il}.{s}");
            if runner.reader().locate(&n).is_none() { return Err(format!("missing required MTP tensor {n}")); }
        }
        let (h, ch) = (runner.hc_shape().hidden as u64, (runner.hc_shape().count * runner.hc_shape().hidden) as u64);
        for (suf, want) in [("nextn.enorm.weight", &[h][..]), ("nextn.eh_proj.weight", &[h, 2 * h][..])] {
            let n = format!("blk.{il}.{suf}");
            if runner.reader().locate(&n).ok_or_else(|| format!("missing {n}"))?.dims.as_slice() != want { return Err(format!("{n}: dims != {want:?}")); }
        }
        let hn = format!("blk.{il}.nextn.hnorm.weight");
        let hdims = &runner.reader().locate(&hn).ok_or_else(|| format!("missing {hn}"))?.dims;
        if hdims.contains(&0) || hdims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)) != Some(ch) { return Err(format!("{hn}: dims {hdims:?} product != {ch}")); }
        Ok(Some(Self { mtp_layer: il }))
    }
}
/// Telemetry emitted by MTP speculative decoding.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MtpDecodeTelemetry {
    /// True when the `blk.{n_layer}` MTP head was active during decode.
    pub mtp_enabled: bool,
    /// Block index of the MTP head when enabled.
    pub mtp_layer: Option<usize>,
    /// Total draft tokens proposed by the MTP head.
    pub speculative_tokens_drafted: usize,
    /// Draft tokens accepted by exact target verification.
    pub speculative_tokens_accepted: usize,
    /// Draft tokens rejected, triggering KV/GDN/PLE/MTP state rollback.
    pub speculative_rollbacks: usize,
    /// Total generated tokens emitted (target + accepted drafts).
    pub total_tokens_emitted: usize,
}
#[rustfmt::skip]
impl MtpDecodeTelemetry {
    /// Fraction of drafted tokens accepted (`0.0` when no drafts were proposed).
    #[must_use] pub fn acceptance_rate(&self) -> f64 { if self.speculative_tokens_drafted == 0 { 0.0 } else { self.speculative_tokens_accepted as f64 / self.speculative_tokens_drafted as f64 } }
}
#[rustfmt::skip]
fn argmax_token(logits: &[f32]) -> OpResult<u32> {
    if logits.is_empty() { return Err("empty logits".into()); }
    let mut best = 0usize;
    for (i, &v) in logits.iter().enumerate().skip(1) { if v.total_cmp(&logits[best]) == std::cmp::Ordering::Greater { best = i; } }
    u32::try_from(best).map_err(|_| format!("argmax token {best} overflows u32"))
}
/// Native 1-step `blk.{n_layer}` (`nextn`) MTP speculative decoder with exact state rollback.
pub struct Qwen4MtpDecoder {
    spec: Option<MtpHeadSpec>,
    mtp_cache: AttnCache,
}

#[rustfmt::skip]
impl Qwen4MtpDecoder {
    /// Validates MTP metadata/tensors on `runner` and initializes cold MTP QSA cache.
    pub fn from_runner(runner: &Qwen4CpuRunner) -> OpResult<Self> { Ok(Self { spec: MtpHeadSpec::from_runner(runner)?, mtp_cache: AttnCache::new() }) }
    /// True when a `blk.{n_layer}` MTP head is present and validated.
    #[must_use] pub fn is_enabled(&self) -> bool { self.spec.is_some() }
    /// Returns the MTP block index when enabled.
    #[must_use] pub fn mtp_layer(&self) -> Option<usize> { self.spec.map(|s| s.mtp_layer) }
    /// Resets the MTP QSA attention cache to cold state.
    pub fn reset(&mut self) { self.mtp_cache = AttnCache::new(); }
    /// Runs one quantized `blk.{n_layer}` MTP draft step and returns the greedy draft token.
    pub fn draft_token(&mut self, runner: &Qwen4CpuRunner, tok: u32, trunk_streams: &[f32]) -> OpResult<u32> {
        let il = self.spec.ok_or("MTP head is not enabled")?.mtp_layer;
        let hc = runner.hc_shape();
        let (h, c, ch) = (hc.hidden, hc.count, hc.count * hc.hidden);
        if trunk_streams.len() != ch { return Err(format!("trunk_streams len {} != {ch}", trunk_streams.len())); }
        let (emb, enorm, hnorm) = (runner.embed_row(tok)?, runner.f32s(&format!("blk.{il}.nextn.enorm.weight"))?, runner.f32s(&format!("blk.{il}.nextn.hnorm.weight"))?);
        let eh_raw = runner.raw(&format!("blk.{il}.nextn.eh_proj.weight"))?;
        let eh = QMat::new(&eh_raw.0, eh_raw.1, &eh_raw.2, &eh_raw.3)?;
        let e_n = rms_norm(&emb, &enorm, hc.eps);
        let h_n: Vec<f32> = trunk_streams.chunks_exact(h).zip(hnorm.chunks_exact(h)).flat_map(|(a, b)| rms_norm(a, b, hc.eps)).collect();
        let (mut x, mut cat) = (Vec::with_capacity(ch), vec![0.0f32; 2 * h]);
        cat[..h].copy_from_slice(&e_n);
        for s in 0..c { cat[h..].copy_from_slice(&h_n[s * h..(s + 1) * h]); x.extend_from_slice(&eh.matvec(&cat)?); }
        let mut staged = self.mtp_cache.clone();
        let out_streams = runner.run_qsa_moe_layer(il, &mut staged, x)?;
        let logits = runner.logits_with_hc(&out_streams, &format!("blk.{il}.nextn.hc_head"))?;
        self.mtp_cache = staged; argmax_token(&logits)
    }
    /// Prefills `prompt_tokens` and greedily generates using native `blk.{n_layer}` MTP speculation.
    pub fn generate_greedy_mtp(&mut self, runner: &mut Qwen4CpuRunner, prompt_tokens: &[u32], max_new_tokens: usize, eos_id: Option<u32>) -> OpResult<(Vec<u32>, MtpDecodeTelemetry)> {
        self.generate_greedy_mtp_with_drafter(runner, prompt_tokens, max_new_tokens, eos_id, Self::draft_token)
    }
    fn speculate_step<F>(&mut self, runner: &mut Qwen4CpuRunner, t0: u32, streams: &[f32], vocab: usize, max_new: usize, eos_id: Option<u32>, out: &mut Vec<u32>, tel: &mut MtpDecodeTelemetry, drafter: &mut F) -> OpResult<Option<(Vec<f32>, Vec<f32>)>>
    where F: FnMut(&mut Self, &Qwen4CpuRunner, u32, &[f32]) -> OpResult<u32> {
        let (mtp_snap, draft) = (self.mtp_cache.clone(), drafter(self, runner, t0, streams)?);
        tel.speculative_tokens_drafted += 1;
        let (l1, s1) = runner.forward_token_with_streams(t0)?;
        let state_snap = runner.snapshot_state();
        let (l2, s2) = runner.forward_token_with_streams(draft)?;
        if verify_mtp_draft(&[draft as usize], &[&l1, &l2], vocab).map_err(|e| e.to_string())?.accepted_draft_count == 1 {
            tel.speculative_tokens_accepted += 1; out.push(draft);
            if eos_id == Some(draft) || out.len() == max_new { runner.restore_state(state_snap)?; return Ok(None); }
            return Ok(Some((l2, s2)));
        }
        runner.restore_state(state_snap)?; self.mtp_cache = mtp_snap; tel.speculative_rollbacks += 1;
        Ok(Some((l1, s1)))
    }
    /// Speculative greedy decode using a custom drafter closure (for deterministic accept/reject tests).
    pub fn generate_greedy_mtp_with_drafter<F>(&mut self, runner: &mut Qwen4CpuRunner, prompt_tokens: &[u32], max_new_tokens: usize, eos_id: Option<u32>, mut drafter: F) -> OpResult<(Vec<u32>, MtpDecodeTelemetry)>
    where F: FnMut(&mut Self, &Qwen4CpuRunner, u32, &[f32]) -> OpResult<u32> {
        if prompt_tokens.is_empty() { return Err("prompt_tokens must not be empty".into()); }
        runner.reset(); self.reset();
        let mut tel = MtpDecodeTelemetry { mtp_enabled: self.is_enabled(), mtp_layer: self.mtp_layer(), ..Default::default() };
        let (mut logits, mut streams) = (Vec::new(), Vec::new());
        for &t in prompt_tokens { (logits, streams) = runner.forward_token_with_streams(t)?; }
        let (vocab, mut out) = (logits.len(), Vec::with_capacity(max_new_tokens));
        while out.len() < max_new_tokens {
            let t0 = argmax_token(&logits)?; out.push(t0);
            if eos_id == Some(t0) || out.len() == max_new_tokens { break; }
            if tel.mtp_enabled && runner.position() + 1 < runner.config().max_ctx {
                let Some(next) = self.speculate_step(runner, t0, &streams, vocab, max_new_tokens, eos_id, &mut out, &mut tel, &mut drafter)? else { break; };
                (logits, streams) = next;
            } else { (logits, streams) = runner.forward_token_with_streams(t0)?; }
        }
        tel.total_tokens_emitted = out.len();
        Ok((out, tel))
    }
}
#[cfg(test)]
#[path = "qwen4_mtp_spec_tests.rs"]
mod tests;
