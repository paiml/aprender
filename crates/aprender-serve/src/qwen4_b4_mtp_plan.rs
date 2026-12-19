//! Q4-CUDA-09e (#8079): Pure-CPU `B=4` (`K=3` MTP) verification planner & telemetry builder.
/// Device argmax NaN sentinel (`u32::MAX`, matching `QWEN4_ARGMAX_NAN_SENTINEL`).
pub const QWEN4_B4_NAN_SENTINEL: u32 = u32::MAX;
/// Native MoE storage dtype for `B=4` indirect-dispatch verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub enum Qwen4B4MoeDtype {
    #[doc = "34B/32 Q8_0."] Q8_0, #[doc = "136B/256 IQ4_XS."] Iq4Xs,
    #[doc = "144B/256 Q4_K."] Q4K, #[doc = "176B/256 Q5_K."] Q5K, #[doc = "210B/256 Q6_K."] Q6K,
}
/// Exact lossless greedy verification result for one `B=4` (`K=3` draft) MTP step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4K3MtpStepOutcome {
    #[doc = "Accepted drafts (0..=3)."] pub accepted_count: u8,
    #[doc = "Committed token IDs."] pub committed_tokens: [u32; 4],
    #[doc = "Valid committed count (1..=4)."] pub committed_len: u8,
    #[doc = "True if any draft rejected."] pub rolled_back: bool,
    #[doc = "Next sequence cursor."] pub next_pos: u32,
}
/// Measured wall-clock `B=4` (`K=3` MTP) CUDA Graph benchmark telemetry.
#[derive(Debug, Clone, Copy, PartialEq)]
#[rustfmt::skip]
pub struct Qwen4B4GraphBenchReport {
    #[doc = "Graph captured."] pub graph_captured: bool, #[doc = "Graph replays."] pub replay_count: u64,
    #[doc = "Drafts proposed."] pub drafted: u64, #[doc = "Drafts accepted."] pub accepted: u64,
    #[doc = "Rollback steps."] pub rollbacks: u64, #[doc = "Committed tokens."] pub committed_tokens: u64,
    #[doc = "Accept rate."] pub acceptance_rate: f64, #[doc = "Measured replay ms."] pub elapsed_ms: f64,
    #[doc = "Committed tok/s."] pub effective_tok_s: f64,
}
/// Validate `(gate_up_dtype, down_dtype)` for `B=4` MoE kernel dispatch.
#[rustfmt::skip]
pub fn validate_b4_moe_dtypes(gate_up: Qwen4B4MoeDtype, down: Qwen4B4MoeDtype) -> Result<&'static str, String> {
    if gate_up == Qwen4B4MoeDtype::Q6K { return Err("unsupported B=4 MoE gate/up dtype: Q6K".into()); }
    if matches!(down, Qwen4B4MoeDtype::Iq4Xs | Qwen4B4MoeDtype::Q4K) { return Err(format!("unsupported B=4 MoE down dtype: {down:?}")); }
    Ok(if gate_up == Qwen4B4MoeDtype::Q8_0 && down == Qwen4B4MoeDtype::Q8_0 { "q8_0" } else { "ud_q4_k_m" })
}
#[rustfmt::skip]
fn check_k3_ids(vocab: u32, draft_toks: [u32; 3], target_argmax: [u32; 4]) -> Result<(), String> {
    for (i, &t) in target_argmax.iter().enumerate() {
        if t == QWEN4_B4_NAN_SENTINEL { return Err(format!("target_argmax[{i}] is NaN sentinel")); }
        if t >= vocab { return Err(format!("target_argmax[{i}]={t} >= vocab {vocab}")); }
    }
    for (i, &d) in draft_toks.iter().enumerate() {
        if d >= vocab { return Err(format!("draft_toks[{i}]={d} >= vocab {vocab}")); }
    }
    Ok(())
}
/// Verify a `B=4` (`K=3` draft) greedy MTP step, fail-closed on NaN sentinels or OOB IDs.
#[rustfmt::skip]
pub fn verify_k3_greedy_step(cur_pos: u32, max_seq: u32, vocab: u32, draft_toks: [u32; 3], target_argmax: [u32; 4]) -> Result<Qwen4K3MtpStepOutcome, String> {
    if vocab == 0 { return Err("vocab must be positive".into()); }
    if cur_pos >= max_seq { return Err(format!("cur_pos {cur_pos} >= max_seq {max_seq}")); }
    check_k3_ids(vocab, draft_toks, target_argmax)?;
    let mut committed = [target_argmax[0], 0, 0, 0];
    let (mut accepted, mut rejected) = (0u8, false);
    for k in 0..3usize {
        if cur_pos + u32::from(accepted) + 1 >= max_seq { break; }
        if target_argmax[k] != draft_toks[k] { rejected = true; break; }
        accepted += 1; committed[accepted as usize] = target_argmax[k + 1];
    }
    let committed_len = 1 + accepted;
    Ok(Qwen4K3MtpStepOutcome { accepted_count: accepted, committed_tokens: committed, committed_len, rolled_back: rejected, next_pos: cur_pos + u32::from(committed_len) })
}
/// Build a `Qwen4B4GraphBenchReport` from measured counters and `Instant::now()` elapsed ms.
#[must_use]
#[rustfmt::skip]
pub fn build_b4_graph_report(graph_captured: bool, replay_count: u64, drafted: u64, accepted: u64, rollbacks: u64, committed_tokens: u64, elapsed_ms: f64) -> Qwen4B4GraphBenchReport {
    let acceptance_rate = if drafted > 0 { accepted as f64 / drafted as f64 } else { 0.0 };
    let effective_tok_s = if elapsed_ms.is_finite() && elapsed_ms > 0.0 { committed_tokens as f64 * 1000.0 / elapsed_ms } else { 0.0 };
    Qwen4B4GraphBenchReport { graph_captured, replay_count, drafted, accepted, rollbacks, committed_tokens, acceptance_rate, elapsed_ms, effective_tok_s }
}
#[cfg(test)]
#[path = "qwen4_b4_mtp_plan_tests.rs"]
mod tests;
