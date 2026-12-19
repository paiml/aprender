//! Pure-CPU (always compiled, no CUDA feature required) multi-layer B=2 MTP session planner (#8079).
use crate::qwen4_b2_step_plan::{verify_mtp_b2_step, Qwen4MtpTelemetry, Qwen4MtpVerifyOutcome};
/// Pure-CPU cursor, rollback, and telemetry state machine for a multi-layer B=2 MTP session.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4B2RollbackPlan { max_seq: u32, cur_pos: u32, saved_pos: u32, telemetry: Qwen4MtpTelemetry }
#[rustfmt::skip]
impl Qwen4B2RollbackPlan {
    /// Create a B=2 speculative session state machine (`max_seq > 0`).
    pub fn new(max_seq: u32, mtp_enabled: bool, ple_layer_ran: bool) -> Result<Self, String> {
        if max_seq == 0 { return Err("max_seq must be positive".into()); }
        let telemetry = Qwen4MtpTelemetry { mtp_enabled, ple_layer_ran, ..Default::default() };
        Ok(Self { max_seq, cur_pos: 0, saved_pos: 0, telemetry })
    }
    #[doc = "Maximum sequence length."] #[must_use] pub const fn max_seq(&self) -> u32 { self.max_seq }
    #[doc = "Current KV/GDN cursor position."] #[must_use] pub const fn cur_pos(&self) -> u32 { self.cur_pos }
    #[doc = "Saved pre-step cursor position."] #[must_use] pub const fn saved_pos(&self) -> u32 { self.saved_pos }
    #[doc = "Live MTP and PLE telemetry."] #[must_use] pub const fn telemetry(&self) -> Qwen4MtpTelemetry { self.telemetry }
    /// Snapshot `cur_pos` before running a B=2 speculative step (`cur_pos + 2 <= max_seq`).
    pub fn begin_speculative_step(&mut self) -> Result<u32, String> {
        let end = self.cur_pos.checked_add(2).ok_or_else(|| "cursor position overflow".to_string())?;
        if end > self.max_seq { return Err("sequence capacity exceeded for B=2 step".into()); }
        self.saved_pos = self.cur_pos;
        Ok(self.cur_pos)
    }
    /// Verify `(draft_tok, tok0, tok1)`, update cursor/telemetry atomically, and report whether GDN rollback is needed.
    pub fn commit_or_rollback(&mut self, draft_tok: u32, tok0: u32, tok1: u32, vocab_size: u32) -> Result<(Qwen4MtpVerifyOutcome, bool), String> {
        let mut tel = self.telemetry;
        let outcome = verify_mtp_b2_step(draft_tok, tok0, tok1, vocab_size, self.cur_pos, &mut tel)?;
        let (next_pos, rollback) = match outcome {
            Qwen4MtpVerifyOutcome::AcceptedBoth { next_pos, .. } => (next_pos, false),
            Qwen4MtpVerifyOutcome::RejectedDraft { next_pos, .. } => (next_pos, true),
        };
        if next_pos > self.max_seq { return Err("sequence capacity exceeded for B=2 step".into()); }
        self.cur_pos = next_pos;
        self.telemetry = tel;
        Ok((outcome, rollback))
    }
    /// Reset cursor and saved position to 0 without clearing cumulative telemetry.
    pub fn reset_cursor(&mut self) { self.cur_pos = 0; self.saved_pos = 0; }
}
/// Validate hybrid layer partition (`num_layers > 0` and `gdn_layers + qsa_layers == num_layers`).
#[rustfmt::skip]
pub fn check_b2_session_layers(num_layers: usize, gdn_layers: usize, qsa_layers: usize) -> Result<(), String> {
    if num_layers == 0 || gdn_layers.checked_add(qsa_layers) != Some(num_layers) { return Err("invalid hybrid layer partition".into()); }
    Ok(())
}
#[cfg(test)]
#[path = "qwen4_b2_session_plan_tests.rs"]
mod tests;
