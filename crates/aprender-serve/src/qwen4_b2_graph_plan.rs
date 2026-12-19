//! Pure-CPU (always compiled, no CUDA feature required) planner & report builder for Q4-CUDA-08j (#8079).
use crate::qwen4_b2_plan::Qwen4B2Config;
use crate::qwen4_b2_step_plan::Qwen4MtpTelemetry;
/// Honest JSON-ready benchmark & telemetry report for `Qwen4B2GraphDriver` (`apr bench` / `apr run --gpu`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[rustfmt::skip]
pub struct Qwen4B2GraphBenchReport {
    #[doc = "Execution backend tag (`cuda_graph`)."] pub backend: &'static str,
    #[doc = "Whether the 8-node B=2 CUDA Graph is captured."] pub graph_captured: bool,
    #[doc = "Total `cudaGraphExec_t` replays executed."] pub replay_count: u64,
    #[doc = "MTP and PLE telemetry counters."] pub mtp: Qwen4MtpTelemetry,
    #[doc = "Total authoritative tokens emitted (`steps + accepted`)."] pub tokens_emitted: u64,
    #[doc = "Measured wall-clock elapsed milliseconds."] pub elapsed_ms: f64,
}
#[rustfmt::skip]
impl Qwen4B2GraphBenchReport {
    /// Effective accepted tokens/sec (`0.0` when `elapsed_ms` is non-finite or `<= 0.0`).
    #[must_use] pub fn effective_tok_s(&self) -> f64 {
        if !self.elapsed_ms.is_finite() || self.elapsed_ms <= 0.0 { 0.0 } else { (self.tokens_emitted as f64) * 1000.0 / self.elapsed_ms }
    }
}
/// Build an honest `Qwen4B2GraphBenchReport` from measured graph & MTP counters.
#[must_use]
#[rustfmt::skip]
pub fn build_b2_graph_report(graph_captured: bool, replay_count: u64, mtp: Qwen4MtpTelemetry, elapsed_ms: f64) -> Qwen4B2GraphBenchReport {
    let tokens_emitted = mtp.steps.saturating_add(mtp.accepted);
    Qwen4B2GraphBenchReport { backend: "cuda_graph", graph_captured, replay_count, mtp, tokens_emitted, elapsed_ms }
}
/// Validate BF16 LM-head weight and B=2 logits/argmax output buffer lengths before graph capture.
#[rustfmt::skip]
pub fn check_b2_graph_lm_lens(w_lm_len: usize, logits_lens: [usize; 2], id_lens: [usize; 2], cfg: &Qwen4B2Config) -> Result<(), String> {
    let (h, v) = (cfg.n_embd() as usize, cfg.vocab_size() as usize);
    let need_w = v.saturating_mul(h);
    if w_lm_len < need_w || logits_lens[0] < v || logits_lens[1] < v || id_lens[0] == 0 || id_lens[1] == 0 {
        return Err("b2_graph lm_head/argmax buffer too short".into());
    }
    Ok(())
}
#[cfg(test)]
#[path = "qwen4_b2_graph_plan_tests.rs"]
mod tests;
