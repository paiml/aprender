//! Q4-VERB-05 (#8079): Pure-CPU prefill (`pp`) vs decode (`tg`) split metrics for `apr bench`.
use serde::Serialize;
/// Split prefill (`pp`) vs decode (`tg`) throughput receipt for `apr bench`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[rustfmt::skip]
pub(crate) struct Qwen4BenchMetrics {
    pub prefill_tokens: usize, pub prefill_ms: f64, pub prefill_tok_s: f64,
    pub decode_tokens: usize, pub decode_ms: f64, pub decode_tok_s: f64,
}
/// Greedy argmax matching `qwen4_cpu_runner::generate_greedy` (strict `>`, first max wins, NaN ignored).
#[rustfmt::skip]
pub(crate) fn greedy_argmax(logits: &[f32]) -> u32 {
    let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() { if v > best_v { best_v = v; best_i = i; } }
    best_i as u32
}
/// Time prefill (`prompt_tokens` + first greedy token) and autoregressive decode (`N-1` forwards)
/// separately, invoking `on_token(tok, is_final)` immediately as each token is produced (real streaming; FUJ-04).
#[rustfmt::skip]
/// Time prefill and autoregressive decode while invoking `on_token(token_id, is_final)` as each token arrives, stopping on any token in `stop_tokens`.
#[rustfmt::skip]
pub(crate) fn run_timed_phases_streaming_stops<F, C, P, E>(
    prompt_tokens: &[u32], budget: usize, stop_tokens: &[u32], mut forward_token: F, mut on_token: C, mut pick: P,
) -> Result<(Vec<u32>, Qwen4BenchMetrics), E>
where F: FnMut(u32) -> Result<Vec<f32>, E>, C: FnMut(u32, bool), P: FnMut(&[f32]) -> u32 {
    let (t_prefill, mut last_logits) = (std::time::Instant::now(), Vec::new());
    for &tok in prompt_tokens { last_logits = forward_token(tok)?; }
    let mut generated = Vec::with_capacity(budget);
    let mut next = if budget > 0 { let t = pick(&last_logits); if stop_tokens.contains(&t) { None } else { generated.push(t); on_token(t, generated.len() == budget); Some(t) } } else { None };
    let (prefill_ms, t_decode, mut decode_forwards) = (t_prefill.elapsed().as_secs_f64() * 1000.0, std::time::Instant::now(), 0usize);
    if let Some(mut cur) = next.take() {
        while generated.len() < budget { cur = pick(&forward_token(cur)?); decode_forwards += 1; if stop_tokens.contains(&cur) { break; } generated.push(cur); on_token(cur, generated.len() == budget); }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let metrics = Qwen4BenchMetrics::from_phases(prompt_tokens.len(), prefill_ms, decode_forwards, decode_ms)
        .unwrap_or(Qwen4BenchMetrics { prefill_tokens: prompt_tokens.len(), prefill_ms, prefill_tok_s: 0.0, decode_tokens: decode_forwards, decode_ms, decode_tok_s: 0.0 });
    Ok((generated, metrics))
}
#[rustfmt::skip]
pub(crate) fn run_timed_phases_streaming<F, C, E>(
    prompt_tokens: &[u32], budget: usize, eos: Option<u32>, forward_token: F, on_token: C,
) -> Result<(Vec<u32>, Qwen4BenchMetrics), E>
where F: FnMut(u32) -> Result<Vec<f32>, E>, C: FnMut(u32, bool) {
    let stop = eos.map(|e| [e]);
    run_timed_phases_streaming_stops(prompt_tokens, budget, stop.as_ref().map_or(&[][..], |s| s.as_slice()), forward_token, on_token, greedy_argmax)
}
/// Time prefill (`prompt_tokens` + first greedy token) and autoregressive decode (`N-1` forwards) separately.
#[rustfmt::skip]
pub(crate) fn run_timed_phases<F, E>(
    prompt_tokens: &[u32], budget: usize, eos: Option<u32>, forward_token: F,
) -> Result<(Vec<u32>, Qwen4BenchMetrics), E>
where F: FnMut(u32) -> Result<Vec<f32>, E> {
    run_timed_phases_streaming(prompt_tokens, budget, eos, forward_token, |_, _| {})
}
#[rustfmt::skip]
fn rate_tok_s(tokens: usize, ms: f64) -> f64 { if tokens == 0 || ms <= 0.0 { 0.0 } else { (tokens as f64) / (ms / 1000.0) } }
#[rustfmt::skip]
impl Qwen4BenchMetrics {
    /// Construct validated split prefill/decode metrics from measured durations.
    pub(crate) fn from_phases(prefill_tokens: usize, prefill_ms: f64, decode_tokens: usize, decode_ms: f64) -> Result<Self, &'static str> {
        if !prefill_ms.is_finite() || prefill_ms < 0.0 { return Err("prefill_ms must be finite and >= 0"); }
        if !decode_ms.is_finite() || decode_ms < 0.0 { return Err("decode_ms must be finite and >= 0"); }
        Ok(Self { prefill_tokens, prefill_ms, prefill_tok_s: rate_tok_s(prefill_tokens, prefill_ms), decode_tokens, decode_ms, decode_tok_s: rate_tok_s(decode_tokens, decode_ms) })
    }
    /// Pool prefill and decode totals across benchmark iterations.
    pub(crate) fn aggregate(samples: &[Self]) -> Result<Self, &'static str> {
        if samples.is_empty() { return Err("cannot aggregate zero benchmark samples"); }
        let (mut p_tok, mut p_ms, mut d_tok, mut d_ms) = (0usize, 0.0f64, 0usize, 0.0f64);
        for s in samples {
            if !s.prefill_ms.is_finite() || s.prefill_ms < 0.0 { return Err("sample prefill_ms must be finite and >= 0"); }
            if !s.decode_ms.is_finite() || s.decode_ms < 0.0 { return Err("sample decode_ms must be finite and >= 0"); }
            p_tok = p_tok.saturating_add(s.prefill_tokens); p_ms += s.prefill_ms;
            d_tok = d_tok.saturating_add(s.decode_tokens); d_ms += s.decode_ms;
        }
        Self::from_phases(p_tok, p_ms, d_tok, d_ms)
    }
    /// Pool split samples and derive first-token time from iteration 0's `prefill_ms`.
    #[rustfmt::skip]
    pub(crate) fn pool_splits(samples: &[Self]) -> Result<(std::time::Duration, Option<Self>), &'static str> {
        if samples.is_empty() { return Ok((std::time::Duration::ZERO, None)); }
        Ok((std::time::Duration::from_secs_f64(samples[0].prefill_ms / 1000.0), Some(Self::aggregate(samples)?)))
    }
    /// Summarize a timed generation into `(generated, text, prompt_tokens, total_ms)`.
    #[rustfmt::skip]
    pub(crate) fn summarize_generation(generated: Vec<u32>, text: String, m: Self) -> (Vec<u32>, String, usize, f64) {
        (generated, text, m.prefill_tokens, m.prefill_ms + m.decode_ms)
    }
    /// Insert split prefill/decode keys into an `apr bench --json` object.
    pub(crate) fn insert_into_json(&self, obj: &mut serde_json::Map<String, serde_json::Value>) {
        for (k, v) in [
            ("prefill_tokens", serde_json::Value::from(self.prefill_tokens)), ("prefill_ms", serde_json::Value::from(self.prefill_ms)), ("prefill_tok_s", serde_json::Value::from(self.prefill_tok_s)),
            ("decode_tokens", serde_json::Value::from(self.decode_tokens)), ("decode_ms", serde_json::Value::from(self.decode_ms)), ("decode_tok_s", serde_json::Value::from(self.decode_tok_s)),
        ] { obj.insert(k.to_string(), v); }
    }
    /// Insert FUJ-04 `pp_tok_s`, `tg_tok_s`, `prefill_ms`, `decode_ms`, and optional `mtp_accept_rate` into `--json`.
    pub(crate) fn insert_run_telemetry_json(&self, mtp_accept_rate: Option<f64>, obj: &mut serde_json::Map<String, serde_json::Value>) {
        self.insert_into_json(obj);
        obj.insert("pp_tok_s".to_string(), serde_json::Value::from(self.prefill_tok_s));
        obj.insert("tg_tok_s".to_string(), serde_json::Value::from(self.decode_tok_s));
        if let Some(rate) = mtp_accept_rate {
            obj.insert("mtp_accept_rate".to_string(), serde_json::Value::from(rate));
        }
    }
    /// Format a 1-line stderr timing summary with split `pp`/`tg` rates and optional MTP acceptance (FUJ-04b).
    #[must_use]
    pub(crate) fn format_stderr_timing_banner(&self, mtp_accept_rate: Option<f64>) -> String {
        match mtp_accept_rate {
            Some(rate) => format!(
                "[apr] pp={:.2} tok/s ({} tok, {:.2} ms) tg={:.2} tok/s ({} tok, {:.2} ms) mtp_accept_rate={:.4}",
                self.prefill_tok_s, self.prefill_tokens, self.prefill_ms, self.decode_tok_s, self.decode_tokens, self.decode_ms, rate
            ),
            None => format!(
                "[apr] pp={:.2} tok/s ({} tok, {:.2} ms) tg={:.2} tok/s ({} tok, {:.2} ms)",
                self.prefill_tok_s, self.prefill_tokens, self.prefill_ms, self.decode_tok_s, self.decode_tokens, self.decode_ms
            ),
        }
    }
}
/// Extract the newly-completed UTF-8 suffix from cumulative `decoded`, withholding trailing `U+FFFD`
/// caused by multibyte UTF-8 split across BPE tokens until subsequent tokens complete it (FUJ-04).
#[rustfmt::skip]
pub(crate) fn utf8_stream_delta<'a>(decoded: &'a str, emitted_bytes: &mut usize, flush: bool) -> &'a str {
    let clean = if flush { decoded } else { decoded.trim_end_matches('\u{FFFD}') };
    if clean.len() > *emitted_bytes && clean.is_char_boundary(*emitted_bytes) {
        let delta = &clean[*emitted_bytes..]; *emitted_bytes = clean.len(); delta
    } else { "" }
}
#[rustfmt::skip]
thread_local! {
    static LAST_QWEN4_METRICS: std::cell::Cell<Option<Qwen4BenchMetrics>> = const { std::cell::Cell::new(None) };
    static QWEN4_STREAMED_LIVE: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
#[rustfmt::skip]
pub(crate) fn set_last_qwen4_metrics(m: Option<Qwen4BenchMetrics>) { LAST_QWEN4_METRICS.with(|c| c.set(m)); }
#[must_use] #[rustfmt::skip]
pub(crate) fn take_last_qwen4_metrics() -> Option<Qwen4BenchMetrics> { LAST_QWEN4_METRICS.with(|c| c.replace(None)) }
#[rustfmt::skip]
pub(crate) fn set_qwen4_streamed_live(v: bool) { QWEN4_STREAMED_LIVE.with(|c| c.set(v)); }
#[must_use] #[rustfmt::skip]
pub(crate) fn take_qwen4_streamed_live() -> bool { QWEN4_STREAMED_LIVE.with(|c| c.replace(false)) }
#[cfg(test)]
#[path = "qwen4_bench_metrics_tests.rs"]
mod tests;
