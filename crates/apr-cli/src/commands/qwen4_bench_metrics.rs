//! Q4-VERB-05 (#8079): Pure-CPU prefill (`pp`) vs decode (`tg`) split metrics
//! and JSON telemetry for `apr bench` on `qwen4exp`.
use serde::Serialize;

/// Split prefill (`pp`) vs decode (`tg`) throughput receipt for `apr bench`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct Qwen4BenchMetrics {
    pub prefill_tokens: usize,
    pub prefill_ms: f64,
    pub prefill_tok_s: f64,
    pub decode_tokens: usize,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
}

/// Greedy argmax matching `qwen4_cpu_runner::generate_greedy` (strict `>`, first max wins, NaN ignored).
pub(crate) fn greedy_argmax(logits: &[f32]) -> u32 {
    let (mut best_i, mut best_v) = (0usize, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    best_i as u32
}

/// Time prefill (`prompt_tokens` + first greedy token) and autoregressive decode (`N-1` forwards) separately.
#[rustfmt::skip]
#[cfg_attr(not(feature = "inference"), allow(dead_code))]
pub(crate) fn run_timed_phases<F, E>(
    prompt_tokens: &[u32], budget: usize, eos: Option<u32>, mut forward_token: F,
) -> Result<(Vec<u32>, Qwen4BenchMetrics), E>
where
    F: FnMut(u32) -> Result<Vec<f32>, E>,
{
    let t_prefill = std::time::Instant::now();
    let mut last_logits = Vec::new();
    for &tok in prompt_tokens { last_logits = forward_token(tok)?; }
    let mut generated = Vec::with_capacity(budget);
    let mut next = if budget > 0 { let t = greedy_argmax(&last_logits); generated.push(t); Some(t) } else { None };
    let prefill_ms = t_prefill.elapsed().as_secs_f64() * 1000.0;
    let t_decode = std::time::Instant::now();
    if let Some(mut cur) = next.take() {
        while generated.len() < budget && eos != Some(cur) {
            cur = greedy_argmax(&forward_token(cur)?);
            generated.push(cur);
        }
    }
    let decode_ms = t_decode.elapsed().as_secs_f64() * 1000.0;
    let decode_forwards = generated.len().saturating_sub(1);
    let metrics = Qwen4BenchMetrics::from_phases(prompt_tokens.len(), prefill_ms, decode_forwards, decode_ms)
        .unwrap_or(Qwen4BenchMetrics { prefill_tokens: prompt_tokens.len(), prefill_ms, prefill_tok_s: 0.0, decode_tokens: decode_forwards, decode_ms, decode_tok_s: 0.0 });
    Ok((generated, metrics))
}

fn rate_tok_s(tokens: usize, ms: f64) -> f64 {
    if tokens == 0 || ms <= 0.0 {
        0.0
    } else {
        (tokens as f64) / (ms / 1000.0)
    }
}

#[rustfmt::skip]
impl Qwen4BenchMetrics {
    /// Construct validated split prefill/decode metrics from measured durations.
    pub(crate) fn from_phases(
        prefill_tokens: usize, prefill_ms: f64, decode_tokens: usize, decode_ms: f64,
    ) -> Result<Self, &'static str> {
        if !prefill_ms.is_finite() || prefill_ms < 0.0 { return Err("prefill_ms must be finite and >= 0"); }
        if !decode_ms.is_finite() || decode_ms < 0.0 { return Err("decode_ms must be finite and >= 0"); }
        Ok(Self {
            prefill_tokens, prefill_ms, prefill_tok_s: rate_tok_s(prefill_tokens, prefill_ms),
            decode_tokens, decode_ms, decode_tok_s: rate_tok_s(decode_tokens, decode_ms),
        })
    }

    /// Pool prefill and decode totals across benchmark iterations.
    pub(crate) fn aggregate(samples: &[Self]) -> Result<Self, &'static str> {
        if samples.is_empty() { return Err("cannot aggregate zero benchmark samples"); }
        let (mut p_tok, mut p_ms, mut d_tok, mut d_ms) = (0usize, 0.0f64, 0usize, 0.0f64);
        for s in samples {
            if !s.prefill_ms.is_finite() || s.prefill_ms < 0.0 { return Err("sample prefill_ms must be finite and >= 0"); }
            if !s.decode_ms.is_finite() || s.decode_ms < 0.0 { return Err("sample decode_ms must be finite and >= 0"); }
            p_tok = p_tok.saturating_add(s.prefill_tokens);
            p_ms += s.prefill_ms;
            d_tok = d_tok.saturating_add(s.decode_tokens);
            d_ms += s.decode_ms;
        }
        Self::from_phases(p_tok, p_ms, d_tok, d_ms)
    }

    /// Insert split prefill/decode keys into an `apr bench --json` object.
    #[allow(clippy::disallowed_methods)]
    pub(crate) fn insert_into_json(&self, obj: &mut serde_json::Map<String, serde_json::Value>) {
        obj.insert("prefill_tokens".to_string(), serde_json::json!(self.prefill_tokens));
        obj.insert("prefill_ms".to_string(), serde_json::json!(self.prefill_ms));
        obj.insert("prefill_tok_s".to_string(), serde_json::json!(self.prefill_tok_s));
        obj.insert("decode_tokens".to_string(), serde_json::json!(self.decode_tokens));
        obj.insert("decode_ms".to_string(), serde_json::json!(self.decode_ms));
        obj.insert("decode_tok_s".to_string(), serde_json::json!(self.decode_tok_s));
    }
}

#[cfg(test)]
#[path = "qwen4_bench_metrics_tests.rs"]
mod tests;
