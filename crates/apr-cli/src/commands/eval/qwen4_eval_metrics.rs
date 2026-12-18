//! Q4-VERB-06 (#8079): Pure-CPU structured perplexity + throughput telemetry
//! for `apr eval --json` (1:1 comparable with `llama-perplexity` on `gx10`).
use serde::Serialize;

/// Validated perplexity and throughput receipt for `apr eval --json`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
pub(crate) struct Qwen4EvalMetrics {
    pub tokens_evaluated: usize,
    pub tokens_scored: usize,
    pub cross_entropy: f64,
    pub perplexity: f64,
    pub elapsed_ms: f64,
    pub tok_s: f64,
}

fn eval_rate_tok_s(tokens_scored: usize, elapsed_ms: f64) -> f64 {
    if tokens_scored == 0 || elapsed_ms <= 0.0 {
        0.0
    } else {
        (tokens_scored as f64) / (elapsed_ms / 1000.0)
    }
}

impl Qwen4EvalMetrics {
    /// Construct validated perplexity + throughput telemetry from measured values.
    ///
    /// Perplexity scoring evaluates `tokens_evaluated.saturating_sub(1)` next-token
    /// positions (`tokens.windows(2)`), so `tok_s` credits `tokens_scored = N - 1`.
    ///
    /// # Errors
    /// Returns `Err` if `cross_entropy` is non-finite, `perplexity` is non-finite or `<= 0.0`,
    /// or `elapsed_ms` is non-finite or `< 0.0`.
    pub(crate) fn from_eval(
        tokens_evaluated: usize,
        cross_entropy: f64,
        perplexity: f64,
        elapsed_ms: f64,
    ) -> Result<Self, &'static str> {
        if !cross_entropy.is_finite() {
            return Err("cross_entropy must be finite");
        }
        if !perplexity.is_finite() || perplexity <= 0.0 {
            return Err("perplexity must be finite and > 0");
        }
        if !elapsed_ms.is_finite() || elapsed_ms < 0.0 {
            return Err("elapsed_ms must be finite and >= 0");
        }
        let tokens_scored = tokens_evaluated.saturating_sub(1);
        Ok(Self {
            tokens_evaluated,
            tokens_scored,
            cross_entropy,
            perplexity,
            elapsed_ms,
            tok_s: eval_rate_tok_s(tokens_scored, elapsed_ms),
        })
    }

    /// Insert `llama-perplexity`-comparable timing & throughput keys into an `apr eval --json` object.
    pub(crate) fn insert_into_json(&self, obj: &mut serde_json::Map<String, serde_json::Value>) {
        obj.insert(
            "tokens_scored".to_string(),
            serde_json::Value::from(self.tokens_scored),
        );
        obj.insert(
            "elapsed_ms".to_string(),
            serde_json::Value::from(self.elapsed_ms),
        );
        obj.insert("tok_s".to_string(), serde_json::Value::from(self.tok_s));
    }
}

#[cfg(test)]
#[path = "qwen4_eval_metrics_tests.rs"]
mod tests;
