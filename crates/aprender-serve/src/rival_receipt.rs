//! CRUX Magnitude L-3 (#8150): rival cache-state and runner eligibility receipt.
//!
//! Records which runner a rival engine (e.g. Ollama / llama.cpp) started and
//! whether its prompt cache was empty/reloaded per request. A repeated prompt
//! without reload is marked `eligible = false` with an explicit reason.

use serde::{Deserialize, Serialize};

/// Structured receipt for one rival-engine benchmark observation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RivalRunReceipt {
    /// Rival engine identifier (e.g. `"ollama"`, `"llama.cpp"`).
    pub rival_engine: String,
    /// Concrete runner started by the rival (e.g. `"cuda-sm_89"`, `"metal"`, `"cpu-avx2"`).
    pub runner_name: String,
    /// Whether the rival's prompt/KV cache was empty before this prompt.
    pub prompt_cache_empty: bool,
    /// Whether the rival reloaded or cleared cache between repeated prompts.
    pub reloaded_before_prompt: bool,
    /// Measured time-to-first-token in milliseconds.
    pub ttft_ms: f64,
    /// Whether this observation is eligible for headline parity comparisons.
    pub eligible: bool,
    /// Human-readable reason when `eligible == false`.
    pub ineligibility_reason: Option<String>,
}

/// Construct and classify a [`RivalRunReceipt`].
#[must_use]
pub fn record_rival_run(
    rival_engine: impl Into<String>,
    runner_name: impl Into<String>,
    prompt_cache_empty: bool,
    reloaded_before_prompt: bool,
    ttft_ms: f64,
) -> RivalRunReceipt {
    let rival_engine = rival_engine.into();
    let runner_name = runner_name.into();
    let reason = if runner_name.trim().is_empty() {
        Some("rival runner name not recorded".to_string())
    } else if !ttft_ms.is_finite() || ttft_ms <= 0.0 {
        Some("non-finite or non-positive ttft_ms".to_string())
    } else if !prompt_cache_empty || !reloaded_before_prompt {
        Some(
            "warm prompt cache without reload: row ineligible for cold-TTFT comparison".to_string(),
        )
    } else {
        None
    };

    RivalRunReceipt {
        rival_engine,
        runner_name,
        prompt_cache_empty,
        reloaded_before_prompt,
        ttft_ms,
        eligible: reason.is_none(),
        ineligibility_reason: reason,
    }
}

#[cfg(test)]
#[path = "rival_receipt_tests.rs"]
mod tests;
