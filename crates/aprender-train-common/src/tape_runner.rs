//! Deterministic headless tape runner for `TVU-04` cross-surface testing (`#8662`).

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// One deterministic user/automation action in a headless UI tape.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum TapeAction {
    /// Sets a named parameter to a JSON value.
    SetParam {
        /// Parameter key.
        key: String,
        /// Parameter value.
        value: serde_json::Value,
    },
    /// Advances the controller by `steps` ticks (must be >= 1).
    Step {
        /// Number of ticks to advance.
        steps: u32,
    },
    /// Asserts that the current metric `key` lies within `[min, max]`.
    AssertMetricRange {
        /// Metric name.
        key: String,
        /// Inclusive lower bound.
        min: f64,
        /// Inclusive upper bound.
        max: f64,
    },
}

/// One recorded step in a deterministic tape execution transcript.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapeStepRecord {
    /// 0-based action index in the tape.
    pub action_index: usize,
    /// Tick counter after executing the action.
    pub tick: u64,
    /// Resulting state digest emitted by the target surface.
    pub state_hash: String,
}

/// Complete deterministic execution transcript of a headless tape run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TapeTranscript {
    /// Surface identifier (e.g. `cli`, `tui`, `wasm`, `mcp`).
    pub surface: String,
    /// Ordered step records.
    pub records: Vec<TapeStepRecord>,
    /// Final state hash after the last action (or initial hash if tape empty).
    pub final_state_hash: String,
}

/// Minimal surface adapter executed by [`run_tape`].
pub trait TapeTarget {
    /// Applies a parameter update.
    fn apply_param(&mut self, key: &str, value: &serde_json::Value) -> Result<(), String>;
    /// Advances by one tick and returns `(tick, metrics, state_hash)`.
    fn step_once(&mut self) -> Result<(u64, BTreeMap<String, f64>, String), String>;
    /// Returns the current `(tick, metrics, state_hash)` without stepping.
    fn snapshot(&self) -> (u64, BTreeMap<String, f64>, String);
}

fn exec_action<T: TapeTarget>(
    idx: usize,
    action: &TapeAction,
    target: &mut T,
) -> Result<TapeStepRecord, String> {
    match action {
        TapeAction::SetParam { key, value } => exec_set_param(idx, key, value, target),
        TapeAction::Step { steps } => exec_step(idx, *steps, target),
        TapeAction::AssertMetricRange { key, min, max } => {
            exec_assert_metric(idx, key, *min, *max, target)
        }
    }
}

fn exec_set_param<T: TapeTarget>(
    idx: usize,
    key: &str,
    value: &serde_json::Value,
    target: &mut T,
) -> Result<TapeStepRecord, String> {
    if key.trim().is_empty() {
        return Err(format!("action {idx}: empty param key"));
    }
    target.apply_param(key, value)?;
    let (tick, _, state_hash) = target.snapshot();
    Ok(TapeStepRecord {
        action_index: idx,
        tick,
        state_hash,
    })
}

fn exec_step<T: TapeTarget>(
    idx: usize,
    steps: u32,
    target: &mut T,
) -> Result<TapeStepRecord, String> {
    if steps == 0 {
        return Err(format!("action {idx}: step count must be >= 1"));
    }
    let mut last = (0u64, String::new());
    for _ in 0..steps {
        let (t, _, h) = target.step_once()?;
        last = (t, h);
    }
    Ok(TapeStepRecord {
        action_index: idx,
        tick: last.0,
        state_hash: last.1,
    })
}

fn exec_assert_metric<T: TapeTarget>(
    idx: usize,
    key: &str,
    min: f64,
    max: f64,
    target: &T,
) -> Result<TapeStepRecord, String> {
    if !min.is_finite() || !max.is_finite() || min > max {
        return Err(format!("action {idx}: invalid metric range [{min}, {max}]"));
    }
    let (tick, metrics, state_hash) = target.snapshot();
    let val = metrics
        .get(key)
        .copied()
        .ok_or_else(|| format!("action {idx}: missing metric '{key}'"))?;
    if !val.is_finite() || val < min || val > max {
        return Err(format!(
            "action {idx}: metric '{key}'={val} outside [{min}, {max}]"
        ));
    }
    Ok(TapeStepRecord {
        action_index: idx,
        tick,
        state_hash,
    })
}

/// Executes `actions` against `target` deterministically, failing closed on any invalid action or failed assertion.
pub fn run_tape<T: TapeTarget>(
    surface: &str,
    target: &mut T,
    actions: &[TapeAction],
) -> Result<TapeTranscript, String> {
    if surface.trim().is_empty() {
        return Err("tape surface name must not be empty".into());
    }
    let mut records = Vec::with_capacity(actions.len());
    for (idx, action) in actions.iter().enumerate() {
        records.push(exec_action(idx, action, target)?);
    }
    let (_, _, final_state_hash) = target.snapshot();
    Ok(TapeTranscript {
        surface: surface.to_string(),
        records,
        final_state_hash,
    })
}
