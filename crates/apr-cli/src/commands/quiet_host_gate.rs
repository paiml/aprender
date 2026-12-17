//! CRUX Magnitude M-2 (#8150): quiet-host gate in front of timed verbs.
//!
//! Refuses timed measurements when the host GPU or CPU is busy or thermally
//! elevated, returning a structured [`QuietHostTrace`] suitable for embedding
//! in bench/ab/qa receipts. Hosts without a temperature sensor are judged on
//! idleness alone and explicitly record `judged_on_idleness_alone = true`.

use serde::{Deserialize, Serialize};

/// Observed host telemetry snapshot for the quiet-host gate window.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HostSample {
    /// GPU utilization percentage (`0.0..=100.0`), or `None` on CPU-only hosts.
    pub gpu_util_pct: Option<f64>,
    /// GPU temperature in Celsius, or `None` when no temperature sensor is exposed.
    pub gpu_temp_c: Option<f64>,
    /// 1-minute CPU load average.
    pub cpu_load_1m: f64,
    /// Number of logical CPU cores (`>= 1`).
    pub cpu_cores: usize,
}

/// Threshold policy for admitting a timed run on a host.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct QuietHostPolicy {
    pub max_gpu_util_pct: f64,
    pub max_gpu_temp_c: f64,
    pub max_cpu_load_ratio: f64,
}

impl Default for QuietHostPolicy {
    fn default() -> Self {
        Self {
            max_gpu_util_pct: 5.0,
            max_gpu_temp_c: 65.0,
            max_cpu_load_ratio: 0.50,
        }
    }
}

/// Structured gate trace persisted in receipts for every timed verb.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuietHostTrace {
    pub admitted: bool,
    pub judged_on_idleness_alone: bool,
    pub reason: Option<String>,
    pub notes: Vec<String>,
    pub sample: HostSample,
}

fn check_gpu_util(gpu_util_pct: Option<f64>, limit: f64) -> Option<String> {
    let util = gpu_util_pct?;
    if !util.is_finite() || util < 0.0 {
        return Some("invalid GPU utilization".to_string());
    }
    if util > limit {
        return Some(format!(
            "GPU busy: utilization {util:.1}% exceeds limit {limit:.1}%"
        ));
    }
    None
}

fn check_gpu_temp(gpu_temp_c: Option<f64>, limit: f64) -> Option<String> {
    let temp = gpu_temp_c?;
    if !temp.is_finite() {
        return Some("invalid GPU temperature".to_string());
    }
    if temp > limit {
        return Some(format!(
            "GPU thermally elevated: {temp:.1}C exceeds limit {limit:.1}C"
        ));
    }
    None
}

fn check_cpu_load(cpu_load_1m: f64, cpu_cores: usize, limit: f64) -> Option<String> {
    if cpu_cores == 0 || !cpu_load_1m.is_finite() || cpu_load_1m < 0.0 {
        return Some("invalid CPU telemetry".to_string());
    }
    let ratio = cpu_load_1m / (cpu_cores as f64);
    if ratio > limit {
        return Some(format!(
            "CPU busy: load ratio {ratio:.2} exceeds limit {limit:.2}"
        ));
    }
    None
}

/// Evaluate whether the host is quiet enough for a timed benchmark run.
#[must_use]
pub fn evaluate_quiet_host(sample: &HostSample, policy: QuietHostPolicy) -> QuietHostTrace {
    let judged_on_idleness_alone = sample.gpu_temp_c.is_none();
    let mut notes = Vec::new();
    if judged_on_idleness_alone {
        notes.push("no temperature sensor: judged on idleness alone".to_string());
    }

    let reason = check_cpu_load(
        sample.cpu_load_1m,
        sample.cpu_cores,
        policy.max_cpu_load_ratio,
    )
    .or_else(|| check_gpu_util(sample.gpu_util_pct, policy.max_gpu_util_pct))
    .or_else(|| check_gpu_temp(sample.gpu_temp_c, policy.max_gpu_temp_c));

    QuietHostTrace {
        admitted: reason.is_none(),
        judged_on_idleness_alone,
        reason,
        notes,
        sample: sample.clone(),
    }
}

#[cfg(test)]
#[path = "quiet_host_gate_tests.rs"]
mod tests;
