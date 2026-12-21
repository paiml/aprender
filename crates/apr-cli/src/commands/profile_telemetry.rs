//! Fail-closed `apr profile` telemetry schema (`contracts/apr-profile-telemetry-v1.yaml`).
use super::profile::RealProfileResults;
use crate::error::CliError;
use serde::{Deserialize, Serialize};

/// Wall-time reconciliation tolerance (`1%` per `APT-001`).
pub(crate) const WALL_RECONCILE_TOL: f64 = 0.01;

/// Tier-1 exhaustive kernel execution backend (no stringly-typed fallback flags).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum KernelBackend {
    Gpu { device: String, sm: String },
    CpuFallback { tensor: String, quant: String },
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct KernelRow {
    pub(crate) name: String,
    pub(crate) calls: u64,
    pub(crate) ms: f64,
    pub(crate) backend: KernelBackend,
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub(crate) struct PhaseSplit {
    pub(crate) load_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) steady_decode_ms: f64,
}
impl PhaseSplit {
    pub(crate) fn new(load_ms: f64, ttft_ms: f64, steady_decode_ms: f64) -> Result<Self, String> {
        let ok = load_ms.is_finite()
            && load_ms >= 0.0
            && ttft_ms.is_finite()
            && ttft_ms >= 0.0
            && steady_decode_ms.is_finite()
            && steady_decode_ms > 0.0;
        if !ok {
            return Err(format!(
                "invalid phase split: load={load_ms} ttft={ttft_ms} steady={steady_decode_ms}"
            ));
        }
        Ok(Self {
            load_ms,
            ttft_ms,
            steady_decode_ms,
        })
    }
}
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct MechanismProof {
    pub(crate) device: String,
    pub(crate) sm: String,
    pub(crate) features: String,
    pub(crate) git_sha: String,
}
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub(crate) struct ProfileTelemetryReport {
    pub(crate) phases: PhaseSplit,
    pub(crate) rows: Vec<KernelRow>,
    pub(crate) unaccounted_ms: f64,
    pub(crate) cpu_fallback_tensors: Vec<String>,
    pub(crate) mechanism: MechanismProof,
}
impl ProfileTelemetryReport {
    pub(crate) fn new(
        phases: PhaseSplit,
        rows: Vec<KernelRow>,
        unaccounted_ms: f64,
        mechanism: MechanismProof,
    ) -> Result<Self, String> {
        if !unaccounted_ms.is_finite() {
            return Err("unaccounted_ms must be finite".into());
        }
        let mut sum_ms = 0.0;
        let mut cpu_fallback_tensors = Vec::new();
        for r in &rows {
            if !r.ms.is_finite() || r.ms < 0.0 {
                return Err(format!("invalid kernel ms on {}: {}", r.name, r.ms));
            }
            sum_ms += r.ms;
            if let KernelBackend::CpuFallback { tensor, quant } = &r.backend {
                cpu_fallback_tensors.push(format!("{tensor}({quant})"));
            }
        }
        let drift = ((sum_ms + unaccounted_ms) - phases.steady_decode_ms).abs();
        let limit = WALL_RECONCILE_TOL * phases.steady_decode_ms;
        if drift > limit {
            return Err(format!(
                "wall-time reconciliation drift {drift:.4}ms exceeds 1% ({limit:.4}ms)"
            ));
        }
        Ok(Self {
            phases,
            rows,
            unaccounted_ms,
            cpu_fallback_tensors,
            mechanism,
        })
    }
    pub(crate) fn from_inputs(
        total_inference_us: f64,
        backend_name: &str,
        hotspots: &[(&str, u64, f64)],
    ) -> Result<Self, String> {
        let steady_ms = (total_inference_us / 1000.0).max(1e-6);
        let phases = PhaseSplit::new(0.0, 0.0, steady_ms)?;
        let is_gpu =
            backend_name.eq_ignore_ascii_case("cuda") || backend_name.eq_ignore_ascii_case("wgpu");
        let rows: Vec<KernelRow> = hotspots
            .iter()
            .map(|&(name, calls, time_us)| {
                let backend = if is_gpu {
                    KernelBackend::Gpu {
                        device: backend_name.into(),
                        sm: "unknown".into(),
                    }
                } else {
                    KernelBackend::CpuFallback {
                        tensor: name.into(),
                        quant: "cpu".into(),
                    }
                };
                KernelRow {
                    name: name.into(),
                    calls,
                    ms: (time_us / 1000.0).max(0.0),
                    backend,
                }
            })
            .collect();
        let unaccounted_ms = steady_ms - rows.iter().map(|r| r.ms).sum::<f64>();
        let mechanism = MechanismProof {
            device: backend_name.into(),
            sm: "unknown".into(),
            features: env!("CARGO_PKG_VERSION").into(),
            git_sha: option_env!("APR_GIT_SHA").unwrap_or("unknown").into(),
        };
        Self::new(phases, rows, unaccounted_ms, mechanism)
    }
    pub(crate) fn from_real_profile(results: &RealProfileResults) -> Result<Self, String> {
        let (total_us, backend, hs) = results.telemetry_inputs();
        Self::from_inputs(total_us, backend, &hs)
    }
}
pub(crate) fn format_telemetry_v1_json(results: &RealProfileResults) -> Result<String, CliError> {
    let rep =
        ProfileTelemetryReport::from_real_profile(results).map_err(CliError::ValidationFailed)?;
    serde_json::to_string(&rep).map_err(|e| CliError::ValidationFailed(e.to_string()))
}
#[cfg(test)]
#[path = "profile_telemetry_tests.rs"]
mod tests;
