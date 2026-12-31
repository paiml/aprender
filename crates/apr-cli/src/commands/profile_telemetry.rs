//! Fail-closed `apr profile` telemetry schema (`contracts/apr-profile-telemetry-v1.yaml`).
use super::profile::RealProfileResults;
use crate::error::CliError;
use serde::{Deserialize, Serialize};

/// Wall-time reconciliation tolerance (`1%` per `APT-001`).
pub(crate) const WALL_RECONCILE_TOL: f64 = 0.01;

fn is_gpu_backend(name: &str) -> bool {
    let l = name.trim().to_ascii_lowercase();
    ["cuda", "wgpu", "metal", "rocm", "gpu"].iter().any(|p| {
        l.strip_prefix(p)
            .is_some_and(|r| r.is_empty() || !r.as_bytes()[0].is_ascii_alphanumeric())
    })
}

pub(crate) const fn compiled_features() -> &'static str {
    match (cfg!(feature = "inference"), cfg!(feature = "cuda")) {
        (true, true) => "inference,cuda",
        (true, false) => "inference",
        (false, true) => "cuda",
        (false, false) => "none",
    }
}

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
            load_ms: load_ms + 0.0,
            ttft_ms: ttft_ms + 0.0,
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
        mut rows: Vec<KernelRow>,
        unaccounted_ms: f64,
        mechanism: MechanismProof,
    ) -> Result<Self, String> {
        let phases = PhaseSplit::new(phases.load_ms, phases.ttft_ms, phases.steady_decode_ms)?;
        if !unaccounted_ms.is_finite() || unaccounted_ms < 0.0 {
            return Err(format!("invalid unaccounted_ms: {unaccounted_ms}"));
        }
        let unaccounted_ms = unaccounted_ms + 0.0;
        let mut sum_ms = 0.0;
        let mut cpu_fallback_tensors = Vec::new();
        for r in &mut rows {
            if !r.ms.is_finite() || r.ms < 0.0 {
                return Err(format!("invalid kernel ms on {}: {}", r.name, r.ms));
            }
            r.ms += 0.0;
            sum_ms += r.ms;
            if let KernelBackend::CpuFallback { tensor, quant } = &r.backend {
                cpu_fallback_tensors.push(format!("{tensor}({quant})"));
            }
        }
        let drift = ((sum_ms + unaccounted_ms) - phases.steady_decode_ms).abs();
        let limit = WALL_RECONCILE_TOL * phases.steady_decode_ms;
        if !(drift <= limit) {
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
        if !total_inference_us.is_finite() || total_inference_us <= 0.0 {
            return Err(format!("invalid total_inference_us: {total_inference_us}"));
        }
        let steady_ms = total_inference_us / 1000.0;
        let phases = PhaseSplit::new(0.0, 0.0, steady_ms)?;
        let is_gpu = is_gpu_backend(backend_name);
        let mut rows = Vec::with_capacity(hotspots.len());
        for &(name, calls, time_us) in hotspots {
            if !time_us.is_finite() || time_us < 0.0 {
                return Err(format!("invalid hotspot time_us on {name}: {time_us}"));
            }
            let lc = name.to_ascii_lowercase();
            let backend = if is_gpu && !lc.contains("cpu") && !lc.contains("fallback") {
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
            rows.push(KernelRow {
                name: name.into(),
                calls,
                ms: (time_us / 1000.0) + 0.0,
                backend,
            });
        }
        let sum_ms: f64 = rows.iter().map(|r| r.ms).sum();
        let unaccounted_ms = (steady_ms - sum_ms).max(0.0) + 0.0;
        let mechanism = MechanismProof {
            device: backend_name.into(),
            sm: "unknown".into(),
            features: compiled_features().into(),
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
