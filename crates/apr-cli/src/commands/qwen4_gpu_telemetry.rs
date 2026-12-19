//! Q4-CUDA-08k (#8079): `apr bench` / `apr run --gpu` telemetry & `Qwen4B2GraphDriver` config bridge.
#[cfg(feature = "inference")]
use realizar::gguf::qwen4exp_load::Qwen4ExpGgufMeta;
#[cfg(feature = "inference")]
use realizar::qwen4_b2_graph_plan::Qwen4B2GraphBenchReport;
#[cfg(feature = "inference")]
use realizar::qwen4_b2_plan::Qwen4B2Config;
use serde::Serialize;

/// Honest GPU CUDA-Graph + MTP telemetry receipt emitted by `apr bench --json` / `apr run --gpu`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize)]
#[rustfmt::skip]
pub(crate) struct Qwen4GpuBenchTelemetry {
    pub backend: &'static str, pub graph_captured: bool, pub replay_count: u64,
    pub mtp_enabled: bool, pub ple_layer_ran: &'static str,
    pub mtp_steps: u64, pub mtp_drafted: u64, pub mtp_accepted: u64, pub mtp_rollbacks: u64,
    pub mtp_accept_rate: f64, pub elapsed_ms: f64, pub effective_tok_s: f64,
}

#[rustfmt::skip]
impl Qwen4GpuBenchTelemetry {
    /// Convert a measured `Qwen4B2GraphBenchReport` into JSON-ready CLI telemetry.
    /// PLE execution is reported as `"not_measured"` because `Qwen4B2GraphDriver` does not
    /// currently instrument per-layer PLE launches (`qwen4_b2_session.rs:38` is a static flag).
    #[cfg(feature = "inference")]
    #[must_use]
    pub(crate) fn from_graph_report(r: &Qwen4B2GraphBenchReport) -> Self {
        let rate = if r.mtp.drafted == 0 { 0.0 } else { (r.mtp.accepted as f64) / (r.mtp.drafted as f64) };
        let backend = if r.graph_captured { "cuda_graph" } else if r.replay_count > 0 { "cuda_eager" } else { "uninitialized" };
        Self {
            backend, graph_captured: r.graph_captured, replay_count: r.replay_count,
            mtp_enabled: r.mtp.mtp_enabled, ple_layer_ran: "not_measured",
            mtp_steps: r.mtp.steps, mtp_drafted: r.mtp.drafted, mtp_accepted: r.mtp.accepted,
            mtp_rollbacks: r.mtp.rollbacks, mtp_accept_rate: rate,
            elapsed_ms: r.elapsed_ms, effective_tok_s: r.effective_tok_s(),
        }
    }

    /// Insert honest GPU CUDA-Graph + MTP telemetry keys into an `apr bench --json` object.
    pub(crate) fn insert_into_json(&self, obj: &mut serde_json::Map<String, serde_json::Value>) {
        for (k, v) in [
            ("backend", serde_json::Value::from(self.backend)),
            ("graph_captured", serde_json::Value::from(self.graph_captured)),
            ("replay_count", serde_json::Value::from(self.replay_count)),
            ("mtp_enabled", serde_json::Value::from(self.mtp_enabled)),
            ("ple_layer_ran", serde_json::Value::from(self.ple_layer_ran)),
            ("mtp_steps", serde_json::Value::from(self.mtp_steps)),
            ("mtp_drafted", serde_json::Value::from(self.mtp_drafted)),
            ("mtp_accepted", serde_json::Value::from(self.mtp_accepted)),
            ("mtp_rollbacks", serde_json::Value::from(self.mtp_rollbacks)),
            ("mtp_accept_rate", serde_json::Value::from(self.mtp_accept_rate)),
            ("elapsed_ms", serde_json::Value::from(self.elapsed_ms)),
            ("effective_tok_s", serde_json::Value::from(self.effective_tok_s)),
        ] {
            obj.insert(k.to_string(), v);
        }
    }
}

#[cfg(feature = "inference")]
fn u64_to_u32(v: u64, name: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("qwen4 {name} overflows u32: {v}"))
}

/// Map a parsed `Qwen4ExpGgufMeta` header directly into a validated `Qwen4B2Config`.
#[cfg(feature = "inference")]
#[rustfmt::skip]
pub(crate) fn qwen4_b2_config_from_meta(meta: &Qwen4ExpGgufMeta, rms_eps: f32) -> Result<Qwen4B2Config, String> {
    let dk = u64_to_u32(meta.ssm_d_state, "ssm_d_state")?;
    Qwen4B2Config::new(
        u64_to_u32(meta.n_embd, "n_embd")?, u64_to_u32(meta.n_ff_exp, "n_ff_exp")?,
        u64_to_u32(meta.n_expert, "n_expert")?, u64_to_u32(meta.n_expert_used, "n_expert_used")?,
        u64_to_u32(meta.hc_count, "hc_count")?, u64_to_u32(meta.hc_low_rank, "hc_low_rank")?,
        u64_to_u32(meta.ssm_n_group, "ssm_n_group")?, dk,
        u64_to_u32(meta.ssm_dt_rank, "ssm_dt_rank")?, dk,
        u64_to_u32(meta.n_vocab, "n_vocab")?, rms_eps,
    )
}

/// Probe and construct a `Qwen4B2GraphDriver` for a `Qwen4ExpGgufMeta` model on CUDA device 0.
#[cfg(all(feature = "inference", feature = "cuda"))]
pub(crate) fn open_qwen4_cuda_graph_driver(
    meta: &Qwen4ExpGgufMeta,
    max_seq: u32,
    rms_eps: f32,
) -> Result<realizar::cuda::qwen4_b2_graph::Qwen4B2GraphDriver, String> {
    let cfg = qwen4_b2_config_from_meta(meta, rms_eps)?;
    let exec =
        realizar::cuda::CudaExecutor::new(0).map_err(|e| format!("CUDA init failed: {e}"))?;
    let mtp_enabled = meta.nextn_predict_layers > 0;
    realizar::cuda::qwen4_b2_graph::Qwen4B2GraphDriver::new(
        exec.context(),
        cfg,
        max_seq,
        mtp_enabled,
    )
    .map_err(|e| format!("Qwen4B2GraphDriver init failed: {e}"))
}

#[cfg(test)]
#[path = "qwen4_gpu_telemetry_tests.rs"]
mod tests;
