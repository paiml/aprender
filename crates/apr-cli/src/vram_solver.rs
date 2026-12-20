//! FUJ-02 (#8079): MoE-aware VRAM/UMA placement solver and fail-closed exit-14 gate.
use crate::commands::serve::GpuLayerRequest;
use crate::error::{CliError, Result};
pub const DISCRETE_HEADROOM_PCT: u64 = 15;
pub const UMA_HEADROOM_PCT: u64 = 25;

#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelMemoryProfile { pub total_layers: u32, pub weights_bytes: u64, pub kv_bytes: u64, pub gdn_state_bytes: u64, pub activation_bytes: u64 }

#[rustfmt::skip]
impl ModelMemoryProfile {
    pub fn from_session_dims(total_layers: u32, weights_bytes: u64, served_ctx: usize, kv_heads: usize, head_dim: usize, kv_elem_bytes: usize, is_hybrid_gdn: bool) -> Self {
        let (l, c, kvh, hd, eb) = (u64::from(total_layers), served_ctx as u64, kv_heads.max(1) as u64, head_dim.max(1) as u64, kv_elem_bytes.max(1) as u64);
        let kv = l.saturating_mul(c).saturating_mul(kvh).saturating_mul(hd).saturating_mul(2).saturating_mul(eb);
        let gdn = if is_hybrid_gdn { l.saturating_mul(kvh).saturating_mul(hd).saturating_mul(16) } else { 0 };
        Self { total_layers, weights_bytes: weights_bytes.max(1), kv_bytes: kv, gdn_state_bytes: gdn, activation_bytes: kvh.saturating_mul(hd).saturating_mul(4) }
    }
    pub fn required_bytes(&self, layers_on_gpu: u32, is_uma: bool) -> Result<u64> {
        if self.total_layers == 0 || layers_on_gpu > self.total_layers { return Err(CliError::InvalidInput(format!("invalid layers {layers_on_gpu}/{}", self.total_layers))); }
        let w = (u128::from(self.weights_bytes) * u128::from(layers_on_gpu)).div_ceil(u128::from(self.total_layers));
        let base = w + u128::from(self.kv_bytes) + u128::from(self.gdn_state_bytes) + u128::from(self.activation_bytes);
        let pct = if is_uma { UMA_HEADROOM_PCT } else { DISCRETE_HEADROOM_PCT };
        u64::try_from(base + (base * u128::from(pct)).div_ceil(100)).map_err(|_| CliError::InvalidInput("overflow".into()))
    }
    pub fn max_fitting_layers(&self, available_bytes: u64, is_uma: bool) -> Result<u32> {
        if self.total_layers == 0 { return Err(CliError::InvalidInput("model has 0 layers".into())); }
        let (mut lo, mut hi, mut best) = (0u32, self.total_layers, 0u32);
        while lo <= hi {
            let mid = lo + (hi - lo) / 2;
            if mid == 0 || self.required_bytes(mid, is_uma)? <= available_bytes { best = mid; if mid == self.total_layers { break; } lo = mid + 1; } else { hi = mid - 1; }
        }
        Ok(best)
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlacementMode { FullGpu, Hybrid, CpuOnly }
#[rustfmt::skip]
impl PlacementMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self { Self::FullGpu => "full_gpu", Self::Hybrid => "hybrid_moe_spill", Self::CpuOnly => "cpu_only" }
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlacementDecision {
    pub backend: String, pub device_name: String, pub mode: PlacementMode,
    pub gpu_layers_resolved: u32, pub gpu_layers_total: u32, pub reserve_bytes: u64, pub reason: String,
}

#[rustfmt::skip]
impl PlacementDecision {
    #[must_use]
    pub fn stderr_banner(&self) -> String {
        format!("[apr] backend={} device=\"{}\" offload={}/{} layers ({}) reason=\"{}\"",
            self.backend, self.device_name, self.gpu_layers_resolved, self.gpu_layers_total, self.mode.as_str(), self.reason)
    }
    #[must_use]
    pub fn to_json_value(&self) -> serde_json::Value {
        serde_json::json!({ "backend": self.backend, "device": self.device_name, "offload_policy": self.mode.as_str(),
            "gpu_layers_resolved": self.gpu_layers_resolved, "gpu_layers_total": self.gpu_layers_total,
            "reserve_bytes": self.reserve_bytes, "reason": self.reason })
    }
}

#[rustfmt::skip]
#[derive(Debug, Clone, Copy, Default)]
pub struct PlacementRequest<'a> { pub gpu: bool, pub no_gpu: bool, pub backend: Option<&'a str>, pub gpu_layers: Option<GpuLayerRequest> }

#[cfg(feature = "inference")]
#[rustfmt::skip]
mod solver {
    use super::*;
    use trueno::registry::{BackendEntry, BackendKind, BackendRegistry, MemKind, Reason, Source, Status};

    fn is_ready(e: &BackendEntry) -> bool { matches!(e.status, Status::Ready) }
    fn is_uma(e: &BackendEntry) -> bool { matches!(e.mem_kind, MemKind::Unified { .. }) }
    fn eff_free(e: &BackendEntry) -> Option<u64> {
        let f = e.mem_free?;
        Some(match e.mem_kind { MemKind::Unified { working_set_limit: Some(c) } => f.min(c), _ => f })
    }
    fn compiled(e: &BackendEntry) -> bool {
        !matches!(e.source, Source::NotCompiled) && !matches!(e.status, Status::Unavailable(Reason::NotCompiled))
    }
    fn parse_kind(s: &str) -> Result<BackendKind> {
        match s { "cpu" => Ok(BackendKind::Cpu), "cuda" => Ok(BackendKind::Cuda), "metal" => Ok(BackendKind::Metal), "hip" | "rocm" => Ok(BackendKind::Hip), "wgpu" => Ok(BackendKind::Wgpu), other => Err(CliError::InvalidInput(format!("unknown backend `{other}`"))) }
    }
    fn mk(b: String, d: String, m: PlacementMode, k: u32, t: u32, r: u64, why: String) -> PlacementDecision { PlacementDecision { backend: b, device_name: d, mode: m, gpu_layers_resolved: k, gpu_layers_total: t, reserve_bytes: r, reason: why } }
    fn cpu(reg: &BackendRegistry, total: u32, why: &str) -> PlacementDecision {
        let n = reg.entries.iter().find(|e| e.kind == BackendKind::Cpu).map_or_else(|| "host cpu".into(), |e| e.device_name.clone());
        mk("cpu".into(), n, PlacementMode::CpuOnly, 0, total, 0, why.into())
    }
    fn fit(reg: &BackendRegistry, kind: BackendKind, layers: u32, p: &ModelMemoryProfile) -> Result<Option<(BackendEntry, u64)>> {
        let Some(raw) = reg.entries.iter().find(|e| e.kind == kind && is_ready(e)) else { return Ok(None); };
        let Some(cap) = eff_free(raw) else { return Ok(None); };
        let res = p.required_bytes(layers, is_uma(raw))?;
        if res > cap { return Ok(None); }
        let chk = reg.clone().with_reserve(res, "fuj-02 moe-vram-uma-solver");
        let Some(after) = chk.entries.iter().find(|e| e.kind == kind && is_ready(e)) else { return Ok(None); };
        Ok(Some((after.clone(), res)))
    }

    fn solve_explicit(reg: &BackendRegistry, req: &PlacementRequest<'_>, p: &ModelMemoryProfile, layers: u32) -> Result<PlacementDecision> {
        let total = p.total_layers;
        let ek = match req.backend { Some("gpu") | None => None, Some(n) => Some(parse_kind(n)?) };
        let cs = ek.map_or_else(|| vec![BackendKind::Cuda, BackendKind::Metal, BackendKind::Hip, BackendKind::Wgpu], |k| vec![k]);
        if !cs.iter().any(|k| reg.entries.iter().any(|e| e.kind == *k && compiled(e))) {
            return Err(CliError::FeatureDisabled(format!("backend {:?} is not compiled", req.backend.unwrap_or("gpu"))));
        }
        for k in &cs {
            if let Some((e, res)) = fit(reg, *k, layers, p)? {
                let hyb = layers < total;
                let (b, m) = if hyb { (format!("{}+cpu", k.as_str()), PlacementMode::Hybrid) } else { (k.as_str().into(), PlacementMode::FullGpu) };
                return Ok(mk(b, e.device_name, m, layers, total, res, format!("explicit fitted {layers}/{total}")));
            }
        }
        Err(CliError::BackendUnavailable(format!("explicit request ({layers}/{total}) exceeds VRAM/UMA")))
    }

    fn solve_auto(reg: &BackendRegistry, p: &ModelMemoryProfile) -> Result<PlacementDecision> {
        let total = p.total_layers;
        if let Some((e, res)) = fit(reg, BackendKind::Cuda, total, p)? {
            return Ok(mk("cuda".into(), e.device_name, PlacementMode::FullGpu, total, total, res, "auto-ladder: CUDA full".into()));
        }
        if let Some(raw) = reg.entries.iter().find(|e| e.kind == BackendKind::Cuda && is_ready(e)) {
            let k = eff_free(raw).map(|a| p.max_fitting_layers(a, is_uma(raw))).transpose()?.unwrap_or(0);
            if k > 0 && k < total {
                if let Some((e, res)) = fit(reg, BackendKind::Cuda, k, p)? {
                    return Ok(mk("cuda+cpu".into(), e.device_name, PlacementMode::Hybrid, k, total, res, format!("auto-ladder: CUDA+CPU hybrid ({k}/{total})")));
                }
            }
        }
        for k in [BackendKind::Metal, BackendKind::Hip, BackendKind::Wgpu] {
            if let Some((e, res)) = fit(reg, k, total, p)? {
                return Ok(mk(k.as_str().into(), e.device_name, PlacementMode::FullGpu, total, total, res, format!("auto-ladder: {} full", k.as_str())));
            }
        }
        Ok(cpu(reg, total, "auto-ladder: insufficient VRAM/UMA"))
    }

    pub fn solve_placement(reg: &BackendRegistry, req: &PlacementRequest<'_>, p: &ModelMemoryProfile) -> Result<PlacementDecision> {
        let total = p.total_layers;
        if total == 0 { return Err(CliError::InvalidInput("model has 0 layers".into())); }
        if req.no_gpu || req.backend == Some("cpu") || req.gpu_layers == Some(GpuLayerRequest::None) {
            return Ok(cpu(reg, total, "explicit cpu request"));
        }
        let exp = req.gpu || req.backend.is_some() || matches!(req.gpu_layers, Some(GpuLayerRequest::All | GpuLayerRequest::Exact(_)));
        let target = match req.gpu_layers {
            Some(GpuLayerRequest::Exact(n)) if n > total => return Err(CliError::BackendUnavailable(format!("--gpu-layers {n} > {total}"))),
            Some(GpuLayerRequest::Exact(n)) => Some(n),
            Some(GpuLayerRequest::All) => Some(total),
            _ if exp => Some(total),
            _ => None,
        };
        match target { Some(layers) => solve_explicit(reg, req, p, layers), None => solve_auto(reg, p) }
    }
    pub fn resolve_serve_placement(p: &ModelMemoryProfile, req: &PlacementRequest<'_>) -> Result<PlacementDecision> {
        let reg = crate::registry::current().map_err(|e| CliError::BackendUnavailable(format!("backend registry unavailable: {e}")))?;
        let dec = solve_placement(reg, req, p)?;
        eprintln!("{} {}", dec.stderr_banner(), dec.to_json_value());
        Ok(dec)
    }
}

#[cfg(feature = "inference")]
pub use solver::{resolve_serve_placement, solve_placement};

#[cfg(all(test, feature = "inference"))]
#[path = "vram_solver_tests.rs"]
mod tests;
