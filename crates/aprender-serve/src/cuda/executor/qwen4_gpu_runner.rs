//! Q4-CUDA-07b1 (#8079): Device-resident `Qwen4GpuRunner` (resident weights + GDN state + indirect MoE).
#[rustfmt::skip]
use std::{ffi::c_void, path::Path};
#[rustfmt::skip]
use super::{qwen4_weights::{upload_qwen4_model, Qwen4ModelDeviceWeights, Qwen4WeightDtype}, CudaExecutor};
#[rustfmt::skip]
use crate::{gguf::qwen4_split_reader::Qwen4SplitReader, qwen4_cpu_model::Qwen4CpuModelConfig};
#[rustfmt::skip]
use trueno_gpu::{driver::{CudaModule, GpuBuffer, LaunchConfig}, kernels::{gdn::Qwen4FusedGdnDecodeKernel, Kernel, Qwen4MoeIndirectDownSharedKernel, Qwen4MoeIndirectDownSharedQ4kKernel, Qwen4MoeIndirectGateUpSwigluKernel, Qwen4MoeIndirectGateUpSwigluQ4kKernel}, GpuError};
/// Telemetry for device-resident `Qwen4GpuRunner` execution.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4GpuTelemetry {
    #[doc = "Total model weight bytes resident in GPU device memory."] pub total_device_bytes: u64,
    #[doc = "Number of trunk blocks uploaded (40 for Qwen4-35B-A3B)."] pub trunk_blocks: usize,
    #[doc = "Whether trailing blk.{n_layer} nextn MTP weights are resident on GPU."] pub mtp_loaded: bool,
    #[doc = "Total GPU fused GDN recurrent decode kernel executions."] pub gdn_gpu_steps: u64,
    #[doc = "Total GPU fused indirect-dispatch MoE executions (Q8_0 + Q4_K)."] pub moe_gpu_steps: u64,
}
#[rustfmt::skip]
fn bad(msg: impl Into<String>) -> GpuError { GpuError::InvalidLaunchConfig(msg.into()) }
#[rustfmt::skip]
pub(crate) fn combine_launch_sync(launch: Result<(), GpuError>, sync: Result<(), GpuError>) -> Result<(), GpuError> {
    match (launch, sync) {
        (Err(e), Err(se)) => Err(bad(format!("{e}; stream sync also failed: {se}"))),
        (Err(e), Ok(())) => Err(e), (Ok(()), Err(se)) => Err(se), (Ok(()), Ok(())) => Ok(()),
    }
}
#[rustfmt::skip]
fn check_moe_dims(dt: Qwen4WeightDtype, ne: usize, nf: usize, nx: usize, tk: usize) -> Result<(u32, u32, u32, u32, usize, usize), GpuError> {
    if !matches!(dt, Qwen4WeightDtype::Q8_0 | Qwen4WeightDtype::Q4K) { return Err(bad("MoE GPU kernel requires uniform Q8_0 or Q4_K expert weights")); }
    if nx == 0 || tk == 0 || tk > nx || tk > 65_535 { return Err(bad("MoE top_k must be in 1..=min(num_experts, 65535)")); }
    let to_u32 = |v: usize, m: &str| u32::try_from(v).map_err(|_| bad(m));
    let (ne_u, nf_u, nx_u, tk_u) = (to_u32(ne, "MoE dim overflows u32")?, to_u32(nf, "MoE dim overflows u32")?, to_u32(nx, "num_experts overflows u32")?, to_u32(tk, "MoE dim overflows u32")?);
    let (blk_sz, blk_b) = if dt == Qwen4WeightDtype::Q8_0 { (32usize, 34usize) } else { (256usize, 144usize) };
    if ne == 0 || nf == 0 || ne % blk_sz != 0 || nf % blk_sz != 0 { return Err(bad("MoE dims not aligned to quant block")); }
    Ok((ne_u, nf_u, nx_u, tk_u, blk_sz, blk_b))
}
#[rustfmt::skip]
pub(crate) fn plan_moe_step(
    dt: Qwen4WeightDtype, ne: usize, nf: usize, nx: usize, tk: usize,
    lens: [usize; 3], top_ids: &[u32], w_lens: [usize; 4],
) -> Result<(u32, u32, u32, u32, usize), GpuError> {
    let (ne_u, nf_u, nx_u, tk_u, blk_sz, blk_b) = check_moe_dims(dt, ne, nf, nx, tk)?;
    if lens[0] != ne || top_ids.len() != tk || lens[1] != tk || lens[2] != nf { return Err(bad("MoE input slice length mismatch")); }
    if top_ids.iter().any(|&id| id >= nx_u) { return Err(bad("top_ids entry out of range (>= num_experts)")); }
    let mul = |xs: &[usize]| xs.iter().try_fold(1usize, |a, &v| a.checked_mul(v)).ok_or_else(|| bad("MoE size overflow"));
    let (gu_b, dn_b, sh_b, mid_n) = (mul(&[nx, nf, ne / blk_sz, blk_b])?, mul(&[nx, ne, nf / blk_sz, blk_b])?, mul(&[ne, nf / blk_sz, blk_b])?, mul(&[tk, nf])?);
    if w_lens[0] < gu_b || w_lens[1] < gu_b || w_lens[2] < dn_b || w_lens[3] < sh_b { return Err(bad("resident MoE weight buffer shorter than expected")); }
    Ok((ne_u, nf_u, nx_u, tk_u, mid_n))
}
type MoeKernelSpec = (String, String, (u32, u32, u32), (u32, u32, u32));
#[rustfmt::skip]
fn build_moe_specs(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> (MoeKernelSpec, MoeKernelSpec) {
    if dt == Qwen4WeightDtype::Q8_0 {
        let (k1, k2) = (Qwen4MoeIndirectGateUpSwigluKernel::new(ne, nf, nx, tk), Qwen4MoeIndirectDownSharedKernel::new(ne, nf, nx, tk));
        ((k1.name().into(), k1.emit_ptx(), k1.grid(), k1.block()), (k2.name().into(), k2.emit_ptx(), k2.grid(), k2.block()))
    } else {
        let (k1, k2) = (Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(ne, nf, nx, tk), Qwen4MoeIndirectDownSharedQ4kKernel::new(ne, nf, nx, tk));
        ((k1.name().into(), k1.emit_ptx(), k1.grid(), k1.block()), (k2.name().into(), k2.emit_ptx(), k2.grid(), k2.block()))
    }
}
#[rustfmt::skip]
fn moe_weight_ptrs(blk: &super::qwen4_weights::Qwen4BlockDeviceWeights) -> Result<(Qwen4WeightDtype, [u64; 4], [usize; 4]), GpuError> {
    let get = |k: &str| blk.tensors.get(k).ok_or_else(|| bad(format!("missing {k}")));
    let (wg, wu, wd, wsd) = (get("ffn_gate_exps.weight")?, get("ffn_up_exps.weight")?, get("ffn_down_exps.weight")?, get("ffn_down_shexp.weight")?);
    let dt = wg.dtype;
    if wu.dtype != dt || wd.dtype != dt || wsd.dtype != dt { return Err(bad("MoE GPU kernel requires uniform Q8_0 or Q4_K expert weights")); }
    Ok((dt, [wg.buf.as_ptr(), wu.buf.as_ptr(), wd.buf.as_ptr(), wsd.buf.as_ptr()], [wg.buf.len(), wu.buf.len(), wd.buf.len(), wsd.buf.len()]))
}

/// Device-resident Qwen4 GPU runner with real fused GDN & indirect MoE kernel dispatch.
#[rustfmt::skip]
pub struct Qwen4GpuRunner {
    exec: CudaExecutor,
    cfg: Qwen4CpuModelConfig,
    weights: Qwen4ModelDeviceWeights,
    gdn_states: Vec<Option<GpuBuffer<f32>>>,
    k_gdn: Qwen4FusedGdnDecodeKernel,
    m_gdn: CudaModule,
    #[doc = "Live GPU residency and kernel dispatch telemetry."] pub telemetry: Qwen4GpuTelemetry,
}

#[rustfmt::skip]
impl Qwen4GpuRunner {
    /// Open a split/single Qwen4 GGUF, upload all blocks to GPU device memory, and init GPU GDN states.
    pub fn open(path: &Path, max_ctx: usize, device_ordinal: i32, enable_mtp: bool) -> Result<Self, GpuError> {
        let reader = Qwen4SplitReader::open_from_shard(path).map_err(|e| bad(format!("open: {e}")))?;
        let cfg = Qwen4CpuModelConfig::from_reader(&reader, max_ctx).map_err(bad)?;
        let mut exec = CudaExecutor::new(device_ordinal)?;
        let weights = upload_qwen4_model(&mut exec, &reader, enable_mtp)?;
        let g = &cfg.layer.gdn;
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| bad("dim overflows u32"));
        let k_gdn = Qwen4FusedGdnDecodeKernel::new(to_u32(g.num_k_heads)?, to_u32(g.head_k_dim)?, to_u32(g.num_v_heads)?, to_u32(g.head_v_dim)?);
        let m_gdn = CudaModule::from_ptx(&exec.context, &k_gdn.emit_ptx())?;
        let state_elems = g.num_v_heads.checked_mul(g.head_v_dim).and_then(|v| v.checked_mul(g.head_k_dim)).ok_or_else(|| bad("state_elems overflow"))?;
        let zeros = vec![0.0f32; state_elems];
        let mut gdn_states = Vec::with_capacity(weights.blocks.len());
        for (il, _) in weights.blocks.iter().enumerate() {
            if cfg.meta.recurrent.get(il) == Some(&true) {
                gdn_states.push(Some(GpuBuffer::from_host_device(&exec.context, &zeros)?));
            } else {
                gdn_states.push(None);
            }
        }
        let telemetry = Qwen4GpuTelemetry {
            total_device_bytes: weights.total_device_bytes as u64, trunk_blocks: weights.blocks.len(),
            mtp_loaded: weights.mtp_block.is_some(), gdn_gpu_steps: 0, moe_gpu_steps: 0,
        };
        Ok(Self { exec, cfg, weights, gdn_states, k_gdn, m_gdn, telemetry })
    }
    #[doc = "Validated Qwen4 model configuration."] #[must_use] pub fn config(&self) -> &Qwen4CpuModelConfig { &self.cfg }
    #[doc = "Uploaded device-resident weights."] #[must_use] pub fn weights(&self) -> &Qwen4ModelDeviceWeights { &self.weights }
    /// Zero all persistent GPU GDN recurrent states.
    pub fn reset(&mut self) -> Result<(), GpuError> {
        let g = &self.cfg.layer.gdn;
        let n = g.num_v_heads.checked_mul(g.head_v_dim).and_then(|v| v.checked_mul(g.head_k_dim)).ok_or_else(|| bad("state_elems overflow"))?;
        let zeros = vec![0.0f32; n];
        for s in self.gdn_states.iter_mut().flatten() { s.copy_from_host(&zeros)?; }
        Ok(())
    }

    /// Execute one fused GDN recurrent decode step on GPU against layer `il`'s resident state and weights.
    pub fn step_gdn_state_gpu(&mut self, il: usize, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta_raw: &[f32]) -> Result<Vec<f32>, GpuError> {
        let g = &self.cfg.layer.gdn;
        let qk_n = g.num_k_heads.checked_mul(g.head_k_dim).ok_or_else(|| bad("GDN qk size overflow"))?;
        let v_n = g.num_v_heads.checked_mul(g.head_v_dim).ok_or_else(|| bad("GDN v size overflow"))?;
        let nv = g.num_v_heads;
        if q.len() != qk_n || k.len() != qk_n || v.len() != v_n || alpha.len() != nv || beta_raw.len() != nv {
            return Err(bad("GDN input slice length mismatch"));
        }
        let blk = self.weights.blocks.get(il).ok_or_else(|| bad("invalid layer index"))?;
        let dt_b = blk.tensors.get("ssm_dt.bias").ok_or_else(|| bad("missing ssm_dt.bias"))?;
        let ssm_a = blk.tensors.get("ssm_a").ok_or_else(|| bad("missing ssm_a"))?;
        let nv_bytes = nv.checked_mul(4).ok_or_else(|| bad("nv byte size overflow"))?;
        if dt_b.dtype != Qwen4WeightDtype::F32 || ssm_a.dtype != Qwen4WeightDtype::F32 || dt_b.buf.len() < nv_bytes || ssm_a.buf.len() < nv_bytes {
            return Err(bad("ssm_dt.bias / ssm_a must be F32 with >= num_v_heads elements"));
        }
        let st = self.gdn_states.get(il).and_then(|o| o.as_ref()).ok_or_else(|| bad("layer is not GDN"))?;
        let (dq, dk, dv) = (GpuBuffer::from_host_device(&self.exec.context, q)?, GpuBuffer::from_host_device(&self.exec.context, k)?, GpuBuffer::from_host_device(&self.exec.context, v)?);
        let (dal, dbr, dout) = (GpuBuffer::from_host_device(&self.exec.context, alpha)?, GpuBuffer::from_host_device(&self.exec.context, beta_raw)?, GpuBuffer::<f32>::new_device(&self.exec.context, v_n)?);
        let (mut pq, mut pk, mut pv, mut pal, mut pdt, mut pa, mut pbr, mut pst, mut po) = (dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dal.as_ptr(), dt_b.buf.as_ptr(), ssm_a.buf.as_ptr(), dbr.as_ptr(), st.as_ptr(), dout.as_ptr());
        let mut args: [*mut c_void; 9] = [
            (&mut pq as *mut u64).cast(), (&mut pk as *mut u64).cast(), (&mut pv as *mut u64).cast(),
            (&mut pal as *mut u64).cast(), (&mut pdt as *mut u64).cast(), (&mut pa as *mut u64).cast(),
            (&mut pbr as *mut u64).cast(), (&mut pst as *mut u64).cast(), (&mut po as *mut u64).cast(),
        ];
        let cfg = LaunchConfig { grid: self.k_gdn.grid(), block: self.k_gdn.block(), shared_mem: self.k_gdn.shared_mem_bytes() };
        // SAFETY: All input/output/weight/state buffer sizes were validated above; stream syncs unconditionally.
        let r = unsafe { self.exec.stream.launch_kernel(&mut self.m_gdn, self.k_gdn.name(), &cfg, &mut args) };
        combine_launch_sync(r, self.exec.stream.synchronize())?;
        let mut out = vec![0.0f32; v_n]; dout.copy_to_host(&mut out)?;
        self.telemetry.gdn_gpu_steps += 1;
        Ok(out)
    }

    /// Execute fused indirect-dispatch MoE (Q8_0 or Q4_K) on GPU against layer `il`'s resident weights.
    pub fn step_moe_gpu(&mut self, il: usize, x: &[f32], top_ids: &[u32], top_weights: &[f32], shexp_hidden: &[f32], shexp_gate: f32) -> Result<Vec<f32>, GpuError> {
        let (ne, nf, nx, tk) = (self.cfg.layer.attn.indexer.hidden, self.cfg.layer.expert_ffn, self.cfg.layer.num_experts, self.cfg.layer.top_k);
        let blk = self.weights.blocks.get(il).ok_or_else(|| bad("invalid layer index"))?;
        let (dt, [mut pg, mut pu, mut pd, mut psd], w_lens) = moe_weight_ptrs(blk)?;
        let (ne_u, nf_u, nx_u32, tk_u, mid_n) = plan_moe_step(dt, ne, nf, nx, tk, [x.len(), top_weights.len(), shexp_hidden.len()], top_ids, w_lens)?;
        let (dx, dids, dwts) = (GpuBuffer::from_host_device(&self.exec.context, x)?, GpuBuffer::from_host_device(&self.exec.context, top_ids)?, GpuBuffer::from_host_device(&self.exec.context, top_weights)?);
        let (dsh, dsg, dmid, dout) = (GpuBuffer::from_host_device(&self.exec.context, shexp_hidden)?, GpuBuffer::from_host_device(&self.exec.context, &[shexp_gate])?, GpuBuffer::<f32>::new_device(&self.exec.context, mid_n)?, GpuBuffer::<f32>::new_device(&self.exec.context, ne)?);
        let (mut px, mut pids, mut pmid, mut pw, mut psh, mut psg, mut po) = (dx.as_ptr(), dids.as_ptr(), dmid.as_ptr(), dwts.as_ptr(), dsh.as_ptr(), dsg.as_ptr(), dout.as_ptr());
        let mut a1: [*mut c_void; 5] = [(&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast()];
        let mut a2: [*mut c_void; 8] = [(&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast()];
        let ((n1, ptx1, g1, b1), (n2, ptx2, g2, b2)) = build_moe_specs(dt, ne_u, nf_u, nx_u32, tk_u);
        let (mut m1, mut m2) = (CudaModule::from_ptx(&self.exec.context, &ptx1)?, CudaModule::from_ptx(&self.exec.context, &ptx2)?);
        let (c1, c2) = (LaunchConfig { grid: g1, block: b1, shared_mem: 0 }, LaunchConfig { grid: g2, block: b2, shared_mem: 0 });
        // SAFETY: All resident weight and scratch buffer sizes were validated above; stream syncs unconditionally.
        let r = unsafe { self.exec.stream.launch_kernel(&mut m1, &n1, &c1, &mut a1) }
            .and_then(|()| unsafe { self.exec.stream.launch_kernel(&mut m2, &n2, &c2, &mut a2) });
        combine_launch_sync(r, self.exec.stream.synchronize())?;
        let mut out = vec![0.0f32; ne]; dout.copy_to_host(&mut out)?;
        self.telemetry.moe_gpu_steps += 1;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "qwen4_gpu_runner_tests.rs"]
mod tests;
