//! Q4-CUDA-07b1 (#8079): Device-resident `Qwen4GpuRunner` combining full-model GPU weight
//! residency (`upload_qwen4_model`), persistent per-layer GDN state (`GpuBuffer::new_device`),
//! and real CUDA kernel dispatch (fused GDN decode + Q8_0/Q4_K indirect-dispatch MoE).

#[rustfmt::skip]
use std::{ffi::c_void, path::Path};
#[rustfmt::skip]
use super::{qwen4_weights::{upload_qwen4_model, Qwen4ModelDeviceWeights, Qwen4WeightDtype}, CudaExecutor};
#[rustfmt::skip]
use crate::{gguf::qwen4_split_reader::Qwen4SplitReader, qwen4_cpu_model::Qwen4CpuModelConfig};
#[rustfmt::skip]
use trueno_gpu::{
    driver::{CudaModule, GpuBuffer, LaunchConfig},
    kernels::{
        gdn::Qwen4FusedGdnDecodeKernel, Kernel, Qwen4MoeIndirectDownSharedKernel,
        Qwen4MoeIndirectDownSharedQ4kKernel, Qwen4MoeIndirectGateUpSwigluKernel,
        Qwen4MoeIndirectGateUpSwigluQ4kKernel,
    },
    GpuError,
};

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

fn bad(msg: impl Into<String>) -> GpuError {
    GpuError::InvalidLaunchConfig(msg.into())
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
        let k_gdn = Qwen4FusedGdnDecodeKernel::new(g.num_k_heads as u32, g.head_k_dim as u32, g.num_v_heads as u32, g.head_v_dim as u32);
        let m_gdn = CudaModule::from_ptx(&exec.context, &k_gdn.emit_ptx())?;
        let state_elems = g.num_v_heads * g.head_v_dim * g.head_k_dim;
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
        let zeros = vec![0.0f32; g.num_v_heads * g.head_v_dim * g.head_k_dim];
        for s in self.gdn_states.iter_mut().flatten() { s.copy_from_host(&zeros)?; }
        Ok(())
    }

    /// Execute one fused GDN recurrent decode step on GPU against layer `il`'s resident state and weights.
    pub fn step_gdn_state_gpu(&mut self, il: usize, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta_raw: &[f32]) -> Result<Vec<f32>, GpuError> {
        let g = &self.cfg.layer.gdn;
        let (qk_n, v_n, nv) = (g.num_k_heads * g.head_k_dim, g.num_v_heads * g.head_v_dim, g.num_v_heads);
        if q.len() != qk_n || k.len() != qk_n || v.len() != v_n || alpha.len() != nv || beta_raw.len() != nv {
            return Err(bad("GDN input slice length mismatch"));
        }
        let blk = self.weights.blocks.get(il).ok_or_else(|| bad("invalid layer index"))?;
        let dt_b = blk.tensors.get("ssm_dt.bias").ok_or_else(|| bad("missing ssm_dt.bias"))?;
        let ssm_a = blk.tensors.get("ssm_a").ok_or_else(|| bad("missing ssm_a"))?;
        if dt_b.dtype != Qwen4WeightDtype::F32 || ssm_a.dtype != Qwen4WeightDtype::F32 || dt_b.buf.len() < nv * 4 || ssm_a.buf.len() < nv * 4 {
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
        // SAFETY: All input/output/weight/state buffer sizes were validated above.
        unsafe { self.exec.stream.launch_kernel(&mut self.m_gdn, self.k_gdn.name(), &cfg, &mut args)?; }
        self.exec.stream.synchronize()?;
        let mut out = vec![0.0f32; v_n]; dout.copy_to_host(&mut out)?;
        self.telemetry.gdn_gpu_steps += 1;
        Ok(out)
    }

    /// Execute fused indirect-dispatch MoE (Q8_0 or Q4_K) on GPU against layer `il`'s resident weights.
    pub fn step_moe_gpu(&mut self, il: usize, x: &[f32], top_ids: &[u32], top_weights: &[f32], shexp_hidden: &[f32], shexp_gate: f32) -> Result<Vec<f32>, GpuError> {
        let (ne, nf, nx, tk) = (self.cfg.layer.attn.indexer.hidden, self.cfg.layer.expert_ffn, self.cfg.layer.num_experts, self.cfg.layer.top_k);
        if x.len() != ne || top_ids.len() != tk || top_weights.len() != tk || shexp_hidden.len() != nf {
            return Err(bad("MoE input slice length mismatch"));
        }
        let blk = self.weights.blocks.get(il).ok_or_else(|| bad("invalid layer index"))?;
        let get = |k: &str| blk.tensors.get(k).ok_or_else(|| bad(format!("missing {k}")));
        let (wg, wu, wd, wsd) = (get("ffn_gate_exps.weight")?, get("ffn_up_exps.weight")?, get("ffn_down_exps.weight")?, get("ffn_down_shexp.weight")?);
        let dt = wg.dtype;
        if wu.dtype != dt || wd.dtype != dt || wsd.dtype != dt || !matches!(dt, Qwen4WeightDtype::Q8_0 | Qwen4WeightDtype::Q4K) {
            return Err(bad("MoE GPU kernel requires uniform Q8_0 or Q4_K expert weights"));
        }
        let (blk_sz, blk_b) = if dt == Qwen4WeightDtype::Q8_0 { (32usize, 34usize) } else { (256usize, 144usize) };
        if ne % blk_sz != 0 || nf % blk_sz != 0 { return Err(bad("MoE dims not aligned to quant block")); }
        let (gu_b, dn_b, sh_b) = (nx * nf * (ne / blk_sz) * blk_b, nx * ne * (nf / blk_sz) * blk_b, ne * (nf / blk_sz) * blk_b);
        if wg.buf.len() < gu_b || wu.buf.len() < gu_b || wd.buf.len() < dn_b || wsd.buf.len() < sh_b {
            return Err(bad("resident MoE weight buffer shorter than expected"));
        }
        let (dx, dids, dwts) = (GpuBuffer::from_host_device(&self.exec.context, x)?, GpuBuffer::from_host_device(&self.exec.context, top_ids)?, GpuBuffer::from_host_device(&self.exec.context, top_weights)?);
        let (dsh, dsg, dmid, dout) = (GpuBuffer::from_host_device(&self.exec.context, shexp_hidden)?, GpuBuffer::from_host_device(&self.exec.context, &[shexp_gate])?, GpuBuffer::<f32>::new_device(&self.exec.context, tk * nf)?, GpuBuffer::<f32>::new_device(&self.exec.context, ne)?);
        let (mut px, mut pg, mut pu, mut pids, mut pmid) = (dx.as_ptr(), wg.buf.as_ptr(), wu.buf.as_ptr(), dids.as_ptr(), dmid.as_ptr());
        let (mut pd, mut pw, mut psh, mut psd, mut psg, mut po) = (wd.buf.as_ptr(), dwts.as_ptr(), dsh.as_ptr(), wsd.buf.as_ptr(), dsg.as_ptr(), dout.as_ptr());
        let mut a1: [*mut c_void; 5] = [(&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast()];
        let mut a2: [*mut c_void; 8] = [(&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast()];
        let (n1, ptx1, g1, b1, n2, ptx2, g2, b2) = if dt == Qwen4WeightDtype::Q8_0 {
            let k1 = Qwen4MoeIndirectGateUpSwigluKernel::new(ne as u32, nf as u32, nx as u32, tk as u32);
            let k2 = Qwen4MoeIndirectDownSharedKernel::new(ne as u32, nf as u32, nx as u32, tk as u32);
            (k1.name().to_string(), k1.emit_ptx(), k1.grid(), k1.block(), k2.name().to_string(), k2.emit_ptx(), k2.grid(), k2.block())
        } else {
            let k1 = Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(ne as u32, nf as u32, nx as u32, tk as u32);
            let k2 = Qwen4MoeIndirectDownSharedQ4kKernel::new(ne as u32, nf as u32, nx as u32, tk as u32);
            (k1.name().to_string(), k1.emit_ptx(), k1.grid(), k1.block(), k2.name().to_string(), k2.emit_ptx(), k2.grid(), k2.block())
        };
        let (mut m1, mut m2) = (CudaModule::from_ptx(&self.exec.context, &ptx1)?, CudaModule::from_ptx(&self.exec.context, &ptx2)?);
        let (c1, c2) = (LaunchConfig { grid: g1, block: b1, shared_mem: 0 }, LaunchConfig { grid: g2, block: b2, shared_mem: 0 });
        // SAFETY: All resident weight and scratch buffer sizes were validated above.
        unsafe {
            self.exec.stream.launch_kernel(&mut m1, &n1, &c1, &mut a1)?;
            self.exec.stream.launch_kernel(&mut m2, &n2, &c2, &mut a2)?;
        }
        self.exec.stream.synchronize()?;
        let mut out = vec![0.0f32; ne]; dout.copy_to_host(&mut out)?;
        self.telemetry.moe_gpu_steps += 1;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "qwen4_gpu_runner_tests.rs"]
mod tests;
