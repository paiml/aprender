//! Q4-CUDA-07b1 (#8079): Device-resident `Qwen4GpuRunner` (resident weights + GDN state + indirect MoE).
#[rustfmt::skip]
use {super::{qwen4_ple_cuda::PleCudaState, qwen4_weights::{upload_qwen4_model, Qwen4ModelDeviceWeights, Qwen4WeightDtype}, CudaExecutor}, crate::{gguf::qwen4_split_reader::Qwen4SplitReader, qwen4_cpu_model::Qwen4CpuModelConfig, qwen4_gpu_plan::{checked_gdn_state_elems, dtype_tag_for, exec_step_and_read, gdn_f32_flags, moe_gate_up_args, moe_kernel_names, plan_gdn_step, plan_moe_step, run_launch_then_sync, run_two_launches_then_sync, select_gdn_layer, select_layer, select_moe_family, to_u32_dim}, qwen4_ple_cuda_plan::check_ple_gate_val_lens}, std::{ffi::c_void, path::Path}, trueno_gpu::{driver::{CudaModule, GpuBuffer, LaunchConfig}, kernels::{gdn::Qwen4FusedGdnDecodeKernel, Kernel, Qwen4MoeIndirectDownSharedKernel, Qwen4MoeIndirectDownSharedQ4kKernel, Qwen4MoeIndirectGateUpSwigluKernel, Qwen4MoeIndirectGateUpSwigluQ4kKernel}, GpuError}};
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
type MoeKernelSpec = (String, String, (u32, u32, u32), (u32, u32, u32));
#[rustfmt::skip]
fn build_moe_specs(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> Result<(MoeKernelSpec, MoeKernelSpec), GpuError> {
    let (n1, n2) = moe_kernel_names(dt).map_err(bad)?;
    select_moe_family(dt, || { let (k1, k2) = (Qwen4MoeIndirectGateUpSwigluKernel::new(ne, nf, nx, tk), Qwen4MoeIndirectDownSharedKernel::new(ne, nf, nx, tk)); ((n1.into(), k1.emit_ptx(), k1.grid(), k1.block()), (n2.into(), k2.emit_ptx(), k2.grid(), k2.block())) },
        || { let (k1, k2) = (Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(ne, nf, nx, tk), Qwen4MoeIndirectDownSharedQ4kKernel::new(ne, nf, nx, tk)); ((n1.into(), k1.emit_ptx(), k1.grid(), k1.block()), (n2.into(), k2.emit_ptx(), k2.grid(), k2.block())) }).map_err(bad)
}
#[rustfmt::skip]
fn moe_weight_ptrs(blk: &super::qwen4_weights::Qwen4BlockDeviceWeights) -> Result<(Qwen4WeightDtype, [u8; 4], [u64; 4], [usize; 4]), GpuError> {
    let get = |k: &str| blk.tensors.get(k).ok_or_else(|| bad(format!("missing {k}")));
    let (wg, wu, wd, wsd) = (get("ffn_gate_exps.weight")?, get("ffn_up_exps.weight")?, get("ffn_down_exps.weight")?, get("ffn_down_shexp.weight")?);
    let tags = [dtype_tag_for(wg.dtype), dtype_tag_for(wu.dtype), dtype_tag_for(wd.dtype), dtype_tag_for(wsd.dtype)];
    Ok((wg.dtype, tags, [wg.buf.as_ptr(), wu.buf.as_ptr(), wd.buf.as_ptr(), wsd.buf.as_ptr()], [wg.buf.len(), wu.buf.len(), wd.buf.len(), wsd.buf.len()]))
}
/// Device-resident Qwen4 GPU runner with real fused GDN & indirect MoE kernel dispatch.
#[rustfmt::skip]
pub struct Qwen4GpuRunner {
    exec: CudaExecutor, cfg: Qwen4CpuModelConfig, weights: Qwen4ModelDeviceWeights,
    gdn_states: Vec<Option<GpuBuffer<f32>>>, k_gdn: Qwen4FusedGdnDecodeKernel, m_gdn: CudaModule,
    ple_state: PleCudaState,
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
        let k_gdn = Qwen4FusedGdnDecodeKernel::new(to_u32_dim(g.num_k_heads, "dim").map_err(bad)?, to_u32_dim(g.head_k_dim, "dim").map_err(bad)?, to_u32_dim(g.num_v_heads, "dim").map_err(bad)?, to_u32_dim(g.head_v_dim, "dim").map_err(bad)?);
        let m_gdn = CudaModule::from_ptx(&exec.context, &k_gdn.emit_ptx())?;
        let zeros = vec![0.0f32; checked_gdn_state_elems(g.num_v_heads, g.head_v_dim, g.head_k_dim).map_err(bad)?];
        let mut gdn_states = Vec::with_capacity(weights.blocks.len());
        for (il, _) in weights.blocks.iter().enumerate() {
            gdn_states.push(if cfg.meta.recurrent.get(il) == Some(&true) { Some(GpuBuffer::from_host_device(&exec.context, &zeros)?) } else { None });
        }
        let ple_state = PleCudaState::new(&exec.context, to_u32_dim(cfg.layer.hc_count, "ple_c").map_err(bad)?, to_u32_dim(cfg.layer.attn.indexer.hidden, "ple_h").map_err(bad)?)?;
        let telemetry = Qwen4GpuTelemetry { total_device_bytes: weights.total_device_bytes as u64, trunk_blocks: weights.blocks.len(), mtp_loaded: weights.mtp_block.is_some(), gdn_gpu_steps: 0, moe_gpu_steps: 0 };
        Ok(Self { exec, cfg, weights, gdn_states, k_gdn, m_gdn, ple_state, telemetry })
    }
    #[doc = "Validated Qwen4 model configuration."] #[must_use] pub fn config(&self) -> &Qwen4CpuModelConfig { &self.cfg }
    #[doc = "Uploaded device-resident weights."] #[must_use] pub fn weights(&self) -> &Qwen4ModelDeviceWeights { &self.weights }
    /// Zero all persistent GPU GDN recurrent states.
    pub fn reset(&mut self) -> Result<(), GpuError> {
        let g = &self.cfg.layer.gdn;
        let zeros = vec![0.0f32; checked_gdn_state_elems(g.num_v_heads, g.head_v_dim, g.head_k_dim).map_err(bad)?];
        for s in self.gdn_states.iter_mut().flatten() { s.copy_from_host(&zeros)?; }
        Ok(())
    }
    /// Execute one fused GDN recurrent decode step on GPU against layer `il`'s resident state and weights.
    pub fn step_gdn_state_gpu(&mut self, il: usize, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta_raw: &[f32]) -> Result<Vec<f32>, GpuError> {
        let g = &self.cfg.layer.gdn;
        let (blk, st) = select_gdn_layer(&self.weights.blocks, &self.gdn_states, il).map_err(bad)?;
        let (dt_b, ssm_a) = (blk.tensors.get("ssm_dt.bias").ok_or_else(|| bad("missing ssm_dt.bias"))?, blk.tensors.get("ssm_a").ok_or_else(|| bad("missing ssm_a"))?);
        let (dt_f32, a_f32) = gdn_f32_flags(dt_b.dtype, ssm_a.dtype);
        let (_, v_n) = plan_gdn_step(g.num_k_heads, g.head_k_dim, g.num_v_heads, g.head_v_dim, [q.len(), k.len(), v.len(), alpha.len(), beta_raw.len()], dt_f32, a_f32, dt_b.buf.len(), ssm_a.buf.len()).map_err(bad)?;
        let (dq, dk, dv) = (GpuBuffer::from_host_device(&self.exec.context, q)?, GpuBuffer::from_host_device(&self.exec.context, k)?, GpuBuffer::from_host_device(&self.exec.context, v)?);
        let (dal, dbr, dout) = (GpuBuffer::from_host_device(&self.exec.context, alpha)?, GpuBuffer::from_host_device(&self.exec.context, beta_raw)?, GpuBuffer::<f32>::new_device(&self.exec.context, v_n)?);
        let (mut pq, mut pk, mut pv, mut pal, mut pdt, mut pa, mut pbr, mut pst, mut po) = (dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dal.as_ptr(), dt_b.buf.as_ptr(), ssm_a.buf.as_ptr(), dbr.as_ptr(), st.as_ptr(), dout.as_ptr());
        let mut args: [*mut c_void; 9] = [(&mut pq as *mut u64).cast(), (&mut pk as *mut u64).cast(), (&mut pv as *mut u64).cast(), (&mut pal as *mut u64).cast(), (&mut pdt as *mut u64).cast(), (&mut pa as *mut u64).cast(), (&mut pbr as *mut u64).cast(), (&mut pst as *mut u64).cast(), (&mut po as *mut u64).cast()];
        let cfg = LaunchConfig { grid: self.k_gdn.grid(), block: self.k_gdn.block(), shared_mem: self.k_gdn.shared_mem_bytes() };
        // SAFETY: All input/output/weight/state buffer sizes were validated above; stream syncs unconditionally.
        let ls = run_launch_then_sync(|| unsafe { self.exec.stream.launch_kernel(&mut self.m_gdn, self.k_gdn.name(), &cfg, &mut args) }, || self.exec.stream.synchronize(), bad);
        exec_step_and_read(ls, || { let mut out = vec![0.0f32; v_n]; dout.copy_to_host(&mut out)?; Ok(out) }, &mut self.telemetry.gdn_gpu_steps)
    }
    /// Execute fused indirect-dispatch MoE (Q8_0 or Q4_K) on GPU against layer `il`'s resident weights.
    pub fn step_moe_gpu(&mut self, il: usize, x: &[f32], top_ids: &[u32], top_weights: &[f32], shexp_hidden: &[f32], shexp_gate: f32) -> Result<Vec<f32>, GpuError> {
        let (ne, nf, nx, tk) = (self.cfg.layer.attn.indexer.hidden, self.cfg.layer.expert_ffn, self.cfg.layer.num_experts, self.cfg.layer.top_k);
        let blk = select_layer(&self.weights.blocks, il, None).map_err(bad)?;
        let (dt, tags, [mut pg, mut pu, mut pd, mut psd], w_lens) = moe_weight_ptrs(blk)?;
        let (ne_u, nf_u, nx_u32, tk_u, mid_n) = plan_moe_step(tags, ne, nf, nx, tk, [x.len(), top_weights.len(), shexp_hidden.len()], top_ids, w_lens).map_err(bad)?;
        let (dx, dids, dwts) = (GpuBuffer::from_host_device(&self.exec.context, x)?, GpuBuffer::from_host_device(&self.exec.context, top_ids)?, GpuBuffer::from_host_device(&self.exec.context, top_weights)?);
        let (dsh, dsg, dmid, dout) = (GpuBuffer::from_host_device(&self.exec.context, shexp_hidden)?, GpuBuffer::from_host_device(&self.exec.context, &[shexp_gate])?, GpuBuffer::<f32>::new_device(&self.exec.context, mid_n)?, GpuBuffer::<f32>::new_device(&self.exec.context, ne)?);
        let (mut px, mut pids, mut pmid, mut pw, mut psh, mut psg, mut po) = (dx.as_ptr(), dids.as_ptr(), dmid.as_ptr(), dwts.as_ptr(), dsh.as_ptr(), dsg.as_ptr(), dout.as_ptr());
        let mut a1: [*mut c_void; 5] = moe_gate_up_args((&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast());
        let mut a2: [*mut c_void; 8] = [(&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast()];
        let ((n1, ptx1, g1, b1), (n2, ptx2, g2, b2)) = build_moe_specs(dt, ne_u, nf_u, nx_u32, tk_u)?;
        let (mut m1, mut m2) = (CudaModule::from_ptx(&self.exec.context, &ptx1)?, CudaModule::from_ptx(&self.exec.context, &ptx2)?);
        let (c1, c2) = (LaunchConfig { grid: g1, block: b1, shared_mem: 0 }, LaunchConfig { grid: g2, block: b2, shared_mem: 0 });
        // SAFETY: All resident weight and scratch buffer sizes were validated above; stream syncs unconditionally.
        let ls = run_two_launches_then_sync(|| unsafe { self.exec.stream.launch_kernel(&mut m1, &n1, &c1, &mut a1) }, || unsafe { self.exec.stream.launch_kernel(&mut m2, &n2, &c2, &mut a2) }, || self.exec.stream.synchronize(), bad);
        exec_step_and_read(ls, || { let mut out = vec![0.0f32; ne]; dout.copy_to_host(&mut out)?; Ok(out) }, &mut self.telemetry.moe_gpu_steps)
    }
    /// Execute fused Layer-1 PLE gate-value on GPU via `PleCudaState::run_gate_val`.
    pub fn step_ple_gate_val_gpu(&mut self, key: &[f32], qry: &[f32], val: &[f32], seq: u32) -> Result<Vec<f32>, GpuError> {
        check_ple_gate_val_lens(key.len(), qry.len(), val.len(), key.len(), self.ple_state.c(), self.ple_state.h(), seq).map_err(bad)?;
        let (dk, dq, dv) = (GpuBuffer::from_host_device(&self.exec.context, key)?, GpuBuffer::from_host_device(&self.exec.context, qry)?, GpuBuffer::from_host_device(&self.exec.context, val)?);
        let mut dgv = GpuBuffer::<f32>::new_device(&self.exec.context, key.len())?;
        self.ple_state.run_gate_val(&self.exec.stream, &dk, &dq, &dv, &mut dgv, seq)?;
        let mut out = vec![0.0f32; key.len()];
        dgv.copy_to_host(&mut out)?;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "qwen4_gpu_runner_tests.rs"]
mod tests;
