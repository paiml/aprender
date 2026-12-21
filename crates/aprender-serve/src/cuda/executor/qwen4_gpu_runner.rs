//! Q4-CUDA-07b1 (#8079): Device-resident `Qwen4GpuRunner` (resident weights + GDN state + indirect MoE).
#[rustfmt::skip]
use {super::{qwen4_weights::{upload_qwen4_model, Qwen4ModelDeviceWeights, Qwen4WeightDtype}, CudaExecutor}, crate::{gguf::qwen4_split_reader::Qwen4SplitReader, qwen4_cpu_model::Qwen4CpuModelConfig, qwen4_gpu_plan::{bf16_gemv1_kernel_args, build_qsa_rope_tables, checked_gdn_state_elems, dtype_tag_for, ensure_scratch_buf, exec_bf16_matvec_step, exec_q8_matvec_step, exec_step_and_read, gdn_f32_flags, get_or_init_moe_slot, is_ud_moe_dtypes, lm_head_bf16_kernel_args, moe_cache_slot, moe_gate_up_args, moe_kernel_names, plan_gdn_step, plan_lm_head_init, plan_lm_head_step, plan_moe_step, plan_q8_matvec_multi, plan_qsa_init, plan_qsa_step, q8_gemv1_kernel_args, run_launch_then_sync, run_two_launches_then_sync, select_gdn_layer, select_layer, select_moe_family, select_qsa_layer, to_u32_dim, ud_dn4_args, ud_dn_slot, ud_gu4_args, ud_gu_slot, Bf16WeightPtr, F32InputPtr, F32OutPtr, Q8WeightPtr}}, std::{ffi::c_void, path::Path}, trueno_gpu::{driver::{CudaModule, GpuBuffer, LaunchConfig}, kernels::{gdn::Qwen4FusedGdnDecodeKernel, Kernel, Qwen4Bf16Gemv1Kernel, Qwen4Bf16GemvKernel, Qwen4MoeIndirectDownSharedKernel, Qwen4MoeIndirectDownSharedQ4kKernel, Qwen4MoeIndirectDownSharedQ5k4Kernel, Qwen4MoeIndirectDownSharedQ6k4Kernel, Qwen4MoeIndirectGateUpSwigluIq4xs4Kernel, Qwen4MoeIndirectGateUpSwigluKernel, Qwen4MoeIndirectGateUpSwigluQ4k4Kernel, Qwen4MoeIndirectGateUpSwigluQ4kKernel, Qwen4MoeIndirectGateUpSwigluQ5k4Kernel, Qwen4Q8_0Gemv1Kernel, Qwen4QsaGqaDecodeGateKernel, Qwen4QsaPrepKvAppendKernel}, GpuError}};
/// Telemetry for device-resident `Qwen4GpuRunner` execution.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
#[rustfmt::skip]
pub struct Qwen4GpuTelemetry {
    #[doc = "Total model weight bytes resident in GPU device memory."] pub total_device_bytes: u64,
    #[doc = "Number of trunk blocks uploaded (40 for Qwen4-35B-A3B)."] pub trunk_blocks: usize,
    #[doc = "Whether trailing blk.{n_layer} nextn MTP weights are resident on GPU."] pub mtp_loaded: bool,
    #[doc = "Total GPU fused GDN recurrent decode kernel executions."] pub gdn_gpu_steps: u64,
    #[doc = "Total GPU fused QSA KV-append + GQA decode kernel executions."] pub qsa_gpu_steps: u64,
    #[doc = "Total GPU fused indirect-dispatch MoE executions (Q8_0 + Q4_K)."] pub moe_gpu_steps: u64,
    #[doc = "Total GPU BF16 LM-head GEMV executions."] pub lm_head_gpu_steps: u64,
    #[doc = "Total GPU Q8_0 dense matvec executions."] pub q8_matvec_gpu_steps: u64,
}
#[rustfmt::skip]
fn bad(msg: impl Into<String>) -> GpuError { GpuError::InvalidLaunchConfig(msg.into()) }
type MoeKernelSpec = (String, String, (u32, u32, u32), (u32, u32, u32));
type MoeCachedOne = (String, LaunchConfig, CudaModule);
type MoeCachedPair = (
    String,
    LaunchConfig,
    CudaModule,
    String,
    LaunchConfig,
    CudaModule,
);
#[rustfmt::skip]
fn upload_scratch<'a, T: Copy>(ctx: &trueno_gpu::driver::CudaContext, slot: &'a mut Option<(usize, GpuBuffer<T>)>, data: &[T]) -> Result<&'a GpuBuffer<T>, GpuError> {
    let b = ensure_scratch_buf(slot, data.len(), |n| GpuBuffer::<T>::new_device(ctx, n))?;
    b.copy_from_host_at(data, 0)?;
    Ok(b)
}
#[rustfmt::skip]
fn alloc_scratch<'a, T>(ctx: &trueno_gpu::driver::CudaContext, slot: &'a mut Option<(usize, GpuBuffer<T>)>, len: usize) -> Result<&'a GpuBuffer<T>, GpuError> {
    ensure_scratch_buf(slot, len, |n| GpuBuffer::<T>::new_device(ctx, n)).map(|b| &*b)
}
#[rustfmt::skip]
fn build_moe_specs(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> Result<(MoeKernelSpec, MoeKernelSpec), GpuError> {
    let (n1, n2) = moe_kernel_names(dt).map_err(bad)?;
    select_moe_family(dt, || { let (k1, k2) = (Qwen4MoeIndirectGateUpSwigluKernel::new(ne, nf, nx, tk), Qwen4MoeIndirectDownSharedKernel::new(ne, nf, nx, tk)); ((n1.into(), k1.emit_ptx(), k1.grid(), k1.block()), (n2.into(), k2.emit_ptx(), k2.grid(), k2.block())) },
        || { let (k1, k2) = (Qwen4MoeIndirectGateUpSwigluQ4kKernel::new(ne, nf, nx, tk), Qwen4MoeIndirectDownSharedQ4kKernel::new(ne, nf, nx, tk)); ((n1.into(), k1.emit_ptx(), k1.grid(), k1.block()), (n2.into(), k2.emit_ptx(), k2.grid(), k2.block())) }).map_err(bad)
}
#[rustfmt::skip]
fn build_ud_gu_spec(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> Result<MoeKernelSpec, GpuError> {
    match dt {
        Qwen4WeightDtype::IQ4XS => { let k = Qwen4MoeIndirectGateUpSwigluIq4xs4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }
        Qwen4WeightDtype::Q4K => { let k = Qwen4MoeIndirectGateUpSwigluQ4k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }
        Qwen4WeightDtype::Q5K => { let k = Qwen4MoeIndirectGateUpSwigluQ5k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }
        _ => Err(bad("UD MoE gate/up requires IQ4XS, Q4K, or Q5K")),
    }
}
#[rustfmt::skip]
fn build_ud_dn_spec(dt: Qwen4WeightDtype, ne: u32, nf: u32, nx: u32, tk: u32) -> Result<MoeKernelSpec, GpuError> {
    match dt {
        Qwen4WeightDtype::Q5K => { let k = Qwen4MoeIndirectDownSharedQ5k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }
        Qwen4WeightDtype::Q6K => { let k = Qwen4MoeIndirectDownSharedQ6k4Kernel::new(ne, nf, nx, tk); Ok((k.name().into(), k.emit_ptx(), k.grid(), k.block())) }
        _ => Err(bad("UD MoE down requires Q5K or Q6K")),
    }
}
#[rustfmt::skip]
fn moe_weight_ptrs(blk: &super::qwen4_weights::Qwen4BlockDeviceWeights) -> Result<([Qwen4WeightDtype; 2], [u8; 4], [u64; 4], [usize; 4]), GpuError> {
    let get = |k: &str| blk.tensors.get(k).ok_or_else(|| bad(format!("missing {k}")));
    let (wg, wu, wd, wsd) = (get("ffn_gate_exps.weight")?, get("ffn_up_exps.weight")?, get("ffn_down_exps.weight")?, get("ffn_down_shexp.weight")?);
    let tags = [dtype_tag_for(wg.dtype), dtype_tag_for(wu.dtype), dtype_tag_for(wd.dtype), dtype_tag_for(wsd.dtype)];
    Ok(([wg.dtype, wd.dtype], tags, [wg.buf.as_ptr(), wu.buf.as_ptr(), wd.buf.as_ptr(), wsd.buf.as_ptr()], [wg.buf.len(), wu.buf.len(), wd.buf.len(), wsd.buf.len()]))
}
/// Device-resident Qwen4 GPU runner with real fused GDN & indirect MoE kernel dispatch.
#[rustfmt::skip]
pub struct Qwen4GpuRunner {
    exec: CudaExecutor, cfg: Qwen4CpuModelConfig, weights: Qwen4ModelDeviceWeights,
    gdn_states: Vec<Option<GpuBuffer<f32>>>, k_gdn: Qwen4FusedGdnDecodeKernel, m_gdn: CudaModule,
    qsa_kv: Vec<Option<(GpuBuffer<f32>, GpuBuffer<f32>)>>, qsa_kv_elems: usize,
    rope_cos: GpuBuffer<f32>, rope_sin: GpuBuffer<f32>,
    k_qsa_prep: Qwen4QsaPrepKvAppendKernel, m_qsa_prep: CudaModule,
    k_qsa_dec: Qwen4QsaGqaDecodeGateKernel, m_qsa_dec: CudaModule,
    moe_cache: [Option<MoeCachedPair>; 2],
    ud_gu_cache: [Option<MoeCachedOne>; 3],
    ud_dn_cache: [Option<MoeCachedOne>; 2],
    m_q8_gemv1: CudaModule,
    m_bf16_gemv1: CudaModule,
    q8_scratch_x: Option<(usize, GpuBuffer<f32>)>,
    q8_scratch_y: Option<(usize, GpuBuffer<f32>)>,
    f32_scratch: [Option<(usize, GpuBuffer<f32>)>; 6],
    u32_scratch: Option<(usize, GpuBuffer<u32>)>,
    lm_head_bf16: Option<(Qwen4Bf16GemvKernel, CudaModule)>,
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
        let a = &cfg.layer.attn;
        let (nh_u, nkv_u, hd_u, rot_u, ms_u, qsa_kv_elems) = plan_qsa_init(a.n_heads, a.n_kv, a.head_dim, cfg.layer.rope_dim, cfg.max_ctx).map_err(bad)?;
        let (cos_h, sin_h) = build_qsa_rope_tables(cfg.max_ctx, cfg.layer.rope_dim, cfg.layer.rope_theta).map_err(bad)?;
        let (rope_cos, rope_sin) = (GpuBuffer::from_host_device(&exec.context, &cos_h)?, GpuBuffer::from_host_device(&exec.context, &sin_h)?);
        let k_qsa_prep = Qwen4QsaPrepKvAppendKernel::new(nh_u, nkv_u, hd_u, rot_u, ms_u, a.indexer.eps);
        let m_qsa_prep = CudaModule::from_ptx(&exec.context, &k_qsa_prep.emit_ptx())?;
        let k_qsa_dec = Qwen4QsaGqaDecodeGateKernel::new(nh_u, nkv_u, hd_u, ms_u);
        let m_qsa_dec = CudaModule::from_ptx(&exec.context, &k_qsa_dec.emit_ptx())?;
        let kv_zeros = vec![0.0f32; qsa_kv_elems];
        let (mut gdn_states, mut qsa_kv) = (Vec::with_capacity(weights.blocks.len()), Vec::with_capacity(weights.blocks.len()));
        for (il, _) in weights.blocks.iter().enumerate() {
            let is_rec = cfg.meta.recurrent.get(il) == Some(&true);
            gdn_states.push(if is_rec { Some(GpuBuffer::from_host_device(&exec.context, &zeros)?) } else { None });
            qsa_kv.push(if is_rec { None } else { Some((GpuBuffer::from_host_device(&exec.context, &kv_zeros)?, GpuBuffer::from_host_device(&exec.context, &kv_zeros)?)) });
        }
        let lm_head_bf16 = match weights.globals.get("output.weight").and_then(|w| plan_lm_head_init(w.dtype == Qwen4WeightDtype::BF16, &w.dims, cfg.layer.attn.indexer.hidden)) {
            Some(d) => {
                let k = Qwen4Bf16GemvKernel::new(d.vocab, d.hidden);
                let m = CudaModule::from_ptx(&exec.context, &k.emit_ptx())?;
                Some((k, m))
            }
            None => None,
        };
        let m_q8_gemv1 = CudaModule::from_ptx(&exec.context, &Qwen4Q8_0Gemv1Kernel::new(32, 1).emit_ptx())?;
        let m_bf16_gemv1 = CudaModule::from_ptx(&exec.context, &Qwen4Bf16Gemv1Kernel.emit_ptx())?;
        let telemetry = Qwen4GpuTelemetry { total_device_bytes: weights.total_device_bytes as u64, trunk_blocks: weights.blocks.len(), mtp_loaded: weights.mtp_block.is_some(), gdn_gpu_steps: 0, qsa_gpu_steps: 0, moe_gpu_steps: 0, lm_head_gpu_steps: 0, q8_matvec_gpu_steps: 0 };
        Ok(Self { exec, cfg, weights, gdn_states, k_gdn, m_gdn, qsa_kv, qsa_kv_elems, rope_cos, rope_sin, k_qsa_prep, m_qsa_prep, k_qsa_dec, m_qsa_dec, moe_cache: [None, None], ud_gu_cache: [None, None, None], ud_dn_cache: [None, None], m_q8_gemv1, m_bf16_gemv1, q8_scratch_x: None, q8_scratch_y: None, f32_scratch: [None, None, None, None, None, None], u32_scratch: None, lm_head_bf16, telemetry })
    }
    #[doc = "Validated Qwen4 model configuration."] #[must_use] pub fn config(&self) -> &Qwen4CpuModelConfig { &self.cfg }
    #[doc = "Uploaded device-resident weights."] #[must_use] pub fn weights(&self) -> &Qwen4ModelDeviceWeights { &self.weights }
    /// Zero all persistent GPU GDN recurrent states and QSA KV caches.
    pub fn reset(&mut self) -> Result<(), GpuError> {
        let g = &self.cfg.layer.gdn;
        let zeros = vec![0.0f32; checked_gdn_state_elems(g.num_v_heads, g.head_v_dim, g.head_k_dim).map_err(bad)?];
        for s in self.gdn_states.iter_mut().flatten() { s.copy_from_host(&zeros)?; }
        let kv_zeros = vec![0.0f32; self.qsa_kv_elems];
        for (kc, vc) in self.qsa_kv.iter_mut().flatten() { kc.copy_from_host(&kv_zeros)?; vc.copy_from_host(&kv_zeros)?; }
        Ok(())
    }
    /// Execute one fused GDN recurrent decode step on GPU against layer `il`'s resident state and weights.
    pub fn step_gdn_state_gpu(&mut self, il: usize, q: &[f32], k: &[f32], v: &[f32], alpha: &[f32], beta_raw: &[f32]) -> Result<Vec<f32>, GpuError> {
        let g = &self.cfg.layer.gdn;
        let (blk, st) = select_gdn_layer(&self.weights.blocks, &self.gdn_states, il).map_err(bad)?;
        let (dt_b, ssm_a) = (blk.tensors.get("ssm_dt.bias").ok_or_else(|| bad("missing ssm_dt.bias"))?, blk.tensors.get("ssm_a").ok_or_else(|| bad("missing ssm_a"))?);
        let (dt_f32, a_f32) = gdn_f32_flags(dt_b.dtype, ssm_a.dtype);
        let (_, v_n) = plan_gdn_step(g.num_k_heads, g.head_k_dim, g.num_v_heads, g.head_v_dim, [q.len(), k.len(), v.len(), alpha.len(), beta_raw.len()], dt_f32, a_f32, dt_b.buf.len(), ssm_a.buf.len()).map_err(bad)?;
        let [s0, s1, s2, s3, s4, s5] = &mut self.f32_scratch;
        let (dq, dk, dv) = (upload_scratch(&self.exec.context, s0, q)?, upload_scratch(&self.exec.context, s1, k)?, upload_scratch(&self.exec.context, s2, v)?);
        let (dal, dbr, dout) = (upload_scratch(&self.exec.context, s3, alpha)?, upload_scratch(&self.exec.context, s4, beta_raw)?, alloc_scratch(&self.exec.context, s5, v_n)?);
        let (mut pq, mut pk, mut pv, mut pal, mut pdt, mut pa, mut pbr, mut pst, mut po) = (dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), dal.as_ptr(), dt_b.buf.as_ptr(), ssm_a.buf.as_ptr(), dbr.as_ptr(), st.as_ptr(), dout.as_ptr());
        let mut args: [*mut c_void; 9] = [(&mut pq as *mut u64).cast(), (&mut pk as *mut u64).cast(), (&mut pv as *mut u64).cast(), (&mut pal as *mut u64).cast(), (&mut pdt as *mut u64).cast(), (&mut pa as *mut u64).cast(), (&mut pbr as *mut u64).cast(), (&mut pst as *mut u64).cast(), (&mut po as *mut u64).cast()];
        let cfg = LaunchConfig { grid: self.k_gdn.grid(), block: self.k_gdn.block(), shared_mem: self.k_gdn.shared_mem_bytes() };
        // SAFETY: All input/output/weight/state buffer sizes were validated above; stream syncs unconditionally.
        let ls = run_launch_then_sync(|| unsafe { self.exec.stream.launch_kernel(&mut self.m_gdn, self.k_gdn.name(), &cfg, &mut args) }, || self.exec.stream.synchronize(), bad);
        exec_step_and_read(ls, || { let mut out = vec![0.0f32; v_n]; dout.copy_to_host_at(&mut out, 0)?; Ok(out) }, &mut self.telemetry.gdn_gpu_steps)
    }
    /// Execute one fused QSA QK-norm + partial RoPE + KV-append + GQA decode + sigmoid gate step on GPU.
    pub fn step_qsa_gpu(&mut self, il: usize, pos: u32, q_raw: &[f32], k_raw: &[f32], v_raw: &[f32], gate: &[f32]) -> Result<Vec<f32>, GpuError> {
        let a = &self.cfg.layer.attn;
        let (blk, (kc, vc)) = select_qsa_layer(&self.weights.blocks, &self.qsa_kv, il).map_err(bad)?;
        let (qn, kn) = (blk.tensors.get("attn_q_norm.weight").ok_or_else(|| bad("missing attn_q_norm.weight"))?, blk.tensors.get("attn_k_norm.weight").ok_or_else(|| bad("missing attn_k_norm.weight"))?);
        let (qn_f32, kn_f32) = gdn_f32_flags(qn.dtype, kn.dtype);
        let (q_n, _) = plan_qsa_step(a.n_heads, a.n_kv, a.head_dim, self.cfg.max_ctx, pos, [q_raw.len(), k_raw.len(), v_raw.len(), gate.len()], qn_f32, kn_f32, qn.buf.len(), kn.buf.len()).map_err(bad)?;
        let [s0, s1, s2, s3, s4, s5] = &mut self.f32_scratch;
        let (dq, dk, dv, dg) = (upload_scratch(&self.exec.context, s0, q_raw)?, upload_scratch(&self.exec.context, s1, k_raw)?, upload_scratch(&self.exec.context, s2, v_raw)?, upload_scratch(&self.exec.context, s3, gate)?);
        let (dpos, dq_out, dout) = (upload_scratch(&self.exec.context, &mut self.u32_scratch, &[pos])?, alloc_scratch(&self.exec.context, s4, q_n)?, alloc_scratch(&self.exec.context, s5, q_n)?);
        let (mut pq, mut pk, mut pv, mut pqn, mut pkn, mut pcos, mut psin, mut ppos, mut pqo, mut pkc, mut pvc, mut pg, mut po) = (dq.as_ptr(), dk.as_ptr(), dv.as_ptr(), qn.buf.as_ptr(), kn.buf.as_ptr(), self.rope_cos.as_ptr(), self.rope_sin.as_ptr(), dpos.as_ptr(), dq_out.as_ptr(), kc.as_ptr(), vc.as_ptr(), dg.as_ptr(), dout.as_ptr());
        let mut a1: [*mut c_void; 11] = [(&mut pq as *mut u64).cast(), (&mut pk as *mut u64).cast(), (&mut pv as *mut u64).cast(), (&mut pqn as *mut u64).cast(), (&mut pkn as *mut u64).cast(), (&mut pcos as *mut u64).cast(), (&mut psin as *mut u64).cast(), (&mut ppos as *mut u64).cast(), (&mut pqo as *mut u64).cast(), (&mut pkc as *mut u64).cast(), (&mut pvc as *mut u64).cast()];
        let mut a2: [*mut c_void; 6] = [(&mut pqo as *mut u64).cast(), (&mut pkc as *mut u64).cast(), (&mut pvc as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut ppos as *mut u64).cast(), (&mut po as *mut u64).cast()];
        let c1 = LaunchConfig { grid: self.k_qsa_prep.grid(), block: self.k_qsa_prep.block(), shared_mem: self.k_qsa_prep.shared_mem_bytes() };
        let c2 = LaunchConfig { grid: self.k_qsa_dec.grid(), block: self.k_qsa_dec.block(), shared_mem: self.k_qsa_dec.shared_mem_bytes() };
        // SAFETY: All input, norm, RoPE, KV-cache, and output buffer sizes were validated above; stream syncs unconditionally.
        let ls = run_two_launches_then_sync(|| unsafe { self.exec.stream.launch_kernel(&mut self.m_qsa_prep, self.k_qsa_prep.name(), &c1, &mut a1) }, || unsafe { self.exec.stream.launch_kernel(&mut self.m_qsa_dec, self.k_qsa_dec.name(), &c2, &mut a2) }, || self.exec.stream.synchronize(), bad);
        exec_step_and_read(ls, || { let mut out = vec![0.0f32; q_n]; dout.copy_to_host_at(&mut out, 0)?; Ok(out) }, &mut self.telemetry.qsa_gpu_steps)
    }
    /// Execute fused indirect-dispatch MoE (Q8_0, Q4_K, or UD-Q4_K_M mixed) on GPU against layer `il`'s resident weights.
    pub fn step_moe_gpu(&mut self, il: usize, x: &[f32], top_ids: &[u32], top_weights: &[f32], shexp_hidden: &[f32], shexp_gate: f32) -> Result<Vec<f32>, GpuError> {
        let (ne, nf, nx, tk) = (self.cfg.layer.attn.indexer.hidden, self.cfg.layer.expert_ffn, self.cfg.layer.num_experts, self.cfg.layer.top_k);
        let blk = select_layer(&self.weights.blocks, il, None).map_err(bad)?;
        let ([dt_gu, dt_dn], tags, [mut pg, mut pu, mut pd, mut psd], w_lens) = moe_weight_ptrs(blk)?;
        let (ne_u, nf_u, nx_u32, tk_u, mid_n) = plan_moe_step(tags, ne, nf, nx, tk, [x.len(), top_weights.len(), shexp_hidden.len()], top_ids, w_lens).map_err(bad)?;
        let is_ud = is_ud_moe_dtypes(tags);
        let [s0, s1, s2, s3, s4, s5] = &mut self.f32_scratch;
        let (dx, dids, dwts) = (upload_scratch(&self.exec.context, s0, x)?, upload_scratch(&self.exec.context, &mut self.u32_scratch, top_ids)?, upload_scratch(&self.exec.context, s1, top_weights)?);
        let (dsh, dsg) = (upload_scratch(&self.exec.context, s2, shexp_hidden)?, upload_scratch(&self.exec.context, s3, &[shexp_gate])?);
        let (dmid, dout) = (alloc_scratch(&self.exec.context, s4, if is_ud { mid_n * 2 } else { mid_n })?, alloc_scratch(&self.exec.context, s5, if is_ud { ne * 2 } else { ne })?);
        let (mut px, mut pids, mut pmid, mut pw, mut psh, mut psg, mut po) = (dx.as_ptr(), dids.as_ptr(), dmid.as_ptr(), dwts.as_ptr(), dsh.as_ptr(), dsg.as_ptr(), dout.as_ptr());
        let ls = if is_ud {
            let (mut pmid_pad, mut po_pad) = (pmid + (mid_n * 4) as u64, po + (ne * 4) as u64);
            let mut a1 = ud_gu4_args((&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast(), (&mut pmid_pad as *mut u64).cast());
            let mut a2 = ud_dn4_args((&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast(), (&mut po_pad as *mut u64).cast());
            let (s_gu, s_dn) = (ud_gu_slot(dt_gu).map_err(bad)?, ud_dn_slot(dt_dn).map_err(bad)?);
            let (n1, c1, m1) = get_or_init_moe_slot(&mut self.ud_gu_cache, s_gu, || { let (n, p, g, b) = build_ud_gu_spec(dt_gu, ne_u, nf_u, nx_u32, tk_u)?; Ok((n, LaunchConfig { grid: g, block: b, shared_mem: 0 }, CudaModule::from_ptx(&self.exec.context, &p)?)) }, bad)?;
            let (n2, c2, m2) = get_or_init_moe_slot(&mut self.ud_dn_cache, s_dn, || { let (n, p, g, b) = build_ud_dn_spec(dt_dn, ne_u, nf_u, nx_u32, tk_u)?; Ok((n, LaunchConfig { grid: g, block: b, shared_mem: 0 }, CudaModule::from_ptx(&self.exec.context, &p)?)) }, bad)?;
            // SAFETY: All resident UD weight and 2x-padded scratch buffers were validated above; stream syncs unconditionally.
            run_two_launches_then_sync(|| unsafe { self.exec.stream.launch_kernel(m1, n1, c1, &mut a1) }, || unsafe { self.exec.stream.launch_kernel(m2, n2, c2, &mut a2) }, || self.exec.stream.synchronize(), bad)
        } else {
            let mut a1: [*mut c_void; 5] = moe_gate_up_args((&mut px as *mut u64).cast(), (&mut pg as *mut u64).cast(), (&mut pu as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pmid as *mut u64).cast());
            let mut a2: [*mut c_void; 8] = [(&mut pmid as *mut u64).cast(), (&mut pd as *mut u64).cast(), (&mut pids as *mut u64).cast(), (&mut pw as *mut u64).cast(), (&mut psh as *mut u64).cast(), (&mut psd as *mut u64).cast(), (&mut psg as *mut u64).cast(), (&mut po as *mut u64).cast()];
            let slot = moe_cache_slot(dt_gu).map_err(bad)?;
            let (n1, c1, m1, n2, c2, m2) = get_or_init_moe_slot(&mut self.moe_cache, slot, || {
                let ((n1, ptx1, g1, b1), (n2, ptx2, g2, b2)) = build_moe_specs(dt_gu, ne_u, nf_u, nx_u32, tk_u)?;
                let (m1, m2) = (CudaModule::from_ptx(&self.exec.context, &ptx1)?, CudaModule::from_ptx(&self.exec.context, &ptx2)?);
                Ok((n1, LaunchConfig { grid: g1, block: b1, shared_mem: 0 }, m1, n2, LaunchConfig { grid: g2, block: b2, shared_mem: 0 }, m2))
            }, bad)?;
            // SAFETY: All resident weight and scratch buffer sizes were validated above; stream syncs unconditionally.
            run_two_launches_then_sync(|| unsafe { self.exec.stream.launch_kernel(m1, n1, c1, &mut a1) }, || unsafe { self.exec.stream.launch_kernel(m2, n2, c2, &mut a2) }, || self.exec.stream.synchronize(), bad)
        };
        exec_step_and_read(ls, || { let mut out = vec![0.0f32; ne]; dout.copy_to_host_at(&mut out, 0)?; Ok(out) }, &mut self.telemetry.moe_gpu_steps)
    }
    /// Execute BF16 LM-head GEMV (`output.weight`) on GPU against the resident global weight buffer.
    pub fn lm_head_gpu(&mut self, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let w = self.weights.globals.get("output.weight").ok_or_else(|| bad("missing output.weight"))?;
        let vocab = usize::try_from(*w.dims.first().unwrap_or(&0)).map_err(|_| bad("vocab overflows usize"))?;
        let (v_u, _) = plan_lm_head_step(vocab, self.cfg.layer.attn.indexer.hidden, x.len(), w.dtype == Qwen4WeightDtype::BF16, w.buf.len()).map_err(bad)?;
        let (k_lm, m_lm) = self.lm_head_bf16.as_mut().ok_or_else(|| bad("BF16 LM-head kernel not initialized"))?;
        let (dx, dout) = (GpuBuffer::from_host_device(&self.exec.context, x)?, GpuBuffer::<f32>::new_device(&self.exec.context, v_u as usize)?);
        let (mut pw, mut px, mut po) = (Bf16WeightPtr(w.buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(dout.as_ptr()));
        let mut args: [*mut c_void; 3] = lm_head_bf16_kernel_args(&mut pw, &mut px, &mut po);
        let lc = LaunchConfig { grid: k_lm.grid(), block: k_lm.block(), shared_mem: k_lm.shared_mem_bytes() };
        // SAFETY: Resident BF16 output.weight and input/output buffers were validated above; stream syncs unconditionally.
        let ls = run_launch_then_sync(|| unsafe { self.exec.stream.launch_kernel(m_lm, k_lm.name(), &lc, &mut args) }, || self.exec.stream.synchronize(), bad);
        exec_step_and_read(ls, || { let mut out = vec![0.0f32; v_u as usize]; dout.copy_to_host(&mut out)?; Ok(out) }, &mut self.telemetry.lm_head_gpu_steps)
    }
    /// Execute universal runtime-shaped Q8_0 or BF16 GEMV on GPU against a resident global or block tensor.
    pub fn matvec_q8_gpu(&mut self, layer: Option<usize>, key: &str, x: &[f32]) -> Result<Vec<f32>, GpuError> {
        let w = match layer { Some(il) => select_layer(&self.weights.blocks, il, None).map_err(bad)?.tensors.get(key), None => self.weights.globals.get(key) }.ok_or_else(|| bad(format!("missing {key}")))?;
        let (ctx, stream, sx, sy) = (&self.exec.context, &mut self.exec.stream, &mut self.q8_scratch_x, &mut self.q8_scratch_y);
        if w.dtype == Qwen4WeightDtype::BF16 {
            let m_bf16 = &mut self.m_bf16_gemv1;
            return exec_bf16_matvec_step(&w.dims, x.len(), true, w.buf.len(), |mut kd, mut nd, grid, block, smem, kname| {
                let dx = ensure_scratch_buf(sx, x.len(), |n| GpuBuffer::<f32>::new_device(ctx, n))?;
                dx.copy_from_host_at(x, 0)?;
                let dout = ensure_scratch_buf(sy, nd.0 as usize, |n| GpuBuffer::<f32>::new_device(ctx, n))?;
                let (mut pw, mut px, mut po) = (Bf16WeightPtr(w.buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(dout.as_ptr()));
                let mut args: [*mut c_void; 5] = bf16_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);
                let lc = LaunchConfig { grid, block, shared_mem: smem };
                // SAFETY: Resident BF16 weight and reusable scratch buffers were validated above; stream syncs unconditionally.
                run_launch_then_sync(|| unsafe { stream.launch_kernel(m_bf16, kname, &lc, &mut args) }, || stream.synchronize(), bad)?;
                let mut out = vec![0.0f32; nd.0 as usize];
                dout.copy_to_host_at(&mut out, 0)?;
                Ok(out)
            }, &mut self.telemetry.q8_matvec_gpu_steps, bad);
        }
        let m_q8 = &mut self.m_q8_gemv1;
        exec_q8_matvec_step(&w.dims, x.len(), w.dtype == Qwen4WeightDtype::Q8_0, w.buf.len(), |mut kd, mut nd, grid, block, kname| {
            let dx = ensure_scratch_buf(sx, x.len(), |n| GpuBuffer::<f32>::new_device(ctx, n))?;
            dx.copy_from_host_at(x, 0)?;
            let dout = ensure_scratch_buf(sy, nd.0 as usize, |n| GpuBuffer::<f32>::new_device(ctx, n))?;
            let (mut pw, mut px, mut po) = (Q8WeightPtr(w.buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(dout.as_ptr()));
            let mut args: [*mut c_void; 5] = q8_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);
            let lc = LaunchConfig { grid, block, shared_mem: 0 };
            // SAFETY: Resident Q8_0 weight and reusable scratch buffers were validated above; stream syncs unconditionally.
            run_launch_then_sync(|| unsafe { stream.launch_kernel(m_q8, kname, &lc, &mut args) }, || stream.synchronize(), bad)?;
            let mut out = vec![0.0f32; nd.0 as usize];
            dout.copy_to_host_at(&mut out, 0)?;
            Ok(out)
        }, &mut self.telemetry.q8_matvec_gpu_steps, bad)
    }
    /// Execute 1..=3 block Q8_0 GEMVs sharing input `x` with 1 H2D upload and 1 stream sync.
    pub fn matvec_q8_multi_gpu(&mut self, il: usize, keys: &[&str], x: &[f32]) -> Result<Vec<Vec<f32>>, GpuError> {
        let blk = select_layer(&self.weights.blocks, il, None).map_err(bad)?;
        let mut ws = Vec::with_capacity(keys.len());
        for &k in keys { ws.push(blk.tensors.get(k).ok_or_else(|| bad(format!("missing {k}")))?); }
        let specs: Vec<(&[u64], bool, usize)> = ws.iter().map(|w| (w.dims.as_slice(), w.dtype == Qwen4WeightDtype::Q8_0, w.buf.len())).collect();
        let plans = plan_q8_matvec_multi(&specs, x.len()).map_err(bad)?;
        let [s0, s1, s2, s3, ..] = &mut self.f32_scratch;
        let dx = upload_scratch(&self.exec.context, s0, x)?;
        let mut douts = Vec::with_capacity(plans.len());
        for (slot, &(_, nd, _)) in [s1, s2, s3].into_iter().zip(&plans) { douts.push(alloc_scratch(&self.exec.context, slot, nd.0 as usize)?); }
        let (stream, m_q8) = (&mut self.exec.stream, &mut self.m_q8_gemv1);
        run_launch_then_sync(|| {
            for (i, &(mut kd, mut nd, grid)) in plans.iter().enumerate() {
                let (mut pw, mut px, mut po) = (Q8WeightPtr(ws[i].buf.as_ptr()), F32InputPtr(dx.as_ptr()), F32OutPtr(douts[i].as_ptr()));
                let mut args: [*mut c_void; 5] = q8_gemv1_kernel_args(&mut pw, &mut px, &mut po, &mut kd, &mut nd);
                let lc = LaunchConfig { grid, block: (128, 1, 1), shared_mem: 0 };
                // SAFETY: All resident Q8_0 weights and scratch buffers were validated above; stream syncs unconditionally.
                unsafe { stream.launch_kernel(m_q8, "qwen4_q8_0_gemv1_4warp", &lc, &mut args)?; }
            }
            Ok(())
        }, || stream.synchronize(), bad)?;
        let mut outs = Vec::with_capacity(plans.len());
        for (i, &(_, nd, _)) in plans.iter().enumerate() { let mut out = vec![0.0f32; nd.0 as usize]; douts[i].copy_to_host_at(&mut out, 0)?; outs.push(out); }
        self.telemetry.q8_matvec_gpu_steps += plans.len() as u64;
        Ok(outs)
    }
}

#[cfg(test)]
#[path = "qwen4_gpu_runner_tests.rs"]
mod tests;
