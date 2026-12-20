//! CCG-1.3a1 (#8079): Live CUDA state & launcher for fused Qwen4 PLE gate-value (`qwen4_ple_gate_val`).
#[rustfmt::skip]
use {crate::{qwen4_gpu_plan::run_launch_then_sync, qwen4_ple_cuda_plan::{check_ple_conv1d_dims, check_ple_conv1d_lens, check_ple_gate_val_dims, check_ple_gate_val_lens, classify_cuda_init, ple_cuda_seq_needs_cpu_fallback}}, std::{ffi::c_void, sync::{Mutex, OnceLock}}, trueno_gpu::{driver::{device_count, CudaContext, CudaModule, CudaStream, GpuBuffer, LaunchConfig}, kernels::{Kernel, Qwen4PleDilatedConv1dKernel, Qwen4PleGateValKernel}, GpuError}};
/// Compiled CUDA state for Qwen4 Layer-1 PLE fused gate-value execution.
#[rustfmt::skip]
pub struct PleCudaState { c: u32, h: u32, gate_val: Qwen4PleGateValKernel, m_gate_val: CudaModule }
#[rustfmt::skip]
impl PleCudaState {
    /// Compile `qwen4_ple_gate_val` PTX for `c` HC streams of width `h`.
    pub fn new(ctx: &CudaContext, c: u32, h: u32) -> Result<Self, GpuError> {
        check_ple_gate_val_dims(c, h).map_err(GpuError::InvalidLaunchConfig)?;
        let gate_val = Qwen4PleGateValKernel::new(c, h);
        let m_gate_val = CudaModule::from_ptx(ctx, &gate_val.emit_ptx())?;
        Ok(Self { c, h, gate_val, m_gate_val })
    }
    /// Launch `qwen4_ple_gate_val` with unconditional sync.
    pub fn run_gate_val(&mut self, stream: &CudaStream, key: &GpuBuffer<f32>, qry: &GpuBuffer<f32>, val: &GpuBuffer<f32>, gv_out: &mut GpuBuffer<f32>, seq: u32) -> Result<(), GpuError> {
        check_ple_gate_val_lens(key.len(), qry.len(), val.len(), gv_out.len(), self.c, self.h, seq).map_err(GpuError::InvalidLaunchConfig)?;
        let cfg = LaunchConfig { grid: self.gate_val.grid_for(seq), block: self.gate_val.block(), shared_mem: self.gate_val.shared_mem_bytes() };
        let (mut pk, mut pq, mut pv, mut po, mut s) = (key.as_ptr(), qry.as_ptr(), val.as_ptr(), gv_out.as_ptr(), seq);
        let mut args: [*mut c_void; 5] = [(&raw mut pk).cast(), (&raw mut pq).cast(), (&raw mut pv).cast(), (&raw mut po).cast(), (&raw mut s).cast()];
        let (name, m) = (self.gate_val.name(), &mut self.m_gate_val);
        run_launch_then_sync(|| unsafe { stream.launch_kernel(m, name, &cfg, &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
    }
}
/// Predicate classifying `GpuError::CudaNotAvailable` as CPU-fallback eligible.
#[rustfmt::skip]
pub(crate) fn is_cuda_unavailable(e: &GpuError) -> bool { matches!(e, GpuError::CudaNotAvailable(_)) }
/// Live entrypoint called by `PleGgufState::step` under `--features cuda`.
/// Returns `Ok(None)` ONLY for `seq > 65535` (CPU fallback), 0 devices, or `CudaNotAvailable`; runtime CUDA errors propagate as `Err`.
#[rustfmt::skip]
pub(crate) fn try_gate_val_cuda(key: &[f32], qry: &[f32], val: &[f32], c: usize, h: usize, seq: usize) -> Result<Option<Vec<f32>>, String> {
    if ple_cuda_seq_needs_cpu_fallback(seq) { return Ok(None); }
    let (c_u32, h_u32, seq_u32) = (u32::try_from(c).map_err(|_| "PLE c overflow")?, u32::try_from(h).map_err(|_| "PLE h overflow")?, u32::try_from(seq).map_err(|_| "PLE seq overflow")?);
    let ch_need = seq.checked_mul(c).and_then(|v| v.checked_mul(h)).ok_or("PLE ch_need overflow")?;
    check_ple_gate_val_lens(key.len(), qry.len(), val.len(), ch_need, c_u32, h_u32, seq_u32)?;
    static CACHE: OnceLock<Mutex<Option<(CudaContext, CudaStream, PleCudaState)>>> = OnceLock::new();
    let mut guard = CACHE.get_or_init(|| Mutex::new(None)).lock().map_err(|e| format!("PLE CUDA cache lock: {e}"))?;
    if !matches!(guard.as_ref(), Some((_, _, st)) if st.c == c_u32 && st.h == h_u32) {
        let Some(ctx) = classify_cuda_init(device_count(), is_cuda_unavailable, || CudaContext::new(0))? else { return Ok(None); };
        let stream = CudaStream::new(&ctx).map_err(|e| format!("PLE CUDA stream: {e}"))?;
        let st = PleCudaState::new(&ctx, c_u32, h_u32).map_err(|e| format!("PLE CUDA compile: {e}"))?;
        *guard = Some((ctx, stream, st));
    }
    let (ctx, stream, st) = guard.as_mut().ok_or("PLE CUDA state missing")?;
    let (dk, dq, dv) = (GpuBuffer::from_host(ctx, key).map_err(|e| format!("PLE key H2D: {e}"))?, GpuBuffer::from_host(ctx, qry).map_err(|e| format!("PLE qry H2D: {e}"))?, GpuBuffer::from_host(ctx, val).map_err(|e| format!("PLE val H2D: {e}"))?);
    let mut dgv = GpuBuffer::from_host(ctx, &vec![0.0f32; ch_need]).map_err(|e| format!("PLE gv alloc: {e}"))?;
    st.run_gate_val(stream, &dk, &dq, &dv, &mut dgv, seq_u32).map_err(|e| format!("PLE gate_val launch: {e}"))?;
    let mut out = vec![0.0f32; ch_need];
    dgv.copy_to_host(&mut out).map_err(|e| format!("PLE gv D2H: {e}"))?;
    Ok(Some(out))
}
/// Compiled CUDA state for Qwen4 Layer-1 PLE fused dilated causal conv1d + SiLU + residual.
#[rustfmt::skip]
pub struct PleConv1dCudaState { ch: u32, k: u32, dil: u32, conv1d: Qwen4PleDilatedConv1dKernel, m_conv1d: CudaModule }
#[rustfmt::skip]
impl PleConv1dCudaState {
    /// Compile `qwen4_ple_dilated_conv1d` PTX for `(ch, k, dil)`.
    pub fn new(ctx: &CudaContext, ch: u32, k: u32, dil: u32) -> Result<Self, GpuError> {
        check_ple_conv1d_dims(ch, k, dil).map_err(GpuError::InvalidLaunchConfig)?;
        let conv1d = Qwen4PleDilatedConv1dKernel::new(ch, k, dil);
        let m_conv1d = CudaModule::from_ptx(ctx, &conv1d.emit_ptx())?;
        Ok(Self { ch, k, dil, conv1d, m_conv1d })
    }
    /// Launch `qwen4_ple_dilated_conv1d` with unconditional sync.
    pub fn run_dilated_conv1d(&mut self, stream: &CudaStream, ext: &GpuBuffer<f32>, cw: &GpuBuffer<f32>, hid: &GpuBuffer<f32>, gv: &GpuBuffer<f32>, out: &mut GpuBuffer<f32>, seq: u32) -> Result<(), GpuError> {
        check_ple_conv1d_lens(ext.len(), cw.len(), hid.len(), gv.len(), out.len(), self.ch, self.k, self.dil, seq).map_err(GpuError::InvalidLaunchConfig)?;
        let cfg = LaunchConfig { grid: self.conv1d.grid_for(seq), block: self.conv1d.block(), shared_mem: 0 };
        let (mut pe, mut pw, mut ph, mut pg, mut po, mut s) = (ext.as_ptr(), cw.as_ptr(), hid.as_ptr(), gv.as_ptr(), out.as_ptr(), seq);
        let mut args: [*mut c_void; 6] = [(&raw mut pe).cast(), (&raw mut pw).cast(), (&raw mut ph).cast(), (&raw mut pg).cast(), (&raw mut po).cast(), (&raw mut s).cast()];
        let (name, m) = (self.conv1d.name(), &mut self.m_conv1d);
        run_launch_then_sync(|| unsafe { stream.launch_kernel(m, name, &cfg, &mut args) }, || stream.synchronize(), GpuError::InvalidLaunchConfig)
    }
}
/// Live entrypoint called by `PleGgufState::step` under `--features cuda`.
/// Returns `Ok(None)` ONLY when `seq > 65535` (exceeds CUDA gridDim.y -> CPU fallback),
/// 0 devices, or `CudaNotAvailable`; all other runtime CUDA errors propagate as `Err`.
#[rustfmt::skip]
pub(crate) fn try_dilated_conv1d_cuda(ext: &[f32], cw: &[f32], hid: &[f32], gv: &[f32], ch: usize, k: usize, dil: usize, seq: usize) -> Result<Option<Vec<f32>>, String> {
    if ple_cuda_seq_needs_cpu_fallback(seq) { return Ok(None); }
    let (ch_u32, k_u32, dil_u32, seq_u32) = (u32::try_from(ch).map_err(|_| "PLE ch overflow")?, u32::try_from(k).map_err(|_| "PLE k overflow")?, u32::try_from(dil).map_err(|_| "PLE dil overflow")?, u32::try_from(seq).map_err(|_| "PLE seq overflow")?);
    let out_need = seq.checked_mul(ch).ok_or("PLE out_need overflow")?;
    check_ple_conv1d_lens(ext.len(), cw.len(), hid.len(), gv.len(), out_need, ch_u32, k_u32, dil_u32, seq_u32)?;
    static CACHE: OnceLock<Mutex<Option<(CudaContext, CudaStream, PleConv1dCudaState)>>> = OnceLock::new();
    let mut guard = CACHE.get_or_init(|| Mutex::new(None)).lock().map_err(|e| format!("PLE conv1d cache lock: {e}"))?;
    if !matches!(guard.as_ref(), Some((_, _, st)) if st.ch == ch_u32 && st.k == k_u32 && st.dil == dil_u32) {
        let Some(ctx) = classify_cuda_init(device_count(), is_cuda_unavailable, || CudaContext::new(0))? else { return Ok(None); };
        let stream = CudaStream::new(&ctx).map_err(|e| format!("PLE conv1d stream: {e}"))?;
        let st = PleConv1dCudaState::new(&ctx, ch_u32, k_u32, dil_u32).map_err(|e| format!("PLE conv1d compile: {e}"))?;
        *guard = Some((ctx, stream, st));
    }
    let (ctx, stream, st) = guard.as_mut().ok_or("PLE conv1d state missing")?;
    let (de, dw, dh, dg) = (GpuBuffer::from_host(ctx, ext).map_err(|e| format!("PLE ext H2D: {e}"))?, GpuBuffer::from_host(ctx, cw).map_err(|e| format!("PLE cw H2D: {e}"))?, GpuBuffer::from_host(ctx, hid).map_err(|e| format!("PLE hid H2D: {e}"))?, GpuBuffer::from_host(ctx, gv).map_err(|e| format!("PLE gv H2D: {e}"))?);
    let mut dout = GpuBuffer::from_host(ctx, &vec![0.0f32; out_need]).map_err(|e| format!("PLE out alloc: {e}"))?;
    st.run_dilated_conv1d(stream, &de, &dw, &dh, &dg, &mut dout, seq_u32).map_err(|e| format!("PLE conv1d launch: {e}"))?;
    let mut out = vec![0.0f32; out_need];
    dout.copy_to_host(&mut out).map_err(|e| format!("PLE out D2H: {e}"))?;
    Ok(Some(out))
}
#[cfg(test)]
#[path = "qwen4_ple_cuda_tests.rs"]
mod tests;
