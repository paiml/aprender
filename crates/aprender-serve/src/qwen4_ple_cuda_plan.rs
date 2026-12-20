//! CCG-1.3a1 (#8079): Pure-CPU dimension & buffer-length validators for `PleCudaState`.
/// Validate `(c, h)` dimensions against `Qwen4PleGateValKernel::new` invariants.
#[rustfmt::skip]
pub fn check_ple_gate_val_dims(c: u32, h: u32) -> Result<(), String> {
    if c == 0 || h == 0 { return Err("PLE gate-val c and h must be > 0".to_string()); }
    if c > 0x7FFF_FFFF { return Err(format!("PLE gate-val c={c} exceeds CUDA gridDim.x limit")); }
    if h > u32::MAX - 255 { return Err(format!("PLE gate-val h={h} exceeds stride-256 loop bound")); }
    if c.checked_mul(h).is_none() { return Err(format!("PLE gate-val c*h overflow ({c}*{h})")); }
    Ok(())
}
/// Validate `run_gate_val` buffer lengths and `seq` bounds (`1..=65535`).
#[rustfmt::skip]
pub fn check_ple_gate_val_lens(key_len: usize, qry_len: usize, val_len: usize, gv_len: usize, c: u32, h: u32, seq: u32) -> Result<(), String> {
    check_ple_gate_val_dims(c, h)?;
    if seq == 0 || seq > 65_535 { return Err(format!("PLE gate-val seq={seq} must be in 1..=65535")); }
    let val_need = (seq as usize).checked_mul(h as usize).ok_or_else(|| "PLE val_need overflow".to_string())?;
    let ch_need = val_need.checked_mul(c as usize).ok_or_else(|| "PLE ch_need overflow".to_string())?;
    if key_len != ch_need { return Err(format!("PLE key_len={key_len} != expected {ch_need}")); }
    if qry_len != ch_need { return Err(format!("PLE qry_len={qry_len} != expected {ch_need}")); }
    if gv_len != ch_need { return Err(format!("PLE gv_len={gv_len} != expected {ch_need}")); }
    if val_len != val_need { return Err(format!("PLE val_len={val_len} != expected {val_need}")); }
    Ok(())
}
/// Classify `device_count()` + `CudaContext::new(0)`: `Ok(None)` ONLY for 0 devices or `CudaNotAvailable`.
#[rustfmt::skip]
pub fn classify_cuda_init<T, E: std::fmt::Display>(count_res: Result<usize, E>, is_no_driver: impl FnOnce(&E) -> bool, init: impl FnOnce() -> Result<T, E>) -> Result<Option<T>, String> {
    match count_res {
        Ok(0) => Ok(None),
        Err(e) if is_no_driver(&e) => Ok(None),
        Err(e) => Err(format!("PLE CUDA device_count: {e}")),
        Ok(_) => init().map(Some).map_err(|e| format!("PLE CUDA context: {e}")),
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct PleConv1dDims { pub(crate) ch: u32, pub(crate) k: u32, pub(crate) dil: u32 }
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[rustfmt::skip]
pub(crate) struct PleConv1dPlan { pub(crate) dims: PleConv1dDims, pub(crate) seq: u32, pub(crate) out_need: usize }
/// Validate `(ch, k, dil)` dimensions against `Qwen4PleDilatedConv1dKernel::new` invariants.
#[rustfmt::skip]
pub(crate) fn check_ple_conv1d_dims(d: PleConv1dDims) -> Result<(), String> {
    if d.ch == 0 || d.k == 0 || d.dil == 0 { return Err("PLE conv1d ch, k, dil must be > 0".to_string()); }
    if d.ch.checked_mul(d.k).is_none() { return Err(format!("PLE conv1d ch*k overflow ({}*{})", d.ch, d.k)); }
    if (d.k - 1).checked_mul(d.dil).is_none() { return Err(format!("PLE conv1d (k-1)*dil overflow ({}*{})", d.k, d.dil)); }
    Ok(())
}
/// Validate `run_dilated_conv1d` buffer lengths and `seq` bounds (`1..=65535`).
#[rustfmt::skip]
pub(crate) fn check_ple_conv1d_lens(ext_len: usize, cw_len: usize, hid_len: usize, gv_len: usize, out_len: usize, d: PleConv1dDims, seq: u32) -> Result<(), String> {
    check_ple_conv1d_dims(d)?;
    if seq == 0 || seq > 65_535 { return Err(format!("PLE conv1d seq={seq} must be in 1..=65535")); }
    let hist = ((d.k - 1) as usize).checked_mul(d.dil as usize).ok_or("PLE conv1d hist overflow")?;
    let ext_need = hist.checked_add(seq as usize).and_then(|r| r.checked_mul(d.ch as usize)).ok_or("PLE conv1d ext_need overflow")?;
    let cw_need = (d.ch as usize).checked_mul(d.k as usize).ok_or("PLE conv1d cw_need overflow")?;
    let out_need = (seq as usize).checked_mul(d.ch as usize).ok_or("PLE conv1d out_need overflow")?;
    if ext_len != ext_need { return Err(format!("PLE ext_len={ext_len} != expected {ext_need}")); }
    if cw_len != cw_need { return Err(format!("PLE conv_w_len={cw_len} != expected {cw_need}")); }
    if hid_len != out_need { return Err(format!("PLE hid_len={hid_len} != expected {out_need}")); }
    if gv_len != out_need { return Err(format!("PLE gv_len={gv_len} != expected {out_need}")); }
    if out_len != out_need { return Err(format!("PLE out_len={out_len} != expected {out_need}")); }
    Ok(())
}
/// Returns `true` when `seq == 0` or `seq > 65535` (outside CUDA `gridDim.y`), requiring CPU fallback.
#[rustfmt::skip]
#[must_use] pub const fn ple_cuda_seq_needs_cpu_fallback(seq: usize) -> bool { seq == 0 || seq > 65_535 }
#[rustfmt::skip]
pub(crate) struct PleConv1dHostInputs<'a> { pub(crate) ext: &'a [f32], pub(crate) conv_w: &'a [f32], pub(crate) hid: &'a [f32], pub(crate) gv: &'a [f32], pub(crate) ch: usize, pub(crate) k: usize, pub(crate) dil: usize, pub(crate) seq: usize }
/// Default-compiled validator/unpacker for `PleConv1dHostInputs`: returns `Ok(None)` for `seq == 0 || seq > 65535`.
#[rustfmt::skip]
pub(crate) fn prepare_ple_conv1d_cuda(inp: &PleConv1dHostInputs<'_>) -> Result<Option<PleConv1dPlan>, String> {
    if ple_cuda_seq_needs_cpu_fallback(inp.seq) { return Ok(None); }
    let dims = PleConv1dDims { ch: u32::try_from(inp.ch).map_err(|_| "PLE ch overflow")?, k: u32::try_from(inp.k).map_err(|_| "PLE k overflow")?, dil: u32::try_from(inp.dil).map_err(|_| "PLE dil overflow")? };
    let seq = u32::try_from(inp.seq).map_err(|_| "PLE seq overflow")?;
    let out_need = inp.seq.checked_mul(inp.ch).ok_or("PLE out_need overflow")?;
    check_ple_conv1d_lens(inp.ext.len(), inp.conv_w.len(), inp.hid.len(), inp.gv.len(), out_need, dims, seq)?;
    Ok(Some(PleConv1dPlan { dims, seq, out_need }))
}
/// Named launch arguments for `qwen4_ple_dilated_conv1d` in exact PTX parameter order.
#[rustfmt::skip]
pub(crate) struct PleConv1dLaunchArgs { pub(crate) ext: u64, pub(crate) conv_w: u64, pub(crate) hid: u64, pub(crate) gv: u64, pub(crate) out: u64, pub(crate) seq: u32 }
#[rustfmt::skip]
impl PleConv1dLaunchArgs {
    /// Pack pointers in exact PTX `.entry qwen4_ple_dilated_conv1d` parameter order.
    pub(crate) fn as_ptx_args(&mut self) -> [*mut std::ffi::c_void; 6] { [(&raw mut self.ext).cast(), (&raw mut self.conv_w).cast(), (&raw mut self.hid).cast(), (&raw mut self.gv).cast(), (&raw mut self.out).cast(), (&raw mut self.seq).cast()] }
}
/// Default-compiled orchestrator for PLE dilated conv1d H2D + PTX arg packing + launch + D2H.
#[rustfmt::skip]
pub(crate) fn run_ple_conv1d_with_ops<B>(
    inp: &PleConv1dHostInputs<'_>, out_need: usize, seq: u32,
    mut h2d: impl FnMut(&'static str, &[f32]) -> Result<B, String>, mut alloc_out: impl FnMut(usize) -> Result<B, String>,
    ptr_of: impl Fn(&B) -> u64, mut launch: impl FnMut(&mut [*mut std::ffi::c_void; 6]) -> Result<(), String>, mut d2h: impl FnMut(&B, &mut [f32]) -> Result<(), String>,
) -> Result<Vec<f32>, String> {
    let (de, dw, dh, dg, dout) = (h2d("ext", inp.ext)?, h2d("cw", inp.conv_w)?, h2d("hid", inp.hid)?, h2d("gv", inp.gv)?, alloc_out(out_need)?);
    let mut args = PleConv1dLaunchArgs { ext: ptr_of(&de), conv_w: ptr_of(&dw), hid: ptr_of(&dh), gv: ptr_of(&dg), out: ptr_of(&dout), seq };
    launch(&mut args.as_ptx_args())?;
    let mut out = vec![0.0f32; out_need]; d2h(&dout, &mut out)?; Ok(out)
}
#[cfg(test)]
#[path = "qwen4_ple_cuda_plan_tests.rs"]
mod tests;
