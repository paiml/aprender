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
pub fn check_ple_gate_val_lens(
    key_len: usize, qry_len: usize, val_len: usize, gv_len: usize, c: u32, h: u32, seq: u32,
) -> Result<(), String> {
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

/// Classify `device_count()` + `CudaContext::new(0)`: `Ok(None)` ONLY for 0 devices or
/// `CudaNotAvailable` (`is_no_driver`); all other driver/init/OOM errors propagate as `Err`.
#[rustfmt::skip]
pub fn classify_cuda_init<T, E: std::fmt::Display>(count_res: Result<usize, E>, is_no_driver: impl FnOnce(&E) -> bool, init: impl FnOnce() -> Result<T, E>) -> Result<Option<T>, String> {
    match count_res {
        Ok(0) => Ok(None),
        Err(e) if is_no_driver(&e) => Ok(None),
        Err(e) => Err(format!("PLE CUDA device_count: {e}")),
        Ok(_) => init().map(Some).map_err(|e| format!("PLE CUDA context: {e}")),
    }
}

#[cfg(test)]
#[path = "qwen4_ple_cuda_plan_tests.rs"]
mod tests;
