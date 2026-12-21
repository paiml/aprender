//! Pure launch-geometry planner for `MultiWarpQ5KGemvKernel` (compiled in default CI).
/// Returns `(clamped_warps, cache_key_dims, block_x)` with warps clamped to `1..=32`.
#[rustfmt::skip]
pub fn plan_mwv_q5k_launch(k: u32, n: u32, mwv_warps: u32) -> (u32, [u64; 3], u32) {
    let w = mwv_warps.clamp(1, 32);
    (w, [u64::from(k), u64::from(n), u64::from(w)], w * 32)
}
#[cfg(test)]
#[path = "mwv_q5k_launch_tests.rs"]
mod tests;
