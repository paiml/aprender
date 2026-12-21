//! Pure launch-geometry planner for `MultiWarpQ5KGemvKernel` (compiled in default CI).
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
#[rustfmt::skip]
pub(crate) fn plan_mwv_q5k_launch(k: u32, n: u32, mwv_warps: u32) -> (u32, [u64; 3], u32) {
    let w = mwv_warps.clamp(1, 32);
    (w, [u64::from(k), u64::from(n), u64::from(w)], w * 32)
}
#[cfg(test)]
#[path = "mwv_q5k_launch_tests.rs"]
mod tests;
