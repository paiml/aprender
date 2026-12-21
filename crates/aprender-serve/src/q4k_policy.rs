//! Pure Q4_K auto-detection policy (always compiled so default CI verifies every boundary).

/// Returns `true` when `Q4_K` auto-detection should select `HwDp4a` (`75 <= cc <= 99`, `cc != 87`, with DP4A).
///
/// Discrete DP4A GPUs (`sm_75..sm_9x`, e.g. RTX 4090 `sm_89`) use `HwDp4a` after `#9699`
/// fixed fused `dmin_hi` + `Q8_1` warp-shuffle UB; integrated Jetson Orin (`sm_87`),
/// Blackwell (`cc >= 100`, e.g. B100/B200 `sm_100`, GB10 `sm_121`), and pre-Turing (`cc < 75`
/// or `!has_dp4a`) stay on fp32 `Mwv` (preserves `FALSIFY-CPU-GPU-008`).
#[must_use]
pub const fn auto_q4k_uses_hw_dp4a(has_dp4a: bool, cc: u32) -> bool {
    has_dp4a && matches!(cc, 75..=99) && cc != 87
}

#[cfg(test)]
#[path = "q4k_policy_tests.rs"]
mod tests;
