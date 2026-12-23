//! Anti-hack RLVR verifier core (Gates 1 & 2: safety, shape bounds, oracle-first parity) (APR-LEARN-001).
use crate::online::learn_policy::KernelAction;
pub const MAX_SHAPE_ELEMS: usize = 16_777_216;
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateFailure {
    SafetyBounds,
    NonFiniteOutput,
    ParityMismatch,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseReason {
    InvalidContext,
    OracleDegenerate,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VerifyVerdict {
    Rejected(GateFailure),
    Inconclusive(NoiseReason),
}
pub fn checked_shape_lens(shape: (u32, u32, u32)) -> Option<(usize, usize, usize)> {
    let (m, k, n) = (u64::from(shape.0), u64::from(shape.1), u64::from(shape.2));
    let (mk, kn, mn) = (m * k, k * n, m * n);
    let cap = MAX_SHAPE_ELEMS as u64;
    (m > 0 && k > 0 && n > 0 && mk.max(kn).max(mn) <= cap).then_some((
        mk as usize,
        kn as usize,
        mn as usize,
    ))
}
pub fn check_safety(a: KernelAction) -> std::result::Result<(), GateFailure> {
    let ok = (1..=16).contains(&a.num_warps)
        && (16..=256).contains(&a.tile_size)
        && a.tile_size.is_power_of_two()
        && u32::from(a.num_warps) * u32::from(a.tile_size) * 16 <= 49_152;
    ok.then_some(()).ok_or(GateFailure::SafetyBounds)
}
/// Validates shape & oracle (finite + RMS >= max(1e-2, 100*atol)), then candidate L_inf & L2 parity.
pub fn check_parity(
    shape: (u32, u32, u32),
    cand: &[f32],
    oracle: &[f32],
) -> std::result::Result<(), VerifyVerdict> {
    use GateFailure::{NonFiniteOutput, ParityMismatch};
    use NoiseReason::{InvalidContext, OracleDegenerate};
    use VerifyVerdict::{Inconclusive, Rejected};
    let Some((_, _, len)) = checked_shape_lens(shape) else {
        return Err(Inconclusive(InvalidContext));
    };
    let atol = 1e-4 * f64::from(shape.1).sqrt();
    let floor = (100.0 * atol).max(1e-2);
    let ng: f64 = oracle.iter().map(|&g| f64::from(g).powi(2)).sum();
    if oracle.len() != len
        || oracle.iter().any(|g| !g.is_finite())
        || ng / (len as f64) < floor * floor
    {
        return Err(Inconclusive(OracleDegenerate));
    }
    if cand.len() != len {
        return Err(Rejected(ParityMismatch));
    }
    let mut err_sq = 0.0f64;
    for (&c, &g) in cand.iter().zip(oracle) {
        if !c.is_finite() {
            return Err(Rejected(NonFiniteOutput));
        }
        let d = f64::from(c) - f64::from(g);
        if d.abs() > atol + 1e-4 * f64::from(g).abs() {
            return Err(Rejected(ParityMismatch));
        }
        err_sq += d * d;
    }
    (err_sq <= 1e-6 * ng)
        .then_some(())
        .ok_or(Rejected(ParityMismatch))
}
#[cfg(test)]
#[path = "rlvr_verifier_tests.rs"]
mod tests;
