//! BrickProfiler attribution helpers for the FFN decode hot path (Refs #9388).
use trueno::{BrickId, BrickIdTimer};

/// Brick attributed to the fused `gate + up + SwiGLU` DP4A Q4K kernel.
pub(crate) const FUSED_GATE_UP_SWIGLU_BRICK: BrickId = BrickId::GateProjection;
/// Brick attributed to separate `gate + up` projections.
pub(crate) const SEPARATE_GATE_UP_BRICK: BrickId = BrickId::GateProjection;
/// Brick attributed to the separate SwiGLU activation kernel.
pub(crate) const SEPARATE_SWIGLU_BRICK: BrickId = BrickId::Activation;

/// Execute a single FFN stage with `BrickProfiler` start/stop attribution.
///
/// Only stops the timer after `op` returns `Ok(())` so failed kernel launches
/// never record bogus timing samples.
#[inline]
pub(crate) fn run_profiled_brick<C, E>(
    ctx: &mut C,
    profiling: bool,
    brick_id: BrickId,
    elements: u64,
    start: impl FnOnce(&mut C, BrickId) -> Option<BrickIdTimer>,
    stop: impl FnOnce(&mut C, Option<BrickIdTimer>, u64),
    op: impl FnOnce(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    let timer = if profiling {
        start(ctx, brick_id)
    } else {
        None
    };
    op(ctx)?;
    if profiling {
        stop(ctx, timer, elements);
    }
    Ok(())
}

/// Dispatch the FFN `gate + up + SwiGLU` stage (fused or separate) with real
/// `BrickProfiler` attribution on both branches.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_ffn_gate_up_swiglu_profiled<C, E>(
    ctx: &mut C,
    use_fused: bool,
    profiling: bool,
    start: impl Fn(&mut C, BrickId) -> Option<BrickIdTimer>,
    stop: impl Fn(&mut C, Option<BrickIdTimer>, u64),
    run_fused: impl FnOnce(&mut C) -> Result<(), E>,
    run_separate_gate_up: impl FnOnce(&mut C) -> Result<(), E>,
    run_separate_swiglu: impl FnOnce(&mut C) -> Result<(), E>,
) -> Result<(), E> {
    if use_fused {
        run_profiled_brick(
            ctx,
            profiling,
            FUSED_GATE_UP_SWIGLU_BRICK,
            1,
            &start,
            &stop,
            run_fused,
        )
    } else {
        run_profiled_brick(
            ctx,
            profiling,
            SEPARATE_GATE_UP_BRICK,
            1,
            &start,
            &stop,
            run_separate_gate_up,
        )?;
        run_profiled_brick(
            ctx,
            profiling,
            SEPARATE_SWIGLU_BRICK,
            1,
            &start,
            &stop,
            run_separate_swiglu,
        )
    }
}

#[cfg(test)]
#[path = "ffn_brick_profile_tests.rs"]
mod tests;
