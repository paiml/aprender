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

/// Minimum compute capability requiring the GH-559 post-layer `stream.synchronize()`
/// workaround (datacenter Blackwell `sm_100`/`sm_101`/`sm_103` and consumer Blackwell
/// `sm_120`/`sm_121`). Pre-Blackwell GPUs (Ampere `sm_80`/`sm_86`, Ada `sm_89`,
/// Hopper `sm_90`) enforce same-stream ordering without stalling 28×/token.
pub(crate) const BLACKWELL_MIN_CC: u32 = 100;

/// Returns true iff `detected_cc` requires the GH-559 post-layer stream sync.
///
/// Fails closed: `None` (unreadable compute capability) ALWAYS keeps the sync.
#[inline]
#[must_use]
pub(crate) const fn needs_post_layer_stream_sync(detected_cc: Option<u32>) -> bool {
    match detected_cc {
        Some(cc) => cc >= BLACKWELL_MIN_CC,
        None => true,
    }
}

/// Run `sync_fn` on Blackwell (`Some(cc)` with `cc >= 100`) or when CC is unreadable (`None`),
/// avoiding 28×/token CPU-GPU stalls on pre-Blackwell GPUs (`sm_80`..`sm_90`).
#[inline]
pub(crate) fn run_post_layer_stream_sync<E>(
    detected_cc: Option<u32>,
    sync_fn: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    if needs_post_layer_stream_sync(detected_cc) {
        sync_fn()?;
    }
    Ok(())
}

#[cfg(test)]
#[path = "ffn_brick_profile_tests.rs"]
mod tests;
