//! Typed launch plan and manual CUDA-graph recording helper for
//! `BatchedFusedResidualRmsNormKernel` (Refs #9388).

/// Device pointer to the residual input tensor `[M x hidden_size]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidualInPtr(pub u64);
/// Device pointer to the addend input tensor `[M x hidden_size]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AddInPtr(pub u64);
/// Device pointer to the summed residual output `[M x hidden_size]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResidualOutPtr(pub u64);
/// Device pointer to the RMS-normalized output `[M x hidden_size]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NormedOutPtr(pub u64);
/// Device pointer to the RMSNorm gamma weight vector `[hidden_size]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GammaPtr(pub u64);

/// Validated launch geometry and ordered kernel arguments for
/// `batched_fused_residual_rmsnorm`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusedResidualRmsNormLaunchPlan {
    /// Grid dimensions `(1, batch_size, 1)`.
    pub grid: (u32, u32, u32),
    /// Block dimensions `(256, 1, 1)`.
    pub block: (u32, u32, u32),
    /// Ordered device pointer arguments matching PTX parameter declaration order:
    /// `[residual_ptr, input_ptr, residual_out_ptr, normed_out_ptr, gamma_ptr]`.
    pub arg_data: [u64; 5],
}

/// Validate dimensions, `gamma_len >= hidden_size`, and non-null device pointers and produce a launch plan.
#[allow(clippy::too_many_arguments)]
pub fn plan_batched_fused_residual_rmsnorm(
    residual_in: ResidualInPtr,
    add_in: AddInPtr,
    residual_out: ResidualOutPtr,
    normed_out: NormedOutPtr,
    gamma: GammaPtr,
    gamma_len: usize,
    hidden_size: u32,
    batch_size: u32,
) -> Result<FusedResidualRmsNormLaunchPlan, &'static str> {
    if hidden_size == 0 || batch_size == 0 {
        return Err("batched_fused_residual_rmsnorm requires hidden_size > 0 and batch_size > 0");
    }
    if gamma_len < hidden_size as usize {
        return Err("batched_fused_residual_rmsnorm requires gamma_len >= hidden_size");
    }
    let arg_data = [
        residual_in.0,
        add_in.0,
        residual_out.0,
        normed_out.0,
        gamma.0,
    ];
    if arg_data.contains(&0) {
        return Err("batched_fused_residual_rmsnorm requires non-null device pointers");
    }
    Ok(FusedResidualRmsNormLaunchPlan {
        grid: (1, batch_size, 1),
        block: (256, 1, 1),
        arg_data,
    })
}

/// Build the 5-element CUDA `cuLaunchKernel` pointer array in exact `arg_data` index order
/// (`0..5`), eliminating manual index lists at the CUDA call site.
#[inline]
pub fn as_kernel_arg_ptrs(args: &mut [u64; 5]) -> [*mut std::ffi::c_void; 5] {
    args.each_mut()
        .map(|slot| std::ptr::from_mut(slot).cast::<std::ffi::c_void>())
}

/// Invoke `record` iff manual CUDA graph recording is active.
#[inline]
pub fn maybe_record_launch<E>(
    graph_recording: bool,
    record: impl FnOnce() -> Result<(), E>,
) -> Result<(), E> {
    if graph_recording {
        record()?;
    }
    Ok(())
}

/// Minimum CUDA compute capability (Ampere `sm_80`) eligible for fused
/// `Residual1 + pre-FFN RmsNorm` workspace decode.
pub(crate) const AMPERE_MIN_CC: u32 = 80;

/// Returns `true` when single-token workspace decode may fuse `Residual1` +
/// pre-FFN `RmsNorm` into `BatchedFusedResidualRmsNormKernel` (256-thread
/// 8-warp kernel). Admits Ampere/Ada/Hopper (`80..100`) and fails closed to
/// the separate path when `CORRECTNESS_MODE`, `CPU_RMSNORM`, unknown compute
/// capability (`None`), pre-Ampere (`cc < 80`), or Blackwell (`cc >= 100`,
/// GH-559) is active.
#[must_use]
pub const fn use_fused_residual_rmsnorm_decode(
    detected_cc: Option<u32>,
    correctness_mode: bool,
    cpu_rmsnorm: bool,
) -> bool {
    if correctness_mode || cpu_rmsnorm {
        return false;
    }
    matches!(
        detected_cc,
        Some(cc) if cc >= AMPERE_MIN_CC && cc < crate::ffn_brick_profile::BLACKWELL_MIN_CC
    )
}

/// Dispatches Phase 5 (`Residual1` + optional fused pre-FFN `RmsNorm`) with
/// `BrickProfiler` attribution so both fused and separate branches are
/// behaviorally verified in default CI without CUDA hardware.
#[allow(clippy::too_many_arguments)]
pub fn run_residual_ffn_norm_phase<Ctx, TId, TNamed, E>(
    ctx: &mut Ctx,
    fused: bool,
    profiling: bool,
    start_brick: impl FnOnce(&mut Ctx, trueno::BrickId) -> Option<TId>,
    stop_brick: impl FnOnce(&mut Ctx, Option<TId>, u64),
    start_named: impl FnOnce(&mut Ctx, &'static str) -> Option<TNamed>,
    stop_named: impl FnOnce(&mut Ctx, Option<TNamed>, u64),
    fused_op: impl FnOnce(&mut Ctx) -> Result<(), E>,
    separate_res1: impl FnOnce(&mut Ctx) -> Result<(), E>,
) -> Result<(), E> {
    if fused {
        let timer = if profiling {
            start_brick(ctx, trueno::BrickId::RmsNorm)
        } else {
            None
        };
        fused_op(ctx)?;
        if profiling {
            stop_brick(ctx, timer, 1);
        }
    } else {
        let timer = if profiling {
            start_named(ctx, "Residual1")
        } else {
            None
        };
        separate_res1(ctx)?;
        if profiling {
            stop_named(ctx, timer, 1);
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "fused_residual_rmsnorm_plan_tests.rs"]
mod tests;
