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

/// Returns `true` for Ampere/Ada/Hopper (`80..100`) when neither
/// `CORRECTNESS_MODE` nor `CPU_RMSNORM` is set; fails closed otherwise.
#[must_use]
pub const fn use_fused_residual_rmsnorm_decode(
    detected_cc: Option<u32>,
    correctness_mode: bool,
    cpu_rmsnorm: bool,
) -> bool {
    if correctness_mode || cpu_rmsnorm {
        return false;
    }
    matches!(detected_cc, Some(cc) if cc >= AMPERE_MIN_CC && cc < crate::ffn_brick_profile::BLACKWELL_MIN_CC)
}

/// Evaluates the workspace decode fusion gate from raw env-var strings (`Some("1")`).
#[must_use]
pub fn should_fuse_res1_ffn_norm_from_env(
    detected_cc: Option<u32>,
    correctness_env: Option<&str>,
    cpu_rmsnorm_env: Option<&str>,
) -> bool {
    use_fused_residual_rmsnorm_decode(
        detected_cc,
        correctness_env == Some("1"),
        cpu_rmsnorm_env == Some("1"),
    )
}

/// Backend hooks for Phase 5 (`Residual1`) + Phase 6 (pre-FFN `RmsNorm`).
pub(crate) trait Res1FfnNormOps {
    type BrickTimer;
    type NamedTimer;
    type Error;
    fn dump_attention_and_attn_out(&mut self);
    fn dump_post_attn_residual(&mut self);
    fn dump_ffn_norm(&mut self);
    fn debug_check_residual1(&mut self) -> Result<(), Self::Error>;
    fn start_rmsnorm_brick(&mut self) -> Option<Self::BrickTimer>;
    fn stop_rmsnorm_brick(&mut self, timer: Option<Self::BrickTimer>);
    fn start_residual1_timer(&mut self) -> Option<Self::NamedTimer>;
    fn stop_residual1_timer(&mut self, timer: Option<Self::NamedTimer>);
    fn fused_res1_rmsnorm(&mut self) -> Result<(), Self::Error>;
    fn separate_res1(&mut self) -> Result<(), Self::Error>;
    fn separate_ffn_norm(&mut self) -> Result<(), Self::Error>;
}

fn execute_res1_ffn_norm_fused<O: Res1FfnNormOps>(
    ops: &mut O,
    profiling: bool,
    check_debug: bool,
) -> Result<(), O::Error> {
    let t = profiling.then(|| ops.start_rmsnorm_brick()).flatten();
    ops.fused_res1_rmsnorm()?;
    if profiling {
        ops.stop_rmsnorm_brick(t);
    }
    if check_debug {
        ops.debug_check_residual1()?;
    }
    ops.dump_post_attn_residual();
    ops.dump_ffn_norm();
    Ok(())
}

fn execute_res1_ffn_norm_separate<O: Res1FfnNormOps>(
    ops: &mut O,
    profiling: bool,
    check_debug: bool,
) -> Result<(), O::Error> {
    let t_res = profiling.then(|| ops.start_residual1_timer()).flatten();
    ops.separate_res1()?;
    if profiling {
        ops.stop_residual1_timer(t_res);
    }
    if check_debug {
        ops.debug_check_residual1()?;
    }
    ops.dump_post_attn_residual();
    let t_norm = profiling.then(|| ops.start_rmsnorm_brick()).flatten();
    ops.separate_ffn_norm()?;
    if profiling {
        ops.stop_rmsnorm_brick(t_norm);
    }
    ops.dump_ffn_norm();
    Ok(())
}

/// Executes Phase 5 (`Residual1`) + Phase 6 (pre-FFN `RmsNorm`) in fused or separate mode.
pub(crate) fn execute_res1_ffn_norm_stage<O: Res1FfnNormOps>(
    ops: &mut O,
    fused: bool,
    profiling: bool,
    check_debug: bool,
) -> Result<(), O::Error> {
    ops.dump_attention_and_attn_out();
    if fused {
        execute_res1_ffn_norm_fused(ops, profiling, check_debug)
    } else {
        execute_res1_ffn_norm_separate(ops, profiling, check_debug)
    }
}

#[cfg(test)]
#[path = "fused_residual_rmsnorm_plan_tests.rs"]
mod tests;
