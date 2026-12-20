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

/// Validate dimensions and non-null device pointers and produce a launch plan.
pub fn plan_batched_fused_residual_rmsnorm(
    residual_in: ResidualInPtr,
    add_in: AddInPtr,
    residual_out: ResidualOutPtr,
    normed_out: NormedOutPtr,
    gamma: GammaPtr,
    hidden_size: u32,
    batch_size: u32,
) -> Result<FusedResidualRmsNormLaunchPlan, &'static str> {
    if hidden_size == 0 || batch_size == 0 {
        return Err("batched_fused_residual_rmsnorm requires hidden_size > 0 and batch_size > 0");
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

#[cfg(test)]
#[path = "fused_residual_rmsnorm_plan_tests.rs"]
mod tests;
