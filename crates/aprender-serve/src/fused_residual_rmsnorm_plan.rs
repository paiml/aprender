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
    matches!(
        detected_cc,
        Some(cc) if cc >= AMPERE_MIN_CC && cc < crate::ffn_brick_profile::BLACKWELL_MIN_CC
    )
}

fn is_bypass_env_set(val: Option<&std::ffi::OsStr>) -> bool {
    match val {
        None => false,
        Some(os) => os.to_str().map(str::trim) != Some("0"),
    }
}

/// Evaluates the workspace decode fusion gate from raw `OsStr` env-var values.
/// Fails closed (returns `false`) whenever either env var is set to anything
/// other than trimmed `"0"` (including empty, whitespace-only, or non-UTF-8).
#[must_use]
pub fn should_fuse_res1_ffn_norm_from_env(
    detected_cc: Option<u32>,
    correctness_env: Option<&std::ffi::OsStr>,
    cpu_rmsnorm_env: Option<&std::ffi::OsStr>,
) -> bool {
    use_fused_residual_rmsnorm_decode(
        detected_cc,
        is_bypass_env_set(correctness_env),
        is_bypass_env_set(cpu_rmsnorm_env),
    )
}

/// Canonical CUDA module cache key shared by `preload_batched_prefill_modules`
/// and `CudaExecutor::batched_fused_residual_rmsnorm_into` (`layer_norm_gpu.rs`).
#[must_use]
pub fn batched_fused_residual_rmsnorm_cache_key(hidden_dim: u32, epsilon: f32) -> String {
    format!(
        "batched_fused_residual_rmsnorm_{hidden_dim}_b{:08x}",
        epsilon.to_bits()
    )
}

/// Pure decision function for graph-capture preloading of
/// `BatchedFusedResidualRmsNormKernel`: returns `Some(cache_key)` iff
/// `detected_cc` is in `80..100` and neither `CORRECTNESS_MODE` nor
/// `CPU_RMSNORM` is set to a non-`"0"` value; returns `None` otherwise.
#[must_use]
pub fn plan_batched_fused_residual_rmsnorm_preload(
    detected_cc: Option<u32>,
    correctness_env: Option<&std::ffi::OsStr>,
    cpu_rmsnorm_env: Option<&std::ffi::OsStr>,
    hidden_dim: u32,
    epsilon: f32,
) -> Option<String> {
    if !should_fuse_res1_ffn_norm_from_env(detected_cc, correctness_env, cpu_rmsnorm_env) {
        return None;
    }
    Some(batched_fused_residual_rmsnorm_cache_key(
        hidden_dim, epsilon,
    ))
}

/// Reads `CORRECTNESS_MODE` and `CPU_RMSNORM` via `env_get`, evaluates
/// `plan_batched_fused_residual_rmsnorm_preload`, and invokes `preload`
/// best-effort when `Some(key)` is returned. Returns `true` iff preload ran
/// and succeeded; on error, invokes `on_err(key, err)` and returns `false`
/// without aborting startup.
pub fn preload_batched_fused_residual_rmsnorm_with_env<E>(
    detected_cc: Option<u32>,
    hidden_dim: u32,
    epsilon: f32,
    mut env_get: impl FnMut(&str) -> Option<std::ffi::OsString>,
    preload: impl FnOnce(&str) -> Result<(), E>,
    on_err: impl FnOnce(&str, E),
) -> bool {
    let correctness = env_get("CORRECTNESS_MODE");
    let cpu_norm = env_get("CPU_RMSNORM");
    let Some(key) = plan_batched_fused_residual_rmsnorm_preload(
        detected_cc,
        correctness.as_deref(),
        cpu_norm.as_deref(),
        hidden_dim,
        epsilon,
    ) else {
        return false;
    };
    match preload(&key) {
        Ok(()) => true,
        Err(err) => {
            on_err(&key, err);
            false
        },
    }
}

#[cfg(test)]
#[path = "fused_residual_rmsnorm_plan_tests.rs"]
mod tests;
