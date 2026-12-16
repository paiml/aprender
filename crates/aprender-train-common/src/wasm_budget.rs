//! v0.79.0 Spec W-1..W-3: WASM32 linear-memory & shard budget, WebGPU->SIMD128
//! capability probe, and cooperative yielding / bounded KV-cache / OPFS guard.

use serde::{Deserialize, Serialize};
use std::fmt;

/// Default browser WASM32 linear-memory ceiling (2 GiB).
pub const BROWSER_WASM_MAX_LINEAR_BYTES: u64 = 2 * 1024 * 1024 * 1024;
/// Architectural WASM32 linear-memory hard ceiling (4 GiB).
pub const MAX_WASM32_LINEAR_MEM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Maximum streaming shard chunk size for zero-OOM WASM loading (64 MiB).
pub const WASM_MAX_SHARD_CHUNK_BYTES: u64 = 64 * 1024 * 1024;
/// Maximum synchronous main-thread compute slice before UI freeze (16 ms).
pub const WASM_MAX_MAIN_THREAD_SLICE_MS: f64 = 16.0;

/// Selected WASM execution backend (W-2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum WasmBackend {
    WebGpu,
    WasmSimd128,
    Scalar,
}

/// Refusal reasons for WASM resource planning.
#[derive(Debug, Clone, PartialEq)]
pub enum WasmBudgetError {
    InvalidLinearMemoryLimit {
        requested_bytes: u64,
        max_bytes: u64,
    },
    ExceedsLinearMemory {
        requested_bytes: u64,
        limit_bytes: u64,
        deficit_bytes: u64,
    },
    ShardChunkTooLarge {
        chunk_bytes: u64,
        max_chunk_bytes: u64,
    },
    ForcedWebGpuUnavailable,
    ForcedWebGpuBindingExceeded {
        tensor_bytes: u64,
        max_binding_bytes: u64,
    },
    MainThreadSliceTooLong {
        slice_ms: f64,
        max_ms: f64,
    },
    KvCacheUnboundedOrExceeded {
        requested_bytes: u64,
        ring_cap_bytes: u64,
    },
    InvalidOpfsCheckpointInterval,
}

impl fmt::Display for WasmBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidLinearMemoryLimit {
                requested_bytes,
                max_bytes,
            } => write!(
                f,
                "WASM32 linear memory limit {requested_bytes} B exceeds architectural ceiling {max_bytes} B"
            ),
            Self::ExceedsLinearMemory {
                requested_bytes,
                limit_bytes,
                deficit_bytes,
            } => write!(
                f,
                "WASM linear memory {requested_bytes} B exceeds {limit_bytes} B by {deficit_bytes} B"
            ),
            Self::ShardChunkTooLarge {
                chunk_bytes,
                max_chunk_bytes,
            } => write!(
                f,
                "WASM shard chunk {chunk_bytes} B exceeds max {max_chunk_bytes} B"
            ),
            Self::ForcedWebGpuUnavailable => {
                write!(f, "forced WebGPU requested, but WebGPU unavailable")
            }
            Self::ForcedWebGpuBindingExceeded {
                tensor_bytes,
                max_binding_bytes,
            } => write!(
                f,
                "forced WebGPU tensor {tensor_bytes} B exceeds maxStorageBufferBindingSize {max_binding_bytes} B"
            ),
            Self::MainThreadSliceTooLong { slice_ms, max_ms } => write!(
                f,
                "main-thread WASM slice {slice_ms:.1} ms exceeds {max_ms:.1} ms without Worker offload"
            ),
            Self::KvCacheUnboundedOrExceeded {
                requested_bytes,
                ring_cap_bytes,
            } => write!(
                f,
                "WASM KV-cache {requested_bytes} B exceeds ring cap {ring_cap_bytes} B"
            ),
            Self::InvalidOpfsCheckpointInterval => {
                write!(f, "OPFS checkpoint step interval must be >= 1")
            }
        }
    }
}

impl std::error::Error for WasmBudgetError {}

/// W-1: Enforce browser linear-memory ceiling and streaming shard chunk cap.
pub fn validate_wasm_memory(
    requested_linear_bytes: u64,
    limit_linear_bytes: u64,
    shard_chunk_bytes: u64,
) -> Result<(), WasmBudgetError> {
    if limit_linear_bytes > MAX_WASM32_LINEAR_MEM_BYTES {
        return Err(WasmBudgetError::InvalidLinearMemoryLimit {
            requested_bytes: limit_linear_bytes,
            max_bytes: MAX_WASM32_LINEAR_MEM_BYTES,
        });
    }
    if requested_linear_bytes > limit_linear_bytes {
        return Err(WasmBudgetError::ExceedsLinearMemory {
            requested_bytes: requested_linear_bytes,
            limit_bytes: limit_linear_bytes,
            deficit_bytes: requested_linear_bytes - limit_linear_bytes,
        });
    }
    if shard_chunk_bytes == 0 || shard_chunk_bytes > WASM_MAX_SHARD_CHUNK_BYTES {
        return Err(WasmBudgetError::ShardChunkTooLarge {
            chunk_bytes: shard_chunk_bytes,
            max_chunk_bytes: WASM_MAX_SHARD_CHUNK_BYTES,
        });
    }
    Ok(())
}

/// P-10.2: Enforce combined weights + KV-cache + runtime reserve against a WASM32 limit (`<= 4 GiB`).
pub fn validate_wasm_runtime_budget(
    weights_bytes: u64,
    kv_cache_bytes: u64,
    runtime_reserve_bytes: u64,
    limit_bytes: u64,
) -> Result<(), WasmBudgetError> {
    if limit_bytes > MAX_WASM32_LINEAR_MEM_BYTES {
        return Err(WasmBudgetError::InvalidLinearMemoryLimit {
            requested_bytes: limit_bytes,
            max_bytes: MAX_WASM32_LINEAR_MEM_BYTES,
        });
    }
    let total_bytes = weights_bytes
        .saturating_add(kv_cache_bytes)
        .saturating_add(runtime_reserve_bytes);
    if total_bytes > limit_bytes {
        return Err(WasmBudgetError::ExceedsLinearMemory {
            requested_bytes: total_bytes,
            limit_bytes,
            deficit_bytes: total_bytes - limit_bytes,
        });
    }
    Ok(())
}

/// W-2: Observed browser/WASI backend capabilities.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmCapabilities {
    pub webgpu_available: bool,
    pub max_storage_buffer_binding_size: u64,
    pub simd128_available: bool,
}

/// Result of backend selection with explicit downgrade reason.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WasmBackendSelection {
    pub backend: WasmBackend,
    pub downgrade_reason: Option<String>,
    #[serde(default)]
    pub binding_count: usize,
}

/// P-10.3: Plan how many WebGPU storage bindings a tensor needs (`ceil(tensor / max_binding)`).
///
/// Returns `None` when `max_binding_bytes == 0`, `max_bindings_per_dispatch == 0`, or the
/// required binding count exceeds `max_bindings_per_dispatch`.
#[must_use]
pub fn plan_webgpu_tensor_bindings(
    tensor_bytes: u64,
    max_binding_bytes: u64,
    max_bindings_per_dispatch: usize,
) -> Option<usize> {
    if max_binding_bytes == 0 || max_bindings_per_dispatch == 0 {
        return None;
    }
    let required = if tensor_bytes == 0 {
        1
    } else {
        tensor_bytes.div_ceil(max_binding_bytes)
    };
    let count = usize::try_from(required).ok()?;
    (count <= max_bindings_per_dispatch).then_some(count)
}

/// W-2: Select `WebGPU -> WasmSimd128 -> Scalar`, refusing forced WebGPU over binding limit.
pub fn select_wasm_backend(
    caps: WasmCapabilities,
    largest_tensor_bytes: u64,
    force_webgpu: bool,
) -> Result<WasmBackendSelection, WasmBudgetError> {
    select_wasm_backend_with_split(caps, largest_tensor_bytes, 1, force_webgpu)
}

/// P-10.3: Select `WebGPU -> WasmSimd128 -> Scalar`, splitting tensors across up to
/// `max_bindings_per_dispatch` WebGPU storage bindings before downgrading or refusing.
pub fn select_wasm_backend_with_split(
    caps: WasmCapabilities,
    largest_tensor_bytes: u64,
    max_bindings_per_dispatch: usize,
    force_webgpu: bool,
) -> Result<WasmBackendSelection, WasmBudgetError> {
    if caps.webgpu_available {
        if let Some(binding_count) = plan_webgpu_tensor_bindings(
            largest_tensor_bytes,
            caps.max_storage_buffer_binding_size,
            max_bindings_per_dispatch,
        ) {
            return Ok(WasmBackendSelection {
                backend: WasmBackend::WebGpu,
                downgrade_reason: None,
                binding_count,
            });
        }
    }
    if force_webgpu {
        if !caps.webgpu_available {
            return Err(WasmBudgetError::ForcedWebGpuUnavailable);
        }
        return Err(WasmBudgetError::ForcedWebGpuBindingExceeded {
            tensor_bytes: largest_tensor_bytes,
            max_binding_bytes: caps.max_storage_buffer_binding_size,
        });
    }
    let reason = if caps.webgpu_available {
        format!(
            "tensor {largest_tensor_bytes} B > maxStorageBufferBindingSize {} (max_bindings={max_bindings_per_dispatch})",
            caps.max_storage_buffer_binding_size
        )
    } else {
        "WebGPU unavailable".to_string()
    };
    let backend = if caps.simd128_available {
        WasmBackend::WasmSimd128
    } else {
        WasmBackend::Scalar
    };
    Ok(WasmBackendSelection {
        backend,
        downgrade_reason: Some(reason),
        binding_count: 0,
    })
}

/// W-3: Cooperative yielding, bounded KV-cache ring, and OPFS checkpoint guard.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct WasmYieldConfig {
    pub runs_in_worker: bool,
    pub slice_ms: f64,
    pub kv_cache_bytes: u64,
    pub kv_ring_cap_bytes: u64,
    pub opfs_checkpoint_every_steps: usize,
}

/// W-3: Validate main-thread yield cap (`<= 16 ms`), bounded KV ring, and OPFS cadence.
pub fn validate_wasm_yield(cfg: WasmYieldConfig) -> Result<(), WasmBudgetError> {
    if !cfg.runs_in_worker
        && (!cfg.slice_ms.is_finite() || cfg.slice_ms > WASM_MAX_MAIN_THREAD_SLICE_MS)
    {
        return Err(WasmBudgetError::MainThreadSliceTooLong {
            slice_ms: cfg.slice_ms,
            max_ms: WASM_MAX_MAIN_THREAD_SLICE_MS,
        });
    }
    if cfg.kv_ring_cap_bytes == 0 || cfg.kv_cache_bytes > cfg.kv_ring_cap_bytes {
        return Err(WasmBudgetError::KvCacheUnboundedOrExceeded {
            requested_bytes: cfg.kv_cache_bytes,
            ring_cap_bytes: cfg.kv_ring_cap_bytes,
        });
    }
    if cfg.opfs_checkpoint_every_steps == 0 {
        return Err(WasmBudgetError::InvalidOpfsCheckpointInterval);
    }
    Ok(())
}

#[cfg(test)]
#[path = "wasm_budget_tests.rs"]
mod tests;
