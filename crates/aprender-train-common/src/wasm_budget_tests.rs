//! Falsification tests for v0.79.0 Spec W-1..W-3 (WASM linear memory, WebGPU probe & yield).

use crate::wasm_budget::{
    plan_webgpu_tensor_bindings, select_wasm_backend, select_wasm_backend_with_split,
    validate_wasm_memory, validate_wasm_runtime_budget, validate_wasm_yield, WasmBackend,
    WasmBudgetError, WasmCapabilities, WasmYieldConfig, BROWSER_WASM_MAX_LINEAR_BYTES,
    MAX_WASM32_LINEAR_MEM_BYTES,
};

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * MIB;

#[test]
fn w1_negative_control_2_5gib_monolithic_and_128mib_shard_refused() {
    let err = validate_wasm_memory(2560 * MIB, BROWSER_WASM_MAX_LINEAR_BYTES, 32 * MIB)
        .expect_err("2.5 GiB must exceed 2 GiB browser cap");
    assert_eq!(
        err,
        WasmBudgetError::ExceedsLinearMemory {
            requested_bytes: 2560 * MIB,
            limit_bytes: 2 * GIB,
            deficit_bytes: 512 * MIB,
        }
    );

    let shard_err = validate_wasm_memory(512 * MIB, BROWSER_WASM_MAX_LINEAR_BYTES, 128 * MIB)
        .expect_err("128 MiB chunk must exceed 64 MiB shard cap");
    assert!(matches!(
        shard_err,
        WasmBudgetError::ShardChunkTooLarge { .. }
    ));

    assert!(validate_wasm_memory(512 * MIB, BROWSER_WASM_MAX_LINEAR_BYTES, 32 * MIB).is_ok());
}

#[test]
fn p10_8gib_caller_limit_refused() {
    let expected = WasmBudgetError::InvalidLinearMemoryLimit {
        requested_bytes: 8 * GIB,
        max_bytes: MAX_WASM32_LINEAR_MEM_BYTES,
    };
    let mem_err = validate_wasm_memory(512 * MIB, 8 * GIB, 32 * MIB)
        .expect_err("8 GiB caller limit must be refused");
    assert_eq!(mem_err, expected);
    assert!(mem_err.to_string().contains("ceiling"));

    let rt_err = validate_wasm_runtime_budget(512 * MIB, 128 * MIB, 64 * MIB, 8 * GIB)
        .expect_err("8 GiB runtime limit must be refused");
    assert_eq!(rt_err, expected);
}

#[test]
fn p10_weights_kv_reserve_over_limit_refused() {
    let weights = 1229 * MIB; // ~1.2 GiB
    let kv_cache = 410 * MIB; // ~0.4 GiB
    let reserve = 256 * MIB; // 0.25 GiB
    let limit = 1536 * MIB; // 1.5 GiB
    let total = weights + kv_cache + reserve;
    let err = validate_wasm_runtime_budget(weights, kv_cache, reserve, limit)
        .expect_err("combined weights + KV + reserve over 1.5 GiB must refuse");
    assert_eq!(
        err,
        WasmBudgetError::ExceedsLinearMemory {
            requested_bytes: total,
            limit_bytes: limit,
            deficit_bytes: total - limit,
        }
    );
    assert!(validate_wasm_runtime_budget(1024 * MIB, 256 * MIB, 128 * MIB, limit).is_ok());
}

#[test]
fn w2_negative_control_512mib_buffer_exceeding_128mib_binding_downgrades_or_refuses() {
    let caps = WasmCapabilities {
        webgpu_available: true,
        max_storage_buffer_binding_size: 128 * MIB,
        simd128_available: true,
    };
    let sel = select_wasm_backend(caps, 512 * MIB, false).expect("graceful downgrade");
    assert_eq!(sel.backend, WasmBackend::WasmSimd128);
    assert!(sel
        .downgrade_reason
        .as_deref()
        .unwrap_or("")
        .contains("maxStorageBufferBindingSize"));

    let forced_err = select_wasm_backend(caps, 512 * MIB, true)
        .expect_err("forced WebGPU over binding limit must refuse");
    assert!(matches!(
        forced_err,
        WasmBudgetError::ForcedWebGpuBindingExceeded { .. }
    ));
}

#[test]
fn p10_over_binding_tensor_split_keeps_webgpu() {
    assert_eq!(
        plan_webgpu_tensor_bindings(256 * MIB, 128 * MIB, 2),
        Some(2)
    );
    assert_eq!(plan_webgpu_tensor_bindings(512 * MIB, 128 * MIB, 2), None);
    assert_eq!(plan_webgpu_tensor_bindings(64 * MIB, 0, 2), None);

    let caps = WasmCapabilities {
        webgpu_available: true,
        max_storage_buffer_binding_size: 128 * MIB,
        simd128_available: true,
    };
    let split = select_wasm_backend_with_split(caps, 256 * MIB, 2, false)
        .expect("256 MiB across 2x128 MiB bindings stays on WebGPU");
    assert_eq!(split.backend, WasmBackend::WebGpu);
    assert_eq!(split.binding_count, 2);
    assert!(split.downgrade_reason.is_none());

    let downgraded = select_wasm_backend_with_split(caps, 512 * MIB, 2, false)
        .expect("512 MiB exceeding 2x128 MiB bindings downgrades");
    assert_eq!(downgraded.backend, WasmBackend::WasmSimd128);
    assert_eq!(downgraded.binding_count, 0);
    assert!(downgraded
        .downgrade_reason
        .as_deref()
        .unwrap_or("")
        .contains("maxStorageBufferBindingSize"));

    let forced_err = select_wasm_backend_with_split(caps, 512 * MIB, 2, true)
        .expect_err("forced WebGPU over multi-binding cap must refuse");
    assert!(matches!(
        forced_err,
        WasmBudgetError::ForcedWebGpuBindingExceeded { .. }
    ));
}

#[test]
fn p10_forced_webgpu_unavailable_names_unavailable() {
    for (max_binding, tensor_bytes) in [(128 * MIB, 32 * MIB), (0, 512 * MIB)] {
        let caps = WasmCapabilities {
            webgpu_available: false,
            max_storage_buffer_binding_size: max_binding,
            simd128_available: true,
        };
        let err = select_wasm_backend(caps, tensor_bytes, true)
            .expect_err("forced WebGPU when unavailable must refuse");
        assert_eq!(err, WasmBudgetError::ForcedWebGpuUnavailable);
        assert!(!matches!(
            err,
            WasmBudgetError::ForcedWebGpuBindingExceeded { .. }
        ));
        let msg = err.to_string();
        assert!(
            msg.contains("WebGPU unavailable") && msg.contains("unavailable"),
            "expected unavailable message, got: {msg}"
        );
    }
}

#[test]
fn w3_negative_control_main_thread_over_16ms_refused_worker_allowed() {
    let main_slow = WasmYieldConfig {
        runs_in_worker: false,
        slice_ms: 40.0,
        kv_cache_bytes: 64 * MIB,
        kv_ring_cap_bytes: 128 * MIB,
        opfs_checkpoint_every_steps: 10,
    };
    assert!(matches!(
        validate_wasm_yield(main_slow),
        Err(WasmBudgetError::MainThreadSliceTooLong { .. })
    ));

    let worker_ok = WasmYieldConfig {
        runs_in_worker: true,
        ..main_slow
    };
    assert!(validate_wasm_yield(worker_ok).is_ok());
}
