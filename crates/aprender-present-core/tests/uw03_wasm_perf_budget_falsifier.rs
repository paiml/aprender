//! Real boundary falsifier for F-UW03-004 calling `evaluate_wasm_brick_budget`.
use presentar_core::wasm_perf_budget::{
    evaluate_wasm_brick_budget, WasmBrickMetrics, MAX_BRICK_WASM_GZ_BYTES, MAX_RODATA_RATIO,
};

#[test]
fn f_uw03_004_wasm_perf_budget_boundaries() {
    assert_eq!(MAX_BRICK_WASM_GZ_BYTES, 65_536);
    assert!((MAX_RODATA_RATIO - 0.05).abs() < f64::EPSILON);

    let ok = WasmBrickMetrics {
        wasm_gz_bytes: 65_536,
        rodata_bytes: 500,
        total_wasm_bytes: 10_000,
        steady_state_memory_grows: 0,
    };
    assert!(evaluate_wasm_brick_budget(ok).passed);

    let over_gz = WasmBrickMetrics {
        wasm_gz_bytes: 65_537,
        ..ok
    };
    assert!(!evaluate_wasm_brick_budget(over_gz).passed);

    let over_rodata = WasmBrickMetrics {
        rodata_bytes: 501,
        total_wasm_bytes: 10_000,
        ..ok
    };
    assert!(!evaluate_wasm_brick_budget(over_rodata).passed);

    let with_grow = WasmBrickMetrics {
        steady_state_memory_grows: 1,
        ..ok
    };
    assert!(!evaluate_wasm_brick_budget(with_grow).passed);
}
