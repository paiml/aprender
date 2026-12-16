//! Falsification tests for #8970 PT-3 (WASM brick size, rodata, memory.grow & string interning).

use presentar_core::wasm_perf_budget::{
    evaluate_wasm_brick_budget, UiStringInterner, WasmBrickMetrics,
};

#[test]
fn pt3_budget_accepts_lean_brick_and_refuses_size_rodata_and_memory_grow() {
    let lean = WasmBrickMetrics {
        wasm_gz_bytes: 52_000,
        rodata_bytes: 3_000,
        total_wasm_bytes: 120_000,
        steady_state_memory_grows: 0,
    };
    assert!(evaluate_wasm_brick_budget(lean).passed);

    let bloated = WasmBrickMetrics {
        wasm_gz_bytes: 90_000,
        rodata_bytes: 15_000,
        total_wasm_bytes: 120_000,
        steady_state_memory_grows: 2,
    };
    let verdict = evaluate_wasm_brick_budget(bloated);
    assert!(!verdict.passed);
    assert_eq!(verdict.violations.len(), 3);
}

#[test]
fn pt3_string_interner_deduplicates_labels_to_stable_u32_ids() {
    let mut interner = UiStringInterner::default();
    let a = interner.intern("loss");
    let b = interner.intern("tok/s");
    let a2 = interner.intern("loss");
    assert_eq!(a, a2);
    assert_ne!(a, b);
    assert_eq!(interner.len(), 2);
    assert_eq!(interner.resolve(b), Some("tok/s"));
}
