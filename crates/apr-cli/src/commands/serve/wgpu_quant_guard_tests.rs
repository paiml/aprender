//! FUJ-13 (#8079): Tests proving WGPU F32 dequant OOM is prevented across
//! 35B/7B/0.5B models on Apple M4, AMD RX 7700S, and AMD W5700X budgets.

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[test]
fn large_models_select_quantized_dispatch_and_never_expand_to_f32() {
    // 35B Q4_K (~20 GiB quantized, ~140 GiB F32) on 32 GiB M4 UMA -> QuantizedKernelDispatch.
    let s35 = select_wgpu_weight_strategy(20 * GIB, 35_000_000_000, 24 * GIB)
        .expect("35B quantized fits in 24 GiB UMA budget");
    assert_eq!(
        s35,
        WgpuWeightStrategy::QuantizedKernelDispatch {
            quantized_bytes: 20 * GIB,
            f32_avoided_bytes: 35_000_000_000 * 4,
        }
    );

    // 7B Q4_K (~4 GiB quantized, ~28 GiB F32) on 16 GiB M4 / W5700X -> QuantizedKernelDispatch.
    let s7 = select_wgpu_weight_strategy(4 * GIB, 7_000_000_000, 12 * GIB)
        .expect("7B quantized fits in 12 GiB budget");
    assert!(matches!(
        s7,
        WgpuWeightStrategy::QuantizedKernelDispatch {
            quantized_bytes,
            f32_avoided_bytes
        } if quantized_bytes == 4 * GIB && f32_avoided_bytes == 28_000_000_000
    ));
}

#[test]
fn small_model_under_4gib_cap_allows_legacy_f32_and_exact_boundary_checked() {
    // 0.5B Q4_K (350 MiB quantized, 2 GiB F32) on 8 GiB RX 7700S -> LegacyF32Dequant.
    let s = select_wgpu_weight_strategy(350 * MIB, 512 * 1024 * 1024, 6 * GIB)
        .expect("0.5B fits in legacy F32 cap");
    assert_eq!(
        s,
        WgpuWeightStrategy::LegacyF32Dequant { f32_bytes: 2 * GIB }
    );

    // Exact 4 GiB boundary still fits legacy F32; 4 GiB + 4 B switches to QuantizedKernelDispatch.
    let exact = select_wgpu_weight_strategy(GIB, GIB, 8 * GIB).expect("exact 4 GiB");
    assert_eq!(
        exact,
        WgpuWeightStrategy::LegacyF32Dequant { f32_bytes: 4 * GIB }
    );
    let over = select_wgpu_weight_strategy(GIB, GIB + 1, 8 * GIB).expect("over 4 GiB");
    assert!(matches!(
        over,
        WgpuWeightStrategy::QuantizedKernelDispatch { .. }
    ));

    // Device budget < 4 GiB (e.g. 2 GiB) caps F32 at device_budget_bytes (2 GiB), not 4 GiB.
    let tight = select_wgpu_weight_strategy(512 * MIB, 768 * 1024 * 1024, 2 * GIB)
        .expect("quantized fits 2 GiB even though 3 GiB F32 does not");
    assert!(matches!(
        tight,
        WgpuWeightStrategy::QuantizedKernelDispatch { .. }
    ));
}

#[test]
fn oom_and_invalid_inputs_fail_closed_with_exit_14_before_allocation() {
    // 35B Q4_K on 8 GiB RX 7700S -> exit 14 BEFORE any allocation.
    let err = select_wgpu_weight_strategy(20 * GIB, 35_000_000_000, 8 * GIB)
        .expect_err("20 GiB quantized > 8 GiB RX 7700S");
    assert!(
        matches!(err, CliError::BackendUnavailable(_)),
        "got {err:?}"
    );
    assert_eq!(err.exit_code_value(), 14);

    // Zero budget -> exit 14.
    let z = select_wgpu_weight_strategy(MIB, MIB, 0).expect_err("zero budget");
    assert_eq!(z.exit_code_value(), 14);

    // Zero quantized_bytes or total_elements -> InvalidInput.
    assert!(select_wgpu_weight_strategy(0, MIB, GIB).is_err());
    assert!(select_wgpu_weight_strategy(MIB, 0, GIB).is_err());

    // Overflow in total_elements * 4 -> exit 14.
    let ovf = select_wgpu_weight_strategy(MIB, u64::MAX, GIB).expect_err("overflow");
    assert_eq!(ovf.exit_code_value(), 14);

    // Legacy dequant guard blocks > 4 GiB expansion with exit 14, allows <= 4 GiB.
    assert!(guard_legacy_f32_dequant(GIB, GIB).is_ok());
    let g_err = guard_legacy_f32_dequant(20 * GIB, 35_000_000_000).expect_err("must block 140 GiB");
    assert_eq!(g_err.exit_code_value(), 14);
    assert!(guard_legacy_f32_dequant(GIB, u64::MAX).is_err());
}
