//! FUJ-13 (#8079): Tests proving legacy WGPU F32 dequant OOM is blocked before allocation
//! across 35B/7B/0.5B models and exact boundary thresholds.

use super::*;

const GIB: u64 = 1024 * 1024 * 1024;
const MIB: u64 = 1024 * 1024;

#[test]
fn large_models_require_quantized_execution_and_exact_budget_equality_succeeds() {
    let s35 = select_wgpu_weight_strategy(20 * GIB, 35_000_000_000, 24 * GIB)
        .expect("35B quantized fits in 24 GiB UMA budget");
    assert_eq!(
        s35,
        WgpuWeightStrategy::QuantizedRequired {
            quantized_bytes: 20 * GIB,
            f32_avoided_bytes: 35_000_000_000 * 4,
        }
    );

    // Exact quantized_bytes == device_budget_bytes (kills `>=` mutant on `quantized_bytes > device_budget_bytes`).
    let eq_budget = select_wgpu_weight_strategy(GIB, GIB, GIB)
        .expect("quantized_bytes == device_budget_bytes must succeed as QuantizedRequired");
    assert_eq!(
        eq_budget,
        WgpuWeightStrategy::QuantizedRequired {
            quantized_bytes: GIB,
            f32_avoided_bytes: 4 * GIB,
        }
    );
}

#[test]
fn small_model_under_4gib_cap_allows_legacy_f32_and_exact_boundary_checked() {
    let s = select_wgpu_weight_strategy(350 * MIB, 512 * 1024 * 1024, 6 * GIB)
        .expect("0.5B fits in legacy F32 cap");
    assert_eq!(
        s,
        WgpuWeightStrategy::LegacyF32Dequant { f32_bytes: 2 * GIB }
    );

    // Exact 4 GiB boundary allowed; 4 GiB + 4 B refused directly by ensure_legacy_f32_dequant_allowed.
    assert_eq!(
        ensure_legacy_f32_dequant_allowed(GIB, GIB).expect("exact 4 GiB"),
        4 * GIB
    );
    let over_err = ensure_legacy_f32_dequant_allowed(GIB, GIB + 1)
        .expect_err("4 GiB + 4 B must be refused directly by guard");
    assert!(
        matches!(over_err, CliError::BackendUnavailable(_)),
        "got {over_err:?}"
    );
    assert_eq!(over_err.exit_code_value(), 14);

    // Device budget < 4 GiB caps F32 at device_budget_bytes (2 GiB), not 4 GiB.
    let tight = select_wgpu_weight_strategy(512 * MIB, 768 * 1024 * 1024, 2 * GIB)
        .expect("quantized fits 2 GiB even though 3 GiB F32 does not");
    assert!(matches!(
        tight,
        WgpuWeightStrategy::QuantizedRequired { .. }
    ));
}

#[test]
fn oom_and_invalid_inputs_fail_closed_with_exit_14_before_allocation() {
    let err = select_wgpu_weight_strategy(20 * GIB, 35_000_000_000, 8 * GIB)
        .expect_err("20 GiB quantized > 8 GiB RX 7700S");
    assert_eq!(err.exit_code_value(), 14);
    assert_eq!(
        select_wgpu_weight_strategy(MIB, MIB, 0)
            .expect_err("0 budget")
            .exit_code_value(),
        14
    );
    assert!(select_wgpu_weight_strategy(0, MIB, GIB).is_err());
    assert!(select_wgpu_weight_strategy(MIB, 0, GIB).is_err());
    assert_eq!(
        select_wgpu_weight_strategy(MIB, u64::MAX, GIB)
            .expect_err("ovf")
            .exit_code_value(),
        14
    );
    assert!(ensure_legacy_f32_dequant_allowed(GIB, u64::MAX).is_err());

    // Cap enforcement even when device_budget_bytes (24 GiB) > 4 GiB cap (kills dropping .min(CAP)).
    let cap_enforced = select_wgpu_weight_strategy(GIB, 2 * GIB, 24 * GIB)
        .expect("8 GiB F32 > 4 GiB cap must require quantized even on 24 GiB device");
    assert_eq!(
        cap_enforced,
        WgpuWeightStrategy::QuantizedRequired {
            quantized_bytes: GIB,
            f32_avoided_bytes: 8 * GIB,
        }
    );

    // Three-tensor sum and *2 Q4 element estimate: 600 MiB * 8 = 4800 MiB (4.69 GiB) > 4096 MiB cap -> exit 14.
    let m100 = (100 * MIB) as usize;
    let m150 = (150 * MIB) as usize;
    let m300 = (300 * MIB) as usize;
    // Asymmetric 150/300/150 MiB = 600 MiB refused; dropping ffn_up (300 MiB) would fit -> kills dropping ffn_up.
    let err_asym = check_wgpu_layer_triples(&[(m150, m300, m150)])
        .expect_err("600 MiB (150+300+150) -> 4800 MiB F32 > 4096 MiB cap");
    assert_eq!(err_asym.exit_code_value(), 14);
    assert_eq!(
        check_wgpu_layer_triples(&[(m150, 0, m150)]).expect("300 MiB -> 2400 MiB F32 fits"),
        300 * MIB * 8
    );
    // Multi-layer accumulation: 2 layers x 300 MiB = 600 MiB -> refused (kills overwrite mutant `total_quant = layer_bytes`).
    let err_multi = check_wgpu_layer_triples(&[(m100, m100, m100), (m100, m100, m100)])
        .expect_err("2 layers x 300 MiB = 600 MiB must accumulate and be refused");
    assert_eq!(err_multi.exit_code_value(), 14);

    // Pin handlers.rs wiring: dequantize_wgpu_weights sums all 3 tensors and propagates check_wgpu_layer_triples(&triples)?; BEFORE dequant_model_weights.
    let handlers_src = include_str!("handlers.rs");
    let fn_start = handlers_src
        .find("fn dequantize_wgpu_weights")
        .expect("fn present");
    let fn_body = &handlers_src[fn_start..fn_start + 900];
    assert!(fn_body.contains("l.attn_output_weight.data.len()"));
    assert!(fn_body.contains("l.ffn_up_weight.data.len()"));
    assert!(fn_body.contains("l.ffn_down_weight.data.len()"));
    let guard_pos = fn_body
        .find("check_wgpu_layer_triples(&triples)?;")
        .expect("guard wired with ? propagation");
    let dequant_pos = fn_body.find("dequant_model_weights").expect("dequant call");
    assert!(
        guard_pos < dequant_pos,
        "OOM guard must execute BEFORE dequant_model_weights"
    );
}
