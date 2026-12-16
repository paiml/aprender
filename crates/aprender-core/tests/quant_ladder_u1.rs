//! Falsification tests for CRUX Magnitude U-1 (#8150) quant ladder fit evaluator.

use aprender::verify::quant_ladder::{
    evaluate_quant_ladder, FitVerdict, HostMemoryBudget, QuantEntry,
};

const GIB: u64 = 1024 * 1024 * 1024;

#[test]
fn u1_negative_control_quant_exceeding_vram_plus_ram_reports_exact_deficit_and_warns() {
    let budget = HostMemoryBudget {
        vram_bytes: 24 * GIB,
        ram_bytes: 32 * GIB,
    };
    let entries = vec![
        QuantEntry {
            quant_name: "Q4_K_M".to_string(),
            weight_bytes: 18 * GIB,
            kv_overhead_bytes: 2 * GIB,
        },
        QuantEntry {
            quant_name: "Q8_0".to_string(),
            weight_bytes: 34 * GIB,
            kv_overhead_bytes: 2 * GIB,
        },
        QuantEntry {
            quant_name: "F16".to_string(),
            weight_bytes: 64 * GIB,
            kv_overhead_bytes: 4 * GIB,
        },
    ];

    let ladder = evaluate_quant_ladder(&entries, budget);
    assert_eq!(ladder[0].fit, FitVerdict::FitsGpu);
    assert!(!ladder[0].warn_before_download);

    assert_eq!(
        ladder[1].fit,
        FitVerdict::FitsHybrid {
            gpu_bytes: 24 * GIB,
            cpu_bytes: 12 * GIB,
        }
    );
    assert!(!ladder[1].warn_before_download);

    // 68 GiB total vs 56 GiB combined => 12 GiB exact deficit.
    assert_eq!(
        ladder[2].fit,
        FitVerdict::DoesNotFit {
            deficit_bytes: 12 * GIB,
        }
    );
    assert!(ladder[2].warn_before_download);
}

#[test]
fn u1_cpu_only_host_places_fitting_quant_on_cpu() {
    let budget = HostMemoryBudget {
        vram_bytes: 0,
        ram_bytes: 16 * GIB,
    };
    let entries = vec![QuantEntry {
        quant_name: "Q4_K_M".to_string(),
        weight_bytes: 4 * GIB,
        kv_overhead_bytes: GIB,
    }];
    let ladder = evaluate_quant_ladder(&entries, budget);
    assert_eq!(ladder[0].fit, FitVerdict::FitsCpu);
    assert!(!ladder[0].warn_before_download);
}
