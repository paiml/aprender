//! Falsification tests for v0.79.0 Spec F-1 & F-2 (Unsloth parity lock & VRAM/phase validator).

use entrenar_common::unsloth_parity::{
    evaluate_unsloth_parity, FinetuneHyperparams, StepPhaseBreakdown,
};

fn base_hp() -> FinetuneHyperparams {
    FinetuneHyperparams {
        micro_batch: 2,
        grad_accum: 4,
        lora_rank: 16,
        target_modules: vec!["q_proj".to_string(), "v_proj".to_string()],
        max_seq_len: 512,
        packing: false,
    }
}

#[test]
fn f1_negative_control_hyperparam_or_g3_loss_mismatch_is_ineligible() {
    let a = base_hp();
    let b = base_hp();
    let ok = evaluate_unsloth_parity(&a, &b, 1.02, 1.00, 4200.0, 4000.0, None);
    assert!(ok.eligible);
    assert!(!ok.measurement_error);
    assert!((ok.vram_ratio - 1.05).abs() < 1e-9);

    // Packing mismatch must mark comparison ineligible.
    let mut b_packed = base_hp();
    b_packed.packing = true;
    let pack_err = evaluate_unsloth_parity(&a, &b_packed, 1.00, 1.00, 4000.0, 4000.0, None);
    assert!(!pack_err.eligible);

    // G3 loss delta > 5% (1.12 vs 1.00 = 12%) must mark comparison ineligible.
    let loss_err = evaluate_unsloth_parity(&a, &b, 1.12, 1.00, 4000.0, 4000.0, None);
    assert!(!loss_err.eligible);
    assert!(loss_err.reason.as_deref().unwrap_or("").contains("G3"));
}

#[test]
fn f2_negative_control_bogus_vram_or_phase_overrun_flags_measurement_error() {
    let a = base_hp();
    let b = base_hp();
    let zero_vram = evaluate_unsloth_parity(&a, &b, 1.0, 1.0, 0.0, 4000.0, None);
    assert!(zero_vram.measurement_error);
    assert!(!zero_vram.eligible);

    let bad_phases = StepPhaseBreakdown {
        total_step_ms: 100.0,
        forward_ms: 50.0,
        backward_ms: 50.0,
        optim_ms: 20.0,
        data_ms: 10.0, // sum = 130 > 110% of 100
    };
    let phase_err = evaluate_unsloth_parity(&a, &b, 1.0, 1.0, 4000.0, 4000.0, Some(bad_phases));
    assert!(phase_err.measurement_error);
    assert!(!phase_err.eligible);
}
