//! Falsification tests for v0.79.0 Spec F-1 & F-2 (Unsloth parity lock & VRAM/phase validator).

use crate::unsloth_parity::{evaluate_unsloth_parity, FinetuneHyperparams, StepPhaseBreakdown};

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

#[test]
fn d11_target_modules_compared_as_set() {
    let mut a = base_hp();
    let mut b = base_hp();
    a.target_modules = vec!["v".to_string(), "q".to_string()];
    b.target_modules = vec!["q".to_string(), "v".to_string()];
    let report = evaluate_unsloth_parity(&a, &b, 1.0, 1.0, 4000.0, 4000.0, None);
    assert!(report.eligible);
    assert_eq!(report.reason, None);

    a.target_modules.push("q".to_string());
    let dedup = evaluate_unsloth_parity(&a, &b, 1.0, 1.0, 4000.0, 4000.0, None);
    assert!(dedup.eligible);
}

#[test]
fn d11_zero_apr_loss_is_invalid_not_g3() {
    let a = base_hp();
    let b = base_hp();
    for (apr_loss, unsloth_loss) in [
        (0.0, 1.0),
        (-0.5, 1.0),
        (f64::NAN, 1.0),
        (f64::INFINITY, 1.0),
        (1.0, 0.0),
        (1.0, f64::NAN),
    ] {
        let report = evaluate_unsloth_parity(&a, &b, apr_loss, unsloth_loss, 4000.0, 4000.0, None);
        assert!(
            report.measurement_error,
            "expected measurement_error for ({apr_loss}, {unsloth_loss})"
        );
        assert!(!report.eligible);
        let reason = report.reason.as_deref().unwrap_or("");
        assert!(
            reason.contains("invalid_loss"),
            "unexpected reason: {reason}"
        );
        assert!(
            !reason.contains("G3"),
            "invalid loss must not report G3: {reason}"
        );
    }
}

#[test]
fn d11_distinct_reason_per_mismatching_field() {
    let a = base_hp();
    let mut cases: Vec<(&str, FinetuneHyperparams)> = Vec::new();

    let mut b_batch = base_hp();
    b_batch.grad_accum = 8;
    cases.push(("effective_batch_size", b_batch));

    let mut b_rank = base_hp();
    b_rank.lora_rank = 32;
    cases.push(("lora_rank", b_rank));

    let mut b_mods = base_hp();
    b_mods.target_modules = vec!["q_proj".to_string(), "k_proj".to_string()];
    cases.push(("target_modules", b_mods));

    let mut b_seq = base_hp();
    b_seq.max_seq_len = 1024;
    cases.push(("max_seq_len", b_seq));

    let mut b_pack = base_hp();
    b_pack.packing = true;
    cases.push(("packing", b_pack));

    let mut seen = std::collections::BTreeSet::new();
    for (field, b) in cases {
        let report = evaluate_unsloth_parity(&a, &b, 1.0, 1.0, 4000.0, 4000.0, None);
        assert!(!report.eligible, "{field} mismatch must be ineligible");
        let reason = report.reason.expect("ineligible report must have reason");
        assert!(
            reason.contains(field),
            "reason `{reason}` must name `{field}`"
        );
        assert!(seen.insert(reason), "duplicate reason for `{field}`");
    }
    assert_eq!(seen.len(), 5);
}

#[test]
fn d11_effective_batch_size_overflow_is_refused() {
    let mut a = base_hp();
    let mut b = base_hp();
    a.micro_batch = usize::MAX;
    a.grad_accum = 2;
    b.micro_batch = usize::MAX;
    b.grad_accum = 3;
    assert_eq!(a.checked_effective_batch_size(), None);
    assert_eq!(b.checked_effective_batch_size(), None);

    let report = evaluate_unsloth_parity(&a, &b, 1.0, 1.0, 4000.0, 4000.0, None);
    assert!(!report.eligible);
    assert!(report
        .reason
        .as_deref()
        .unwrap_or("")
        .contains("effective_batch_size overflow"));
}
