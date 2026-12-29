use super::*;

#[test]
fn wsd_warmup_plateau_and_cooldown_invariants() {
    let wsd = WsdSchedule::new(
        LrValues { matrix_lr: 0.02, aux_lr: 3e-4 },
        100,
        10,
        0.2,
        0.1,
        DecayKind::Cosine,
    )
    .unwrap();
    assert_eq!(wsd.decay_start_step(), 80);
    assert!(wsd.lr_at(0).matrix_lr < wsd.lr_at(9).matrix_lr);
    assert!((wsd.lr_at(50).matrix_lr - 0.02).abs() < 1e-6);
    assert!(wsd.lr_at(100).matrix_lr <= 0.0021);
}

#[test]
fn wsd_rejects_nan_inf_and_non_positive_peak_lrs() {
    let bad_peaks = [
        LrValues { matrix_lr: f32::NAN, aux_lr: 1e-3 },
        LrValues { matrix_lr: 1e-3, aux_lr: f32::NAN },
        LrValues { matrix_lr: f32::INFINITY, aux_lr: 1e-3 },
        LrValues { matrix_lr: 1e-3, aux_lr: f32::INFINITY },
        LrValues { matrix_lr: f32::NEG_INFINITY, aux_lr: 1e-3 },
        LrValues { matrix_lr: 0.0, aux_lr: 1e-3 },
        LrValues { matrix_lr: -1e-4, aux_lr: 1e-3 },
    ];
    for peak in bad_peaks {
        assert!(WsdSchedule::new(peak, 100, 10, 0.2, 0.1, DecayKind::Linear).is_err());
    }
    let ok_peak = LrValues { matrix_lr: 1e-3, aux_lr: 1e-4 };
    assert!(WsdSchedule::new(ok_peak, 100, 10, f64::NAN, 0.1, DecayKind::Linear).is_err());
    assert!(WsdSchedule::new(ok_peak, 100, 10, 0.2, f64::INFINITY, DecayKind::Linear).is_err());
}
