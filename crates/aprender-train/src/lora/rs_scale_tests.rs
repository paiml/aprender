use super::{LoRAScaling, LoraScaleError, RsLoraScale};

#[test]
fn rslora_scale_exact_values_across_ranks() {
    let alpha = 32.0_f64;
    for &rank in &[8usize, 16, 64, 256] {
        let std_cfg = RsLoraScale::standard(rank, alpha).expect("valid standard config");
        let rs_cfg =
            RsLoraScale::rank_stabilized(rank, alpha).expect("valid rank-stabilized config");

        let expected_std = alpha / (rank as f64);
        let expected_rs = alpha / (rank as f64).sqrt();

        assert_eq!(std_cfg.rank(), rank);
        assert_eq!(rs_cfg.rank(), rank);
        assert!(!std_cfg.is_rank_stabilized());
        assert!(rs_cfg.is_rank_stabilized());
        assert!((std_cfg.factor().expect("valid") - expected_std).abs() < 1e-12);
        assert!((rs_cfg.factor().expect("valid") - expected_rs).abs() < 1e-12);
        assert!((std_cfg.factor_f32().expect("valid") - expected_std as f32).abs() < 1e-6);
        assert!((rs_cfg.factor_f32().expect("valid") - expected_rs as f32).abs() < 1e-6);
        assert_eq!(std_cfg.scaling_mode(), LoRAScaling::Standard);
        assert_eq!(rs_cfg.scaling_mode(), LoRAScaling::RsLoRA);
        assert_eq!(LoRAScaling::from(rs_cfg), LoRAScaling::RsLoRA);
    }

    assert!(
        (RsLoraScale::rank_stabilized(16, 32.0).expect("ok").factor().expect("ok") - 8.0).abs()
            < 1e-12
    );
    assert!(
        (RsLoraScale::rank_stabilized(64, 32.0).expect("ok").factor().expect("ok") - 4.0).abs()
            < 1e-12
    );
    assert!(
        (RsLoraScale::rank_stabilized(256, 32.0).expect("ok").factor().expect("ok") - 2.0).abs()
            < 1e-12
    );
}

#[test]
fn rslora_scale_refuses_invalid_hyperparameters_and_range_errors() {
    assert_eq!(RsLoraScale::standard(0, 16.0), Err(LoraScaleError::InvalidRank { rank: 0 }));
    assert_eq!(RsLoraScale::rank_stabilized(0, 16.0), Err(LoraScaleError::InvalidRank { rank: 0 }));
    assert!(matches!(RsLoraScale::standard(8, 0.0), Err(LoraScaleError::InvalidAlpha { .. })));
    assert!(matches!(
        RsLoraScale::rank_stabilized(8, -4.0),
        Err(LoraScaleError::InvalidAlpha { .. })
    ));
    assert!(matches!(
        RsLoraScale::rank_stabilized(8, f64::NAN),
        Err(LoraScaleError::InvalidAlpha { .. })
    ));
    assert!(matches!(
        RsLoraScale::standard(8, f64::INFINITY),
        Err(LoraScaleError::InvalidAlpha { .. })
    ));
    assert!(matches!(
        RsLoraScale::rank_stabilized(8, f64::NEG_INFINITY),
        Err(LoraScaleError::InvalidAlpha { .. })
    ));

    // Subnormal f64 underflow to 0.0 in factor()
    let subnormal = RsLoraScale::standard(4, 5e-324_f64).expect("positive subnormal alpha");
    assert!(matches!(subnormal.factor(), Err(LoraScaleError::ScaleOutOfRange { .. })));

    // f32 underflow and overflow in factor_f32()
    let underflow = RsLoraScale::standard(1, 1e-300).expect("valid f64");
    assert!(matches!(underflow.factor_f32(), Err(LoraScaleError::ScaleOutOfRange { .. })));

    let overflow = RsLoraScale::standard(1, 1e300).expect("valid f64");
    assert!(matches!(overflow.factor_f32(), Err(LoraScaleError::ScaleOutOfRange { .. })));
}

#[test]
fn rslora_scale_serde_validates_on_deserialize() {
    let valid = RsLoraScale::rank_stabilized(64, 32.0).expect("valid");
    let json = serde_json::to_string(&valid).expect("serialize");
    let decoded: RsLoraScale = serde_json::from_str(&json).expect("deserialize valid");
    assert_eq!(decoded, valid);

    let zero_rank = r#"{"rank":0,"alpha":16.0,"rank_stabilized":false}"#;
    assert!(serde_json::from_str::<RsLoraScale>(zero_rank).is_err());

    let neg_alpha = r#"{"rank":8,"alpha":-1.0,"rank_stabilized":true}"#;
    assert!(serde_json::from_str::<RsLoraScale>(neg_alpha).is_err());
}
