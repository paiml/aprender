use super::*;

#[test]
fn test_validate_q5k_f32_inputs_valid() {
    assert_eq!(validate_q5k_f32_inputs(0, 0).unwrap(), 0);
    assert_eq!(validate_q5k_f32_inputs(176, 256).unwrap(), 1);
    assert_eq!(validate_q5k_f32_inputs(176 * 4, 1024).unwrap(), 4);
}

#[test]
fn test_validate_q5k_f32_inputs_rejects_misaligned_and_mismatch() {
    let e_lo = validate_q5k_f32_inputs(175, 256).unwrap_err();
    assert!(matches!(e_lo, RealizarError::InvalidShape { .. }));
    assert!(
        e_lo.to_string().contains("Q5_K data length 175")
            && e_lo.to_string().contains("super-block size 176")
    );
    assert!(matches!(
        validate_q5k_f32_inputs(177, 256),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        validate_q5k_f32_inputs(176, 255),
        Err(RealizarError::InvalidShape { .. })
    ));
    assert!(matches!(
        validate_q5k_f32_inputs(176, 257),
        Err(RealizarError::InvalidShape { .. })
    ));
    // Oversized & undersized aligned act_len kill `!=` -> `<` and `!=` -> `>`
    let e_hi = validate_q5k_f32_inputs(176, 512).unwrap_err();
    assert!(matches!(e_hi, RealizarError::InvalidShape { .. }));
    assert!(
        e_hi.to_string().contains("Activation length 512")
            && e_hi.to_string().contains("Q5_K values count 256")
    );
    let e_under = validate_q5k_f32_inputs(176 * 2, 256).unwrap_err();
    assert!(matches!(e_under, RealizarError::InvalidShape { .. }));
    assert!(
        e_under.to_string().contains("Activation length 256")
            && e_under.to_string().contains("Q5_K values count 512")
    );
    // Overflow safety: huge q5k_len saturates expected to usize::MAX without panic
    let huge = usize::MAX - (usize::MAX % Q5K_SB_BYTES);
    let e_sat = validate_q5k_f32_inputs(huge, 1).unwrap_err();
    assert!(matches!(e_sat, RealizarError::InvalidShape { .. }));
    assert!(e_sat.to_string().contains(&usize::MAX.to_string()));
}
