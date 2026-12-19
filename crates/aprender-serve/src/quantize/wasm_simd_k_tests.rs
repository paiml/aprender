use super::*;

#[test]
fn test_validate_kquant_f32_inputs_valid() {
    assert_eq!(
        validate_kquant_f32_inputs(0, Q6K_SB_BYTES, 0, "Q6_K").unwrap(),
        0
    );
    assert_eq!(
        validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 256, "Q6_K").unwrap(),
        1
    );
    assert_eq!(
        validate_kquant_f32_inputs(210 * 4, Q6K_SB_BYTES, 1024, "Q6_K").unwrap(),
        4
    );
    assert_eq!(
        validate_kquant_f32_inputs(144 * 3, Q4K_SB_BYTES, 768, "Q4_K").unwrap(),
        3
    );
}

#[test]
fn test_validate_kquant_f32_inputs_rejects_misaligned_and_mismatch() {
    assert!(validate_kquant_f32_inputs(209, Q6K_SB_BYTES, 256, "Q6_K").is_err());
    assert!(validate_kquant_f32_inputs(211, Q6K_SB_BYTES, 256, "Q6_K").is_err());
    assert!(validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 255, "Q6_K").is_err());
    assert!(validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 257, "Q6_K").is_err());
    // S1: oversized aligned act_len kills `!=` -> `<` mutant
    assert!(validate_kquant_f32_inputs(210, Q6K_SB_BYTES, 512, "Q6_K").is_err());
    // S2: data_len==0 with sb_bytes==0 kills removing `sb_bytes == 0 ||` guard
    assert!(validate_kquant_f32_inputs(0, 0, 0, "Q6_K").is_err());
    assert!(validate_kquant_f32_inputs(144, 0, 256, "Q4_K").is_err());
    assert!(validate_kquant_f32_inputs(143, Q4K_SB_BYTES, 256, "Q4_K").is_err());
    assert!(validate_kquant_f32_inputs(144 * 2, Q4K_SB_BYTES, 256, "Q4_K").is_err());
    let huge = usize::MAX - (usize::MAX % Q4K_SB_BYTES);
    assert!(validate_kquant_f32_inputs(huge, Q4K_SB_BYTES, usize::MAX, "Q4_K").is_err());
}

#[test]
fn test_validate_kquant_f32_inputs_error_messages() {
    let e1 = validate_kquant_f32_inputs(10, Q6K_SB_BYTES, 256, "Q6_K").unwrap_err();
    assert!(e1.to_string().contains("Q6_K") && e1.to_string().contains("210"));
    let e2 = validate_kquant_f32_inputs(144, Q4K_SB_BYTES, 128, "Q4_K").unwrap_err();
    assert!(e2.to_string().contains("Q4_K") && e2.to_string().contains("256"));
}
