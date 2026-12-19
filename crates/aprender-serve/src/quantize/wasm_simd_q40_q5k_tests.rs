use super::*;

#[test]
fn test_validate_q5k_f32_inputs_valid() {
    assert_eq!(validate_q5k_f32_inputs(0, 0).unwrap(), 0);
    assert_eq!(validate_q5k_f32_inputs(176, 256).unwrap(), 1);
    assert_eq!(validate_q5k_f32_inputs(176 * 4, 1024).unwrap(), 4);
}

#[test]
fn test_validate_q5k_f32_inputs_rejects_misaligned_and_mismatch() {
    assert!(validate_q5k_f32_inputs(175, 256).is_err());
    assert!(validate_q5k_f32_inputs(177, 256).is_err());
    assert!(validate_q5k_f32_inputs(176, 255).is_err());
    assert!(validate_q5k_f32_inputs(176, 257).is_err());
    assert!(validate_q5k_f32_inputs(176 * 2, 256).is_err());
    let huge = usize::MAX - (usize::MAX % Q5K_SB_BYTES);
    assert!(validate_q5k_f32_inputs(huge, usize::MAX).is_err());
}
