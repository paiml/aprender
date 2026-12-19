use super::*;

#[test]
fn test_validate_q4k_q8k_inputs_valid() {
    assert_eq!(validate_q4k_q8k_inputs(0, 0, 0, None).unwrap(), 0);
    assert_eq!(validate_q4k_q8k_inputs(144, 1, 256, None).unwrap(), 1);
    assert_eq!(validate_q4k_q8k_inputs(144 * 4, 4, 1024, None).unwrap(), 4);
    assert_eq!(
        validate_q4k_q8k_inputs(144 * 3, 3, 768, Some(3)).unwrap(),
        3
    );
    assert_eq!(
        validate_q4k_q8k_inputs(144 * 2, 4, 1024, Some(5)).unwrap(),
        2
    );
}

#[test]
fn test_validate_q4k_q8k_inputs_rejects_unaligned() {
    assert!(validate_q4k_q8k_inputs(143, 1, 256, None).is_err());
    assert!(validate_q4k_q8k_inputs(145, 2, 512, Some(2)).is_err());
}

#[test]
fn test_validate_q4k_q8k_inputs_rejects_short_buffers() {
    assert!(validate_q4k_q8k_inputs(144 * 2, 1, 512, None).is_err());
    assert!(validate_q4k_q8k_inputs(144 * 2, 2, 511, None).is_err());
    assert!(validate_q4k_q8k_inputs(144 * 2, 2, 512, Some(1)).is_err());
}

#[test]
fn test_validate_q4k_q8k_inputs_error_messages() {
    let e1 = validate_q4k_q8k_inputs(10, 1, 256, None).unwrap_err();
    assert!(e1.to_string().contains("144"));
    let e2 = validate_q4k_q8k_inputs(144, 0, 256, None).unwrap_err();
    assert!(e2.to_string().contains("Q8_K"));
    let e3 = validate_q4k_q8k_inputs(144, 1, 256, Some(0)).unwrap_err();
    assert!(e3.to_string().contains("bsums"));
}

#[test]
fn test_validate_q4k_q8k_inputs_boundaries_and_overflow_safety() {
    // Zero-length with empty bsums is valid (0 super-blocks)
    assert_eq!(validate_q4k_q8k_inputs(0, 0, 0, Some(0)).unwrap(), 0);
    // Oversized slices are accepted (common when reusing scratch buffers)
    assert_eq!(validate_q4k_q8k_inputs(144, 8, 4096, Some(8)).unwrap(), 1);
    // Misaligned by +1 and -1 around multi-superblock boundary
    assert!(validate_q4k_q8k_inputs(144 * 4 - 1, 4, 1024, Some(4)).is_err());
    assert!(validate_q4k_q8k_inputs(144 * 4 + 1, 5, 1280, Some(5)).is_err());
    // Exact boundary: quants short by 1 element
    assert!(validate_q4k_q8k_inputs(144, 1, 255, Some(1)).is_err());
    // Exact boundary: scales short by 1 superblock
    assert!(validate_q4k_q8k_inputs(144 * 3, 2, 768, Some(3)).is_err());
    // Exact boundary: bsums short by 1 superblock
    assert!(validate_q4k_q8k_inputs(144 * 3, 3, 768, Some(2)).is_err());
    // Overflow safety: huge aligned q4k_len must not panic on num_sb * QK_K
    let huge = usize::MAX - (usize::MAX % Q4K_SB_BYTES);
    assert!(validate_q4k_q8k_inputs(huge, usize::MAX, usize::MAX, None).is_err());
}
