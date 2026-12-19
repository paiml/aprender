use super::*;

#[test]
fn test_q8_0_block_counts_exact_and_partial() {
    assert_eq!(q8_0_block_counts(0, 0, 0, 0), (0, 0));
    assert_eq!(q8_0_block_counts(34, 1, 32, 32), (1, 0));
    assert_eq!(q8_0_block_counts(68, 2, 64, 64), (2, 0));
    // Unpadded trailing partial block: in_dim=33, 68 weight bytes, 33 quants
    assert_eq!(q8_0_block_counts(68, 2, 33, 33), (1, 1));
    // Padded quants with in_dim=33 kills (in_dim - tail_start)->in_dim (S1) and in_dim/32->div_ceil (S2)
    assert_eq!(q8_0_block_counts(68, 2, 64, 33), (1, 1));
    // Unpadded partial block with in_dim=31
    assert_eq!(q8_0_block_counts(34, 1, 31, 31), (0, 31));
    // Short a_quants (in_dim=64, 68 weight bytes, 2 scales, 40 quants)
    assert_eq!(q8_0_block_counts(68, 2, 40, 64), (1, 8));
    // Short weight bytes caps blocks; F1 (w_len/34 -> /33) & F2 (w_len/34 -> div_ceil)
    assert_eq!(q8_0_block_counts(34, 2, 64, 64), (1, 0));
    assert_eq!(q8_0_block_counts(66, 2, 64, 64), (1, 0));
    assert_eq!(q8_0_block_counts(36, 2, 64, 64), (1, 0));
    // F3 (a_quants_len/32 -> /31)
    assert_eq!(q8_0_block_counts(68, 2, 62, 64), (1, 30));
    // Boundary-minus-one pairs killing +1 and divisor-1 mutants across w_len/34, a_quants/32, in_dim/32
    assert_eq!(q8_0_block_counts(33, 2, 64, 64), (0, 0));
    assert_eq!(q8_0_block_counts(67, 2, 64, 64), (1, 0));
    assert_eq!(q8_0_block_counts(68, 2, 31, 64), (0, 31));
    assert_eq!(q8_0_block_counts(68, 2, 63, 64), (1, 31));
    assert_eq!(q8_0_block_counts(68, 2, 64, 31), (0, 31));
    assert_eq!(q8_0_block_counts(68, 2, 64, 63), (1, 31));
    assert_eq!(q8_0_block_counts(34, 1, 32, 31), (0, 31));
    // Short scales caps blocks
    assert_eq!(q8_0_block_counts(68, 1, 64, 64), (1, 0));
    // Overflow safety at usize::MAX
    assert_eq!(q8_0_block_counts(34, 1, 32, usize::MAX), (1, 0));
}

#[test]
fn test_q8_0_tail_dot_includes_element_32() {
    // 2 Q8_0 blocks (68 bytes): f16 scale = 1.0 (0x3C00)
    let mut w = vec![0u8; 68];
    w[0..2].copy_from_slice(&0x3C00u16.to_le_bytes());
    w[34..36].copy_from_slice(&0x3C00u16.to_le_bytes());
    w[36] = 7u8; // element 32 weight = +7
    w[37] = (-5i8) as u8; // element 33 weight = -5 (must NOT be read for tail=1)
    let a_scales = [1.0f32, 2.0f32];
    let mut a_quants = vec![0i8; 33];
    a_quants[32] = 3; // element 32 activation = +3

    let (full, tail) = q8_0_block_counts(w.len(), a_scales.len(), a_quants.len(), 33);
    assert_eq!((full, tail), (1, 1));
    let tail_val = q8_0_tail_dot(&w, &a_scales, &a_quants, full, tail);
    // scale = 1.0 * 2.0 = 2.0; dot = 7 * 3 = 21; result = 42.0
    assert_eq!(tail_val, 42.0);
    // Negative weight quant verifies signed i8 cast (kills u8 unsigned mutant)
    let mut a_quants2 = vec![0i8; 34];
    a_quants2[32] = 3;
    a_quants2[33] = 2;
    assert_eq!(q8_0_tail_dot(&w, &a_scales, &a_quants2, 1, 2), 22.0);
    assert_eq!(q8_0_tail_dot(&w, &a_scales, &a_quants, 1, 0), 0.0);
    // Empty slices with tail_elems==0 kills deleting early-return guard (S3)
    assert_eq!(q8_0_tail_dot(&[], &[], &[], 0, 0), 0.0);
    // F4: single negative weight byte (0xFD = -3i8) * positive activation (+2) = -6.0 (kills `as i8` -> `as u8`)
    let mut w_neg = vec![0u8; 34];
    w_neg[0..2].copy_from_slice(&0x3C00u16.to_le_bytes()); // f16 1.0
    w_neg[2] = 0xFD; // -3i8
    assert_eq!(q8_0_tail_dot(&w_neg, &[1.0f32], &[2i8], 0, 1), -6.0);
}
