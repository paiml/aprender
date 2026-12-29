use super::*;
use std::collections::BTreeSet;

#[test]
fn test_uniform_2bit_produces_four_distinct_levels() {
    let vals: Vec<f32> = (-12..=12).map(|i| (i as f32) * 0.25).collect();
    let (qmat, deq) = quantize_block_matrix(&vals, 2, 64, false).expect("2-bit uniform");
    let unique_codes: BTreeSet<u8> = qmat.codes.iter().copied().collect();
    assert_eq!(unique_codes.len(), 4, "2-bit uniform must use all 4 levels 0..=3");
    assert_eq!(unique_codes, BTreeSet::from([0, 1, 2, 3]));

    let roundtrip = qmat.dequantize().expect("dequantize");
    assert_eq!(roundtrip.len(), deq.len());
    for (&a, &b) in roundtrip.iter().zip(deq.iter()) {
        assert!((a - b).abs() < 1e-6);
    }
}

#[test]
fn test_subnormal_uniform_quantization_has_no_nans() {
    // absmax = 1e-44 with bits = 8 causes scale = range / 255.0 to underflow to 0.0_f32
    let vals = vec![0.0_f32, 1e-44_f32, 0.0_f32, 5e-45_f32, 0.0_f32, 1e-44_f32];
    let (qmat, deq) = quantize_block_matrix(&vals, 8, 64, false).expect("subnormal uniform");
    assert!(deq.iter().all(|x| x.is_finite()), "subnormal quantization produced NaN/Inf");
    assert!(qmat.scales.iter().all(|x| x.is_finite()));
    let rt = qmat.dequantize().expect("dequantize subnormal");
    assert!(rt.iter().all(|x| x.is_finite()));
}

#[test]
fn test_nf4_quantize_and_dequantize_roundtrip() {
    let vals: Vec<f32> = (0..128).map(|i| ((i as f32) * 0.13).sin() * 2.0).collect();
    let (qmat, deq) = quantize_block_matrix(&vals, 4, 32, true).expect("nf4");
    assert_eq!(qmat.codes.len(), vals.len());
    assert_eq!(qmat.scales.len(), 4);
    assert!(qmat.codes.iter().all(|&c| c < 16));

    let rt = qmat.dequantize().expect("dequantize nf4");
    for (&a, &b) in rt.iter().zip(deq.iter()) {
        assert_eq!(a.to_bits(), b.to_bits());
    }
}

#[test]
fn test_zero_and_constant_blocks_are_finite() {
    let zeros = vec![0.0_f32; 16];
    let (qz, dz) = quantize_block_matrix(&zeros, 4, 8, true).expect("nf4 zeros");
    assert!(dz.iter().all(|&x| x == 0.0));
    assert!(qz.dequantize().expect("deq").iter().all(|&x| x == 0.0));

    let constant = vec![3.25_f32; 16];
    let (qc, dc) = quantize_block_matrix(&constant, 2, 8, false).expect("uniform const");
    assert!(dc.iter().all(|&x| (x - 3.25).abs() < 1e-6));
    assert!(qc.dequantize().expect("deq").iter().all(|&x| (x - 3.25).abs() < 1e-6));
}

#[test]
fn test_dequantize_rejects_corrupted_metadata() {
    let bad_code = QuantizedBlockMatrix {
        codes: vec![4],
        scales: vec![1.0],
        zero_points: vec![0.0],
        bits: 2,
        block_size: 4,
        use_nf4: false,
    };
    assert!(bad_code.dequantize().is_err());

    let bad_scale = QuantizedBlockMatrix {
        codes: vec![0],
        scales: vec![-1.0],
        zero_points: vec![0.0],
        bits: 4,
        block_size: 4,
        use_nf4: true,
    };
    assert!(bad_scale.dequantize().is_err());
}
